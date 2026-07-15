import time
import pytest
from pydantic import ValidationError
from langchain_core.messages import HumanMessage
from src.agent.router import semantic_router
from src.agent.graph import supervisor_fork_router, node_join_barrier
from src.agent.nodes.driver import MultiIntentRoutePlan, node_driver


def test_semantic_router_fast_route_latency():
    """Check that the semantic router runs within the latency limit."""
    query = "Giá cổ phiếu HPG hôm nay biến động thế nào?"

    semantic_router.fast_route("warmup query")

    start_t = time.perf_counter()
    result = semantic_router.fast_route(query)
    elapsed_ms = (time.perf_counter() - start_t) * 1000

    assert result is not None
    assert elapsed_ms < 25.0
    assert result["current_target"] == "HPG"
    assert "FETCH_PRICE" in result["activated_intents"]


def test_semantic_router_ticker_extraction():
    """Check regex extraction of ticker symbols."""
    assert semantic_router.extract_ticker("Xem giá HPG") == "HPG"
    assert semantic_router.extract_ticker("Phân tích btc và eth") == "BTC"
    assert semantic_router.extract_ticker("Tin tức vĩ mô chung") == "UNKNOWN"
    assert semantic_router.extract_ticker("Vẽ đồ thị FPT") == "FPT"


@pytest.mark.parametrize("query,expected_intent,expected_target,expected_chat", [
    ("Lịch sử giá và khối lượng giao dịch của SSI", "FETCH_PRICE", "SSI", False),
    ("Chỉ số RSI và đường trung bình SMA của BTC", "FETCH_INDICATOR", "BTC", False),
    ("Tin tức kinh tế vĩ mô và báo cáo tài chính mới nhất", "FETCH_NEWS", "UNKNOWN", False),
    ("Xin chào bạn, hôm nay thời tiết thế nào?", "CHITCHAT", "UNKNOWN", True),
])
def test_semantic_router_single_intents(query, expected_intent, expected_target, expected_chat):
    """Check routing for single-intent queries."""
    res = semantic_router.fast_route(query)
    assert res is not None
    assert expected_intent in res["activated_intents"]
    assert res["current_target"] == expected_target
    assert res["chat"] is expected_chat


def test_semantic_router_chart_intent():
    """Check chart intent and mode detection."""
    chart_res = semantic_router.fast_route("Vẽ biểu đồ MACD phân kỳ của mã VND")
    assert chart_res is not None
    assert "RENDER_CHART" in chart_res["activated_intents"]
    assert chart_res["chart_mode"] == "macd"
    assert chart_res["current_target"] == "VND"


def test_semantic_router_multi_intent_clause_splitting():
    """Check multi-intent detection on compound queries."""
    compound_query = "Vẽ biểu đồ RSI của HPG và cho tôi biết tin tức ngành thép mới nhất"

    clauses = semantic_router.split_clauses(compound_query)
    assert len(clauses) >= 2

    result = semantic_router.fast_route(compound_query)
    assert result is not None
    assert "RENDER_CHART" in result["activated_intents"]
    assert "FETCH_NEWS" in result["activated_intents"]
    assert result["chart_mode"] == "rsi"
    assert result["current_target"] == "HPG"
    assert result["chat"] is False


def test_semantic_router_unrecognized_ticker_fallback():
    """Check that unknown tickers return None so the driver falls back to the LLM."""
    res = semantic_router.fast_route("Xem giá cổ phiếu NVL hôm nay")
    assert res is None


def test_route_plan_rejects_unknown_intents_and_validates_fields():
    """Check MultiIntentRoutePlan validators for unknown intents, CHITCHAT mix, target casing, and chart default."""
    with pytest.raises(ValidationError):
        MultiIntentRoutePlan(activated_intents=["EXECUTE_TRANSFER", "shell"])

    with pytest.raises(ValidationError):
        MultiIntentRoutePlan(activated_intents=["CHITCHAT", "FETCH_PRICE"])

    assert MultiIntentRoutePlan(target="  hpg ", activated_intents=["FETCH_PRICE"]).target == "HPG"
    assert MultiIntentRoutePlan(target="", activated_intents=["FETCH_NEWS"]).target == "UNKNOWN"

    chart_plan = MultiIntentRoutePlan(activated_intents=["RENDER_CHART"])
    assert chart_plan.chart_mode == "comprehensive"


def test_semantic_router_crypto_pair_normalization():
    """Check that Binance USDT pairs normalize to base crypto tickers."""
    assert semantic_router.extract_ticker("Phân tích BTCUSDT") == "BTC"
    assert semantic_router.extract_ticker("Xem giá ETHUSDT") == "ETH"


def test_semantic_router_chart_intents_request_indicators():
    """Check that /analyze and price+chart queries include FETCH_INDICATOR."""
    analyze_res = semantic_router.fast_route(
        "Phân tích chuyên sâu mã HPG và vẽ biểu đồ kỹ thuật tổng quan của nó."
    )
    assert analyze_res is not None
    assert "RENDER_CHART" in analyze_res["activated_intents"]
    assert "FETCH_INDICATOR" in analyze_res["activated_intents"]

    rsi_res = semantic_router.fast_route("Xem giá HPG và vẽ biểu đồ RSI")
    assert rsi_res is not None
    assert "RENDER_CHART" in rsi_res["activated_intents"]
    assert "FETCH_INDICATOR" in rsi_res["activated_intents"]


def test_split_clauses_preserves_vietnamese_words_containing_va():
    assert semantic_router.split_clauses("Xem giá vàng hôm nay") == ["Xem giá vàng hôm nay"]
    assert semantic_router.split_clauses("Nên vào lệnh HPG không?") == ["Nên vào lệnh HPG không?"]
    assert semantic_router.split_clauses("Đọc vài tin tức vĩ mô") == ["Đọc vài tin tức vĩ mô"]
    assert len(semantic_router.split_clauses("Xem giá HPG và tin tức ngành thép")) == 2


def test_fast_route_chitchat_does_not_wipe_financial_intent():
    res = semantic_router.fast_route("Xin chào bạn và cho tôi tin tức lãi suất ngân hàng hôm nay")
    assert res is not None
    assert "FETCH_NEWS" in res["activated_intents"]
    assert "CHITCHAT" not in res["activated_intents"]
    assert res["chat"] is False


def test_graph_supervisor_fork_router_and_join_barrier():
    """Check supervisor_fork_router fan-out branches and node_join_barrier routing."""
    assert supervisor_fork_router({"next_worker": "PARALLEL_EXECUTE", "activated_intents": ["FETCH_PRICE"]}) == ["call_sql"]
    assert supervisor_fork_router({"next_worker": "PARALLEL_EXECUTE", "activated_intents": ["FETCH_NEWS"]}) == ["call_rag"]
    assert supervisor_fork_router({"next_worker": "PARALLEL_EXECUTE", "activated_intents": ["FETCH_PRICE", "FETCH_NEWS"]}) == [
        "call_sql",
        "call_rag",
    ]
    assert supervisor_fork_router({"chat": True, "next_worker": "PARALLEL_EXECUTE", "activated_intents": ["FETCH_PRICE"]}) == [
        "call_analyst_direct"
    ]
    assert supervisor_fork_router({"next_worker": "FINAL_ANALYST", "activated_intents": ["FETCH_PRICE"]}) == [
        "call_analyst_direct"
    ]
    assert supervisor_fork_router({"next_worker": "PARALLEL_EXECUTE", "activated_intents": []}) == ["call_analyst_direct"]

    assert node_join_barrier({"activated_intents": ["FETCH_PRICE", "RENDER_CHART"]}) == {"next_worker": "CHART_WORKER"}
    assert node_join_barrier({"activated_intents": ["FETCH_PRICE"]}) == {"next_worker": "FINAL_ANALYST"}


@pytest.mark.anyio
async def test_node_driver_fast_path_llm_fallback_and_error(mocker):
    """Check node_driver handles semantic fast-path hits, LLM fallback, and LLM failure cleanly."""
    fast_payload = {
        "current_target": "HPG",
        "activated_intents": ["FETCH_PRICE"],
        "chart_mode": None,
        "chat": False,
        "next_worker": "PARALLEL_EXECUTE",
    }
    mocker.patch("src.agent.nodes.driver.semantic_router.fast_route", return_value=fast_payload)
    mock_get_llm = mocker.patch("src.agent.nodes.driver.get_driver_llm")

    state = {"messages": [HumanMessage(content="Giá HPG hôm nay")]}
    assert await node_driver(state) == fast_payload
    mock_get_llm.assert_not_called()

    mocker.patch("src.agent.nodes.driver.semantic_router.fast_route", return_value=None)
    mock_llm = mocker.MagicMock()
    mock_llm.ainvoke = mocker.AsyncMock(
        return_value=MultiIntentRoutePlan(target="nvl", activated_intents=["RENDER_CHART"])
    )
    mock_get_llm.return_value = mock_llm

    fallback_res = await node_driver({"messages": [HumanMessage(content="Vẽ biểu đồ NVL")]})
    assert fallback_res["current_target"] == "NVL"
    assert fallback_res["chart_mode"] == "comprehensive"
    assert fallback_res["next_worker"] == "PARALLEL_EXECUTE"
    assert fallback_res["chat"] is False

    mock_llm.ainvoke = mocker.AsyncMock(side_effect=RuntimeError("ollama offline"))
    err_res = await node_driver({"messages": [HumanMessage(content="Vẽ biểu đồ NVL")]})
    assert err_res["activated_intents"] == []
    assert err_res["current_target"] == "UNKNOWN"
    assert err_res["next_worker"] == "FINAL_ANALYST"
