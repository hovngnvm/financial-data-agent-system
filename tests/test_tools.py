from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
import pandas as pd
import pytest

from src.agent.nodes.chart_worker import node_chart_worker
from src.agent.nodes.rag_worker import node_rag_worker
from src.agent.nodes.sql_worker import node_sql_worker
from src.tools import (
    tool_calculate_technical_indicators,
    tool_generate_market_chart,
    tool_get_ticker_indicators,
    tool_get_ticker_prices,
    tool_semantic_rag_search,
)
from src.vector_db import vector_db_manager


def test_tool_calculate_technical_indicators():
    df = pd.DataFrame({
        "timestamp": pd.date_range(start="2026-01-01", periods=30, freq="D"),
        "symbol": ["BTC"] * 30,
        "price": [100.0 + i * 2.0 for i in range(30)],
    })
    result_df = tool_calculate_technical_indicators(df)

    for col in ("SMA_5", "SMA_20", "RSI", "MACD", "MACD_Signal"):
        assert col in result_df.columns
    assert len(result_df) == 30
    assert not result_df["SMA_5"].isna().any()


def test_tool_get_ticker_prices_success(mocker):
    mock_df = pd.DataFrame({
        "timestamp": [pd.Timestamp("2026-01-01 10:00:00")],
        "symbol": ["HPG"],
        "price": [28000.0],
        "volume": [10000.0],
    })
    mock_client = MagicMock()
    mock_client.query_df.return_value = mock_df
    mocker.patch("src.tools.db_manager._client", mock_client)

    records, error = tool_get_ticker_prices("HPG", limit=10)
    assert error is None
    assert len(records) == 1
    assert records[0]["symbol"] == "HPG"
    assert records[0]["price"] == 28000.0


def test_tool_get_ticker_indicators_success(mocker):
    mock_df = pd.DataFrame({
        "timestamp": [pd.Timestamp("2026-01-01 10:00:00")],
        "symbol": ["HPG"],
        "price": [28000.0],
        "volume": [10000.0],
        "SMA_5": [27500.0],
        "SMA_20": [27000.0],
        "RSI": [55.0],
        "MACD": [120.0],
        "MACD_Signal": [100.0],
    })
    mock_client = MagicMock()
    mock_client.query_df.return_value = mock_df
    mocker.patch("src.tools.db_manager._client", mock_client)

    records, error = tool_get_ticker_indicators("HPG", limit=10)
    assert error is None
    assert len(records) == 1
    assert records[0]["SMA_5"] == 27500.0
    assert records[0]["RSI"] == 55.0


@pytest.mark.parametrize("chart_type", ["comprehensive", "price_sma", "rsi", "macd", "volume"])
def test_tool_generate_market_chart_modes(mocker, chart_type, tmp_path):
    mock_df = pd.DataFrame({
        "timestamp": pd.date_range(start="2026-01-01", periods=10, freq="D"),
        "symbol": ["HPG"] * 10,
        "price": [28000.0 + i * 100 for i in range(10)],
        "volume": [50000.0] * 10,
        "SMA_5": [28000.0] * 10,
        "SMA_20": [27500.0] * 10,
        "RSI": [60.0] * 10,
        "MACD": [150.0] * 10,
        "MACD_Signal": [140.0] * 10,
    })
    mock_client = MagicMock()
    mock_client.query_df.return_value = mock_df
    mocker.patch("src.tools.db_manager._client", mock_client)

    test_chart_file = str(tmp_path / f"test_chart_{chart_type}.png")
    msg = tool_generate_market_chart("HPG", chart_type=chart_type, limit=10, output_path=test_chart_file)
    assert f"Rendered {chart_type} chart successfully" in msg
    assert Path(test_chart_file).exists()


def test_tool_generate_market_chart_unknown_ticker():
    msg = tool_generate_market_chart("UNKNOWN")
    assert "No valid ticker specified" in msg


def test_tool_generate_market_chart_empty_prefetched_data_no_requery(mocker):
    """Check that tool_generate_market_chart does not query ClickHouse when prefetched_data is empty."""
    mock_query = mocker.patch("src.tools.tool_get_ticker_indicators")
    msg = tool_generate_market_chart("HPG", prefetched_data=[])
    assert "Failed to retrieve data" in msg or "Empty recordset" in msg
    mock_query.assert_not_called()


def test_tool_semantic_rag_search_empty(mocker):
    mock_qdrant = MagicMock()
    mock_qdrant.query_points.return_value = MagicMock(points=[])
    mocker.patch.object(vector_db_manager, "client", mock_qdrant)
    mock_model = MagicMock()
    mock_model.encode.return_value.tolist.return_value = [0.1] * 384
    mocker.patch.object(vector_db_manager, "get_embedding_model", return_value=mock_model)
    mocker.patch.object(vector_db_manager, "text_to_sparse_vector", return_value={"indices": [], "values": []})

    result, err = tool_semantic_rag_search("Macroeconomic forecast")
    assert result == ""
    assert err is None


def test_tool_semantic_rag_search_reranks_filters_dedups_and_handles_error(mocker):
    """Check RAG search sorts by rerank score, drops < 0.1, deduplicates parent prefix, caps at 2, and handles errors."""
    long_prefix = "Doc A " + ("x" * 160)
    hits = [
        MagicMock(payload={"text": "t0", "parent_text": "Low score noise", "source": "s0"}),
        MagicMock(payload={"text": "t1", "parent_text": "Doc B steel output grows", "source": "s1"}),
        MagicMock(payload={"text": "t2", "parent_text": long_prefix, "source": "s2"}),
        MagicMock(payload={"text": "t3", "parent_text": long_prefix + " trailing diff", "source": "s3"}),
        MagicMock(payload={"text": "t4", "parent_text": "Doc C trimmed by top-2 cap", "source": "s4"}),
    ]
    mock_qdrant = MagicMock()
    mock_qdrant.query_points.return_value = MagicMock(points=hits)
    mocker.patch.object(vector_db_manager, "client", mock_qdrant)

    mock_emb = MagicMock()
    mock_emb.encode.return_value.tolist.return_value = [0.1] * 384
    mocker.patch.object(vector_db_manager, "get_embedding_model", return_value=mock_emb)
    mocker.patch.object(vector_db_manager, "text_to_sparse_vector", return_value={"indices": [], "values": []})

    mock_reranker = MagicMock()
    mock_reranker.predict.return_value = [0.05, 0.60, 0.90, 0.85, 0.40]
    mocker.patch.object(vector_db_manager, "get_reranking_model", return_value=mock_reranker)

    result, err = tool_semantic_rag_search("Triển vọng HPG")
    assert err is None
    blocks = result.split("\n\n")
    assert len(blocks) == 2
    assert "Score: 0.90" in blocks[0]
    assert "Score: 0.60" in blocks[1]
    assert "Low score noise" not in result
    assert "Doc C trimmed by top-2 cap" not in result

    mock_qdrant.query_points.side_effect = RuntimeError("qdrant down")
    err_res, err_msg = tool_semantic_rag_search("Triển vọng HPG")
    assert err_res == ""
    assert "qdrant down" in (err_msg or "")


@pytest.mark.anyio
async def test_node_sql_worker_unknown_ticker_short_circuits(mocker):
    """Check that node_sql_worker skips the database when the target is UNKNOWN."""
    mock_tool = mocker.patch("src.agent.nodes.sql_worker.tool_get_ticker_prices")
    res = await node_sql_worker({"current_target": "UNKNOWN", "activated_intents": ["FETCH_PRICE"]})
    assert res["sql_data_output"] == []
    mock_tool.assert_not_called()


def test_query_ticker_data_supports_crypto_aliases_and_uses_final(mocker):
    """Check ClickHouse queries map crypto aliases, include FINAL, and query single stocks via IN."""
    mock_df = pd.DataFrame({
        "timestamp": [pd.Timestamp("2026-01-01 10:00:00")],
        "symbol": ["BTCUSDT"],
        "price": [95000.0],
        "volume": [1.2],
    })
    mock_client = MagicMock()
    mock_client.query_df.return_value = mock_df
    mocker.patch("src.tools.db_manager._client", mock_client)

    records, error = tool_get_ticker_prices("BTC", limit=30)
    assert error is None
    assert len(records) == 1
    query_sql = mock_client.query_df.call_args.args[0]
    assert " FINAL " in query_sql
    assert "IN %(symbols)s" in query_sql
    assert mock_client.query_df.call_args.kwargs["parameters"] == {"symbols": ("BTC", "BTCUSDT"), "limit": 30}

    mock_client.query_df.reset_mock()
    tool_get_ticker_prices("HPG", limit=10)
    assert " FINAL " in mock_client.query_df.call_args.args[0]
    assert mock_client.query_df.call_args.kwargs["parameters"] == {"symbols": ("HPG",), "limit": 10}


@pytest.mark.anyio
async def test_node_sql_worker_fetches_indicators_for_chart(mocker):
    """Check that non-volume RENDER_CHART queries fetch technical indicators instead of raw prices."""
    mock_ind = mocker.patch("src.agent.nodes.sql_worker.tool_get_ticker_indicators", return_value=([{"price": 28000.0}], None))
    mock_px = mocker.patch("src.agent.nodes.sql_worker.tool_get_ticker_prices", return_value=([{"price": 28000.0}], None))

    await node_sql_worker({
        "current_target": "HPG",
        "activated_intents": ["FETCH_PRICE", "RENDER_CHART"],
        "chart_mode": "comprehensive",
    })
    mock_ind.assert_called_once()
    mock_px.assert_not_called()

    mock_ind.reset_mock()
    mock_px.reset_mock()
    await node_sql_worker({
        "current_target": "HPG",
        "activated_intents": ["FETCH_PRICE", "RENDER_CHART"],
        "chart_mode": "volume",
    })
    mock_px.assert_called_once()
    mock_ind.assert_not_called()


@pytest.mark.anyio
async def test_node_sql_worker_retries_and_exhausts(mocker):
    """Check node_sql_worker retries transient DB failures and returns empty list when exhausted."""
    mocker.patch("src.agent.nodes.sql_worker.asyncio.sleep", new_callable=AsyncMock)
    mock_px = mocker.patch(
        "src.agent.nodes.sql_worker.tool_get_ticker_prices",
        side_effect=[([], "timeout"), ([{"price": 28000.0}], None)],
    )
    res_ok = await node_sql_worker({"current_target": "HPG", "activated_intents": ["FETCH_PRICE"]})
    assert res_ok == {"sql_data_output": [{"price": 28000.0}]}
    assert mock_px.call_count == 2

    mock_fail = mocker.patch(
        "src.agent.nodes.sql_worker.tool_get_ticker_prices",
        return_value=([], "db down"),
    )
    res_fail = await node_sql_worker({"current_target": "HPG", "activated_intents": ["FETCH_PRICE"]})
    assert res_fail == {"sql_data_output": []}
    assert mock_fail.call_count == 3


@pytest.mark.anyio
async def test_node_chart_worker_and_node_rag_worker(mocker, tmp_path, monkeypatch):
    """Check chart_worker chart_mode fallback/error handling and rag_worker status flags."""
    from langchain_core.messages import HumanMessage

    monkeypatch.setattr("src.agent.nodes.chart_worker.settings.chart_file_path", str(tmp_path / "chart.png"))
    mock_render = mocker.patch(
        "src.agent.nodes.chart_worker.tool_generate_market_chart",
        return_value="Rendered rsi chart successfully",
    )
    chart_ok = await node_chart_worker({
        "current_target": "HPG",
        "chart_mode": "invalid_mode",
        "sql_data_output": [{"price": 28000.0}],
        "messages": [HumanMessage(content="Vẽ biểu đồ RSI của HPG")],
    })
    assert chart_ok["chart_data_status"] == "ok"
    assert chart_ok["chart_file_path"] is not None
    assert mock_render.call_args.kwargs["chart_type"] == "rsi"
    assert mock_render.call_args.kwargs["prefetched_data"] == [{"price": 28000.0}]

    mock_render.return_value = "Error rendering chart"
    chart_err = await node_chart_worker({
        "current_target": "HPG",
        "chart_mode": "macd",
        "sql_data_output": [],
        "messages": [HumanMessage(content="Vẽ MACD")],
    })
    assert chart_err["chart_data_status"] == "error"
    assert chart_err["chart_file_path"] is None

    mocker.patch("src.agent.nodes.rag_worker.tool_semantic_rag_search", side_effect=[
        ("Context: news", None),
        ("", None),
        ("", "qdrant error"),
    ])
    rag_state = {"messages": [HumanMessage(content="Tin tức vĩ mô")]}
    assert (await node_rag_worker(rag_state))["rag_data_status"] == "ok"
    assert (await node_rag_worker(rag_state))["rag_data_status"] == "empty"
    err_out = await node_rag_worker(rag_state)
    assert err_out["rag_data_status"] == "error" and err_out["rag_error"] == "qdrant error"


def test_calc_rsi_flat_prices_and_first_bar():
    flat_df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=20, freq="D"),
        "symbol": ["HPG"] * 20,
        "price": [25000.0] * 20,
    })
    flat_res = tool_calculate_technical_indicators(flat_df)
    assert all(val == pytest.approx(50.0) for val in flat_res["RSI"])

    rising_df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=20, freq="D"),
        "symbol": ["HPG"] * 20,
        "price": [100.0 + i for i in range(20)],
    })
    rising_res = tool_calculate_technical_indicators(rising_df)
    assert rising_res["RSI"].iloc[0] == pytest.approx(50.0)
    assert rising_res["RSI"].iloc[-1] == pytest.approx(100.0)

    falling_df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=20, freq="D"),
        "symbol": ["HPG"] * 20,
        "price": [200.0 - i for i in range(20)],
    })
    falling_res = tool_calculate_technical_indicators(falling_df)
    assert falling_res["RSI"].iloc[0] == pytest.approx(50.0)
    assert falling_res["RSI"].iloc[-1] == pytest.approx(0.0)
