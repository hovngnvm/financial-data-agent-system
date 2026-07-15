import sys
import types
from unittest.mock import AsyncMock, MagicMock
import pytest
from langchain_core.messages import HumanMessage, RemoveMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from telegram.ext import Application

from src.agent.callbacks import flush_langfuse_handler, get_langfuse_handler
from src.agent.graph import get_checkpointer
from src.agent.nodes.analyst import node_purge_state
from src.config import settings
from src.telegram_bot import (
    USER_MODEL_PREFERENCES,
    _format_user_error,
    _send_and_cleanup_chart,
    command_model,
    command_start,
    get_model_keyboard,
    get_provider_labels,
    handle_analyze_command,
    handle_model_callback,
    handle_user_message,
    post_init,
    process_agent_workflow,
    split_telegram_message,
)


@pytest.mark.anyio
async def test_post_init_with_memory_saver(mocker):
    """Check that post_init skips setup when checkpointer is MemorySaver."""
    mocker.patch("src.telegram_bot.redis_checkpointer", MemorySaver())
    await post_init(MagicMock(spec=Application))


@pytest.mark.anyio
async def test_post_init_with_async_checkpointer(mocker):
    """Check that post_init calls asetup() when the checkpointer provides it."""
    mock_saver = MagicMock()
    mock_saver.asetup = AsyncMock()
    mocker.patch("src.telegram_bot.redis_checkpointer", mock_saver)

    await post_init(MagicMock(spec=Application))
    mock_saver.asetup.assert_awaited_once()


@pytest.mark.anyio
async def test_chart_file_path_preserved_and_old_messages_trimmed_in_purger():
    """Check node_purge_state preserves chart_file_path and emits RemoveMessage for overflowing history."""
    sample_state = {
        "messages": [HumanMessage(content=f"msg {i}", id=f"m{i}") for i in range(settings.max_history_messages + 2)],
        "security_status": "SAFE",
        "chat": False,
        "sql_data_output": [{"ticker": "HPG", "price": 28500}],
        "rag_text_output": "Financial report context",
        "chart_status_msg": "Rendered successfully",
        "chart_file_path": "data/exports/session_chart.png",
        "activated_intents": ["RENDER_CHART"],
        "chart_mode": "candlestick",
        "retry_count": 0,
        "next_worker": "PURGE",
    }

    purged_dict = await node_purge_state(sample_state)

    assert "chart_file_path" not in purged_dict
    assert purged_dict["next_worker"] == "FINISH"
    assert purged_dict["sql_data_output"] == []
    assert purged_dict["current_target"] == "UNKNOWN"
    removed = [m for m in purged_dict["messages"] if isinstance(m, RemoveMessage)]
    assert [m.id for m in removed] == ["m0", "m1"]


def test_split_telegram_message():
    """Check that split_telegram_message keeps all chunks within max_chars."""
    assert split_telegram_message("Hello world") == ["Hello world"]

    long_text = "Paragraph one\n\n" + ("x" * 3000) + "\n\nParagraph two\n\n" + ("y" * 3000)
    chunks = split_telegram_message(long_text, max_chars=4000)
    assert len(chunks) >= 2
    assert all(len(chunk) <= 4000 for chunk in chunks)


@pytest.mark.anyio
async def test_send_and_cleanup_chart_success_and_error(tmp_path):
    """Check that _send_and_cleanup_chart deletes temp file both after upload success and failure."""
    test_file = tmp_path / "temp_chart.png"
    test_file.write_bytes(b"dummy_image_data")

    mock_context = MagicMock()
    mock_context.bot.send_chat_action = AsyncMock()
    mock_context.bot.send_photo = AsyncMock()
    mock_context.bot.send_message = AsyncMock()

    await _send_and_cleanup_chart(context=mock_context, chat_id=123456, chart_path=str(test_file), caption="Test chart")
    mock_context.bot.send_chat_action.assert_awaited_once_with(chat_id=123456, action="upload_photo")
    mock_context.bot.send_photo.assert_awaited_once()
    assert not test_file.exists()

    fail_file = tmp_path / "fail_chart.png"
    fail_file.write_bytes(b"dummy_image_data")
    mock_context.bot.send_photo = AsyncMock(side_effect=RuntimeError("telegram upload error"))
    await _send_and_cleanup_chart(context=mock_context, chat_id=123456, chart_path=str(fail_file), caption="Test chart")
    mock_context.bot.send_message.assert_awaited_once()
    assert not fail_file.exists()


def test_get_checkpointer_fallback_and_redis_reachable(mocker):
    """Check get_checkpointer uses MemorySaver when unreachable and AsyncRedisSaver when reachable."""
    mocker.patch("socket.create_connection", side_effect=ConnectionRefusedError("Connection refused"))
    assert isinstance(get_checkpointer(), MemorySaver)

    mocker.patch("socket.create_connection", return_value=MagicMock())
    mock_saver = MagicMock(spec=BaseCheckpointSaver)
    mock_redis_cls = mocker.patch("src.agent.graph.AsyncRedisSaver", return_value=mock_saver)
    assert get_checkpointer() is mock_saver
    mock_redis_cls.assert_called_once_with(redis_url=f"redis://{settings.redis_host}:{settings.redis_port}")


def test_provider_labels_sync_with_settings():
    """Check that provider labels reflect active settings rather than hardcoded stale model names."""
    labels = get_provider_labels()
    assert set(labels.keys()) == {"local", "openai", "gemini", "deepseek"}
    assert settings.analyst_api_model in labels["openai"]
    assert settings.llm_analyst_model in labels["local"]
    kb = get_model_keyboard("openai")
    assert [btn.callback_data for row in kb.inline_keyboard for btn in row] == [
        "set_model:local", "set_model:openai", "set_model:gemini", "set_model:deepseek"
    ]
    assert kb.inline_keyboard[0][1].text.startswith("✓ ")


def test_split_telegram_message_prefers_word_boundary():
    """Check that long single-line text splits on spaces instead of chopping mid-word."""
    text = " ".join(["ticker"] * 750)
    chunks = split_telegram_message(text, max_chars=100)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 100
        assert not chunk.startswith(" ") and not chunk.endswith(" ")


def test_format_user_error_hides_raw_tracebacks():
    """Check that _format_user_error maps internal errors to actionable Vietnamese recovery text."""
    msg = _format_user_error(RuntimeError("ClickHouse connection refused at localhost:8123"), ticker="HPG")
    assert "localhost" not in msg and "8123" not in msg and "[HPG]" in msg

    timeout_msg = _format_user_error(TimeoutError("Request timed out"))
    assert "/model" in timeout_msg


@pytest.mark.anyio
async def test_command_start_and_model_html_vietnamese():
    """Check that /start and /model render concise Vietnamese HTML without infra buzzwords."""
    update = MagicMock()
    update.effective_chat.id = 99001
    update.message.reply_text = AsyncMock()
    context = MagicMock()

    await command_start(update, context)
    start_text = update.message.reply_text.call_args.kwargs
    assert start_text["parse_mode"] == "HTML"
    start_body = update.message.reply_text.call_args.args[0]
    assert "ClickHouse" not in start_body and "Qdrant" not in start_body and "/analyze HPG" in start_body

    update.message.reply_text.reset_mock()
    await command_model(update, context)
    assert update.message.reply_text.call_args.kwargs["parse_mode"] == "HTML"
    assert len(update.message.reply_text.call_args.kwargs["reply_markup"].inline_keyboard) == 2


@pytest.mark.anyio
async def test_handle_model_callback_validation_and_duplicate():
    """Check invalid callback_data rejection and duplicate-selection guard."""
    USER_MODEL_PREFERENCES.pop(99002, None)
    context = MagicMock()

    bad_update = MagicMock()
    bad_update.effective_chat.id = 99002
    bad_update.callback_query.data = "set_model:unknown_xyz"
    bad_update.callback_query.answer = AsyncMock()
    await handle_model_callback(bad_update, context)
    bad_update.callback_query.answer.assert_awaited_once()
    assert bad_update.callback_query.answer.call_args.kwargs.get("show_alert") is True

    same_update = MagicMock()
    same_update.effective_chat.id = 99002
    same_update.callback_query.data = f"set_model:{settings.analyst_llm_provider}"
    same_update.callback_query.answer = AsyncMock()
    same_update.callback_query.edit_message_text = AsyncMock()
    await handle_model_callback(same_update, context)
    same_update.callback_query.edit_message_text.assert_not_called()

    switch_update = MagicMock()
    switch_update.effective_chat.id = 99002
    target_provider = "deepseek" if settings.analyst_llm_provider != "deepseek" else "local"
    switch_update.callback_query.data = f"set_model:{target_provider}"
    switch_update.callback_query.answer = AsyncMock()
    switch_update.callback_query.edit_message_text = AsyncMock()
    await handle_model_callback(switch_update, context)
    assert USER_MODEL_PREFERENCES[99002] == target_provider
    switch_update.callback_query.edit_message_text.assert_awaited_once()
    USER_MODEL_PREFERENCES.pop(99002, None)


@pytest.mark.anyio
async def test_handle_analyze_and_user_message_error_recovery(mocker):
    """Check /analyze missing args hint and graceful error recovery without raw exceptions."""
    context = MagicMock()
    context.bot.send_chat_action = AsyncMock()
    context.args = []

    update = MagicMock()
    update.effective_chat.id = 99003
    update.message.reply_text = AsyncMock()

    await handle_analyze_command(update, context)
    assert update.message.reply_text.call_args.kwargs["parse_mode"] == "HTML"
    assert "/analyze HPG" in update.message.reply_text.call_args.args[0]

    status_msg = MagicMock()
    status_msg.delete = AsyncMock()
    update.message.reply_text = AsyncMock(side_effect=[status_msg, None])
    update.message.text = "Phân tích HPG"
    mocker.patch("src.telegram_bot.process_agent_workflow", side_effect=TimeoutError("secret internal timeout"))

    await handle_user_message(update, context)
    final_reply = update.message.reply_text.call_args_list[-1].args[0]
    assert "secret internal timeout" not in final_reply
    assert "/model" in final_reply
    status_msg.delete.assert_awaited_once()


@pytest.mark.anyio
async def test_process_agent_workflow_passes_thread_provider_langfuse_and_handles_empty(mocker):
    """Check process_agent_workflow forwards thread_id, selected provider, Langfuse handler, and falls back when empty."""
    USER_MODEL_PREFERENCES[777] = "deepseek"
    try:
        fake_handler = MagicMock()
        mocker.patch("src.telegram_bot.get_langfuse_handler", return_value=fake_handler)
        mock_flush = mocker.patch("src.telegram_bot.flush_langfuse_handler")
        mock_ainvoke = mocker.patch(
            "src.telegram_bot.app.ainvoke",
            new=AsyncMock(return_value={"messages": [HumanMessage(content="OK")], "chart_file_path": "c.png"}),
        )

        reply, chart_path = await process_agent_workflow("Phân tích HPG", chat_id=777)
        assert reply == "OK" and chart_path == "c.png"
        invoke_inputs, invoke_cfg = mock_ainvoke.call_args.args[0], mock_ainvoke.call_args.kwargs["config"]
        assert invoke_inputs["analyst_provider"] == "deepseek"
        assert invoke_cfg["configurable"]["thread_id"] == "telegram_user_777"
        assert invoke_cfg["callbacks"] == [fake_handler]
        mock_flush.assert_called_once_with(fake_handler)

        mock_ainvoke.return_value = {"messages": []}
        empty_reply, empty_chart = await process_agent_workflow("Phân tích HPG", chat_id=777)
        assert "Hệ thống chưa tạo được phản hồi" in empty_reply and empty_chart is None
    finally:
        USER_MODEL_PREFERENCES.pop(777, None)


def test_get_langfuse_handler_returns_fresh_instance_and_flushes(monkeypatch):
    """Check Langfuse v2 CallbackHandler works across requests without caching or TypeError."""
    class FakeCallbackHandler:
        def __init__(self, public_key: str, secret_key: str, host: str) -> None:
            self.public_key = public_key
            self.secret_key = secret_key
            self.host = host
            self.flushed = False

        def flush(self) -> None:
            self.flushed = True

    fake_callback_mod = types.SimpleNamespace(CallbackHandler=FakeCallbackHandler)
    monkeypatch.setitem(sys.modules, "langfuse", types.SimpleNamespace(__path__=[], callback=fake_callback_mod))
    monkeypatch.setitem(sys.modules, "langfuse.callback", fake_callback_mod)
    monkeypatch.setattr(settings, "langfuse_public_key", "pk-lf-test")
    monkeypatch.setattr(settings, "langfuse_secret_key", "sk-lf-test")
    monkeypatch.setattr(settings, "langfuse_host", "http://localhost:3000")

    h1 = get_langfuse_handler()
    h2 = get_langfuse_handler()
    assert h1 is not None and h2 is not None and h1 is not h2
    flush_langfuse_handler(h1)
    assert h1.flushed is True
