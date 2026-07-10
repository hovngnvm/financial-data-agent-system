import pytest
from unittest.mock import AsyncMock, MagicMock
from telegram.ext import Application
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver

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
    split_telegram_message,
)
from src.agent.nodes.analyst import node_purge_state
from src.agent.graph import get_checkpointer
from src.config import settings


@pytest.mark.anyio
async def test_post_init_with_memory_saver(mocker):
    """Check that post_init skips setup when checkpointer is MemorySaver."""
    mocker.patch("src.telegram_bot.redis_checkpointer", MemorySaver())
    mock_app = MagicMock(spec=Application)

    # Should not raise AttributeError
    await post_init(mock_app)


@pytest.mark.anyio
async def test_post_init_with_async_checkpointer(mocker):
    """Check that post_init calls asetup() when the checkpointer provides it."""
    mock_saver = MagicMock()
    mock_saver.asetup = AsyncMock()
    mocker.patch("src.telegram_bot.redis_checkpointer", mock_saver)
    mock_app = MagicMock(spec=Application)

    await post_init(mock_app)
    mock_saver.asetup.assert_awaited_once()


@pytest.mark.anyio
async def test_chart_file_path_preserved_through_state_purger():
    """Check that node_purge_state keeps chart_file_path in state."""
    sample_state = {
        "security_status": "SAFE",
        "chat": False,
        "sql_data_output": [{"ticker": "HPG", "price": 28500}],
        "rag_text_output": "Financial report context",
        "chart_status_msg": "Rendered successfully",
        "chart_file_path": "data/exports/session_chart.png",
        "activated_intents": ["RENDER_CHART"],
        "chart_mode": "candlestick",
        "retry_count": 0,
        "next_worker": "PURGE"
    }

    purged_dict = await node_purge_state(sample_state)

    # chart_file_path must NOT be overwritten with None in purged state dict
    assert "chart_file_path" not in purged_dict
    assert purged_dict["next_worker"] == "FINISH"
    assert purged_dict["sql_data_output"] == []
    assert purged_dict["current_target"] == "UNKNOWN"


def test_split_telegram_message():
    """Check that split_telegram_message keeps all chunks within max_chars."""
    short_text = "Hello world"
    assert split_telegram_message(short_text) == [short_text]

    long_text = "Paragraph one\n\n" + ("x" * 3000) + "\n\nParagraph two\n\n" + ("y" * 3000)
    chunks = split_telegram_message(long_text, max_chars=4000)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert len(chunk) <= 4000


@pytest.mark.anyio
async def test_send_and_cleanup_chart(tmp_path):
    """Check that _send_and_cleanup_chart sends the photo and deletes the temp file."""
    test_file = tmp_path / "temp_chart.png"
    test_file.write_bytes(b"dummy_image_data")
    assert test_file.exists()

    mock_context = MagicMock()
    mock_context.bot.send_chat_action = AsyncMock()
    mock_context.bot.send_photo = AsyncMock()

    await _send_and_cleanup_chart(
        context=mock_context,
        chat_id=123456,
        chart_path=str(test_file),
        caption="Test chart"
    )

    mock_context.bot.send_chat_action.assert_awaited_once_with(chat_id=123456, action="upload_photo")
    mock_context.bot.send_photo.assert_awaited_once()
    assert not test_file.exists(), "Temporary chart file should be deleted after delivery"


def test_get_checkpointer_fallback(mocker):
    """Check that get_checkpointer falls back to MemorySaver when Redis is unreachable."""
    mocker.patch("socket.create_connection", side_effect=ConnectionRefusedError("Connection refused"))
    checkpointer = get_checkpointer()
    assert isinstance(checkpointer, MemorySaver)


def test_redis_checkpointer_instance():
    """Check that get_checkpointer returns a valid BaseCheckpointSaver."""
    saver = get_checkpointer()
    assert isinstance(saver, BaseCheckpointSaver)
    assert hasattr(saver, "asetup") or hasattr(saver, "get_tuple")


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
        assert not chunk.startswith(" ")
        assert not chunk.endswith(" ")


def test_format_user_error_hides_raw_tracebacks():
    """Check that _format_user_error maps internal errors to actionable Vietnamese recovery text."""
    msg = _format_user_error(RuntimeError("ClickHouse connection refused at localhost:8123"), ticker="HPG")
    assert "localhost" not in msg
    assert "8123" not in msg
    assert "[HPG]" in msg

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
    assert "ClickHouse" not in start_body
    assert "Qdrant" not in start_body
    assert "/analyze HPG" in start_body

    update.message.reply_text.reset_mock()
    await command_model(update, context)
    assert update.message.reply_text.call_args.kwargs["parse_mode"] == "HTML"
    kb = update.message.reply_text.call_args.kwargs["reply_markup"]
    assert len(kb.inline_keyboard) == 2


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

