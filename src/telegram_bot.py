import asyncio
import contextlib
import html
import inspect
from pathlib import Path
from telegram import BotCommand, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.error import BadRequest, NetworkError, TelegramError
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    CallbackQueryHandler,
    filters,
    ContextTypes
)
from langchain_core.messages import HumanMessage
from src.agent.callbacks import get_langfuse_handler
from src.config import settings
from src.utils.logger import get_logger
from src.agent.graph import app, redis_checkpointer

logger = get_logger(__name__)

TELEGRAM_BOT_TOKEN: str = settings.telegram_bot_token
TYPING_HEARTBEAT_SECONDS: float = 4.5

# Per-chat LLM provider choice; falls back to settings when unset
USER_MODEL_PREFERENCES: dict[int, str] = {}

PROVIDER_SHORT_NAMES: dict[str, str] = {
    "local": "Local",
    "openai": "OpenAI",
    "gemini": "Gemini",
    "deepseek": "DeepSeek",
}


def get_provider_labels() -> dict[str, str]:
    """Return provider labels synchronized with active model settings."""
    gemini_model = (
        settings.analyst_api_model
        if "gemini" in settings.analyst_api_model.lower()
        else "gemini-1.5-flash"
    )
    return {
        "local": f"Local ({settings.llm_analyst_model})",
        "openai": f"OpenAI ({settings.analyst_api_model})",
        "gemini": f"Gemini ({gemini_model})",
        "deepseek": "DeepSeek (deepseek-chat)",
    }


PROVIDER_LABELS: dict[str, str] = get_provider_labels()


def _extract_ticker_from_chart_path(chart_path: str | None) -> str | None:
    """Extract the ticker token from `chart_<TICKER>_<uid>.png` when present."""
    if not chart_path:
        return None
    parts = Path(chart_path).stem.split("_")
    if len(parts) >= 3 and parts[0] == "chart" and parts[1] and parts[1] != "UNKNOWN":
        return parts[1].upper()
    return None


def _format_user_error(exc: Exception, ticker: str | None = None) -> str:
    """Map internal exceptions to actionable Vietnamese recovery guidance."""
    detail = str(exc).lower()
    prefix = f"[{ticker}] " if ticker else ""
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)) or "timed out" in detail or "timeout" in detail:
        return (
            f"{prefix}Yêu cầu xử lý quá thời gian phản hồi.\n"
            "Vui lòng thử lại sau ít phút hoặc chuyển sang mô hình khác bằng /model."
        )
    if any(tok in detail for tok in ("api_key", "unauthorized", "401", "429", "rate limit", "quota", "ollama")):
        return (
            f"{prefix}Mô hình AI hiện tại đang bận hoặc chưa sẵn sàng.\n"
            "Vui lòng thử lại hoặc đổi mô hình khác bằng /model."
        )
    if isinstance(exc, NetworkError) or any(tok in detail for tok in ("connection", "refused", "clickhouse", "qdrant", "redis")):
        return (
            f"{prefix}Kết nối tới nguồn dữ liệu thị trường đang gián đoạn.\n"
            "Vui lòng thử lại sau ít phút."
        )
    return (
        f"{prefix}Không thể hoàn tất yêu cầu lúc này.\n"
        "Vui lòng thử lại với câu hỏi cụ thể hơn hoặc dùng /analyze HPG."
    )


async def _typing_heartbeat(context: ContextTypes.DEFAULT_TYPE, chat_id: int) -> None:
    """Keep Telegram's typing indicator active while a slow agent run executes."""
    try:
        while True:
            try:
                await context.bot.send_chat_action(chat_id=chat_id, action="typing")
            except Exception:
                pass
            await asyncio.sleep(TYPING_HEARTBEAT_SECONDS)
    except asyncio.CancelledError:
        pass


async def _run_with_progress(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    status_text: str,
    user_message: str,
    chat_id: int,
) -> tuple[str, str | None]:
    """Run the agent workflow while showing a temporary status message and typing indicator."""
    status_msg = None
    if update.message is not None:
        with contextlib.suppress(TelegramError, Exception):
            status_msg = await update.message.reply_text(status_text)

    heartbeat = asyncio.create_task(_typing_heartbeat(context, chat_id))
    try:
        return await process_agent_workflow(user_message, chat_id)
    finally:
        heartbeat.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await heartbeat
        if status_msg is not None:
            with contextlib.suppress(TelegramError, Exception):
                await status_msg.delete()


async def _send_and_cleanup_chart(
    context: ContextTypes.DEFAULT_TYPE, chat_id: int, chart_path: str | None, caption: str
) -> None:
    """Send the chart image to the user and delete the temporary file."""
    if not chart_path:
        return
    if Path(chart_path).exists():
        await context.bot.send_chat_action(chat_id=chat_id, action="upload_photo")
        try:
            with open(chart_path, "rb") as chart_img:
                await context.bot.send_photo(chat_id=chat_id, photo=chart_img, caption=caption[:1024])
        except Exception as exc:
            logger.error(f"Failed to upload chart '{chart_path}': {exc}")
            with contextlib.suppress(TelegramError, Exception):
                await context.bot.send_message(
                    chat_id=chat_id,
                    text="Đã tạo báo cáo nhưng không thể gửi ảnh biểu đồ. Vui lòng thử lại bằng /analyze."
                )
        finally:
            Path(chart_path).unlink(missing_ok=True)


def get_model_keyboard(current_provider: str) -> InlineKeyboardMarkup:
    """Build 2x2 inline keyboard buttons for choosing an LLM provider."""
    labels = get_provider_labels()
    btns = [
        InlineKeyboardButton(
            f"{'✓ ' if current_provider == p else ''}{PROVIDER_SHORT_NAMES.get(p, p)}",
            callback_data=f"set_model:{p}"
        )
        for p in labels
    ]
    rows = [btns[i:i + 2] for i in range(0, len(btns), 2)]
    return InlineKeyboardMarkup(rows)


def _format_model_menu_html(current_provider: str, header: str) -> str:
    """Format the provider switcher message safely in Telegram HTML."""
    labels = get_provider_labels()
    current_label = html.escape(labels.get(current_provider, current_provider))
    lines = [
        f"<b>{html.escape(header)}</b>",
        "",
        f"Đang dùng: <code>{current_label}</code>",
        "",
        "<b>Danh sách mô hình</b>",
    ]
    for label in labels.values():
        lines.append(f"• {html.escape(label)}")
    return "\n".join(lines)


async def command_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle the /start command and send a concise Vietnamese onboarding message."""
    if not update.message or not update.effective_chat:
        return
    chat_id = update.effective_chat.id
    labels = get_provider_labels()
    current_p = USER_MODEL_PREFERENCES.get(chat_id, settings.analyst_llm_provider)
    current_label = html.escape(labels.get(current_p, current_p))

    welcome_text = (
        "<b>FinAgent — Trợ lý phân tích tài chính</b>\n\n"
        f"Mô hình đang dùng: <code>{current_label}</code>\n\n"
        "<b>Lệnh nhanh</b>\n"
        "• <code>/analyze HPG</code> — Phân tích và vẽ biểu đồ kỹ thuật\n"
        "• <code>/model</code> — Đổi mô hình AI phân tích\n\n"
        "Hoặc gửi câu hỏi trực tiếp, ví dụ:\n"
        "<i>Phân tích xu hướng BTC và vẽ biểu đồ RSI</i>"
    )
    await update.message.reply_text(welcome_text, parse_mode="HTML")


async def command_model(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle the /model command and show provider selection buttons."""
    if not update.message or not update.effective_chat:
        return
    chat_id = update.effective_chat.id
    current_p = USER_MODEL_PREFERENCES.get(chat_id, settings.analyst_llm_provider)
    reply_text = _format_model_menu_html(current_p, "Chọn mô hình phân tích")
    keyboard = get_model_keyboard(current_p)
    await update.message.reply_text(reply_text, reply_markup=keyboard, parse_mode="HTML")


async def handle_model_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle inline button clicks that switch the chat's LLM provider."""
    query = update.callback_query
    if not query or not update.effective_chat:
        return

    chat_id = update.effective_chat.id
    callback_data = query.data or ""
    labels = get_provider_labels()

    if not callback_data.startswith("set_model:"):
        await query.answer("Thao tác không hợp lệ.", show_alert=True)
        return

    new_provider = callback_data.split("set_model:", 1)[1].strip()
    if new_provider not in labels:
        await query.answer("Mô hình không tồn tại.", show_alert=True)
        return

    previous_provider = USER_MODEL_PREFERENCES.get(chat_id, settings.analyst_llm_provider)
    if new_provider == previous_provider:
        await query.answer("Đang sử dụng mô hình này.")
        return

    await query.answer()
    USER_MODEL_PREFERENCES[chat_id] = new_provider
    provider_name = labels[new_provider]
    updated_text = _format_model_menu_html(new_provider, f"Đã chuyển sang {provider_name}")
    new_keyboard = get_model_keyboard(new_provider)
    try:
        await query.edit_message_text(text=updated_text, reply_markup=new_keyboard, parse_mode="HTML")
    except BadRequest as exc:
        if "message is not modified" not in str(exc).lower():
            raise
    logger.info(f"User {chat_id} switched analyst LLM provider to: {new_provider}")


async def process_agent_workflow(user_message: str, chat_id: int) -> tuple[str, str | None]:
    """Run the LangGraph workflow for a chat message with optional Langfuse tracing."""
    provider = USER_MODEL_PREFERENCES.get(chat_id, settings.analyst_llm_provider)
    handler = get_langfuse_handler()
    callbacks = [handler] if handler else []

    config = {
        "configurable": {"thread_id": f"telegram_user_{chat_id}"},
        "callbacks": callbacks
    }
    inputs = {
        "messages": [HumanMessage(content=user_message)],
        "analyst_provider": provider
    }

    final_state = await app.ainvoke(inputs, config=config)

    if handler and hasattr(handler, "langfuse") and handler.langfuse:
        try:
            handler.langfuse.flush()
        except Exception:
            pass

    chart_path = final_state.get("chart_file_path") if final_state else None

    if final_state and "messages" in final_state and final_state["messages"]:
        return final_state["messages"][-1].content, chart_path
    return "Hệ thống chưa tạo được phản hồi. Vui lòng thử lại với câu hỏi cụ thể hơn.", chart_path


def split_telegram_message(text: str, max_chars: int = 4000) -> list[str]:
    """Split text into chunks within Telegram's message limit, preferring paragraph/line/word boundaries."""
    if not text or len(text) <= max_chars:
        return [text] if text else [""]
    chunks: list[str] = []
    remaining = text
    min_soft_break = max_chars // 2
    while remaining:
        if len(remaining) <= max_chars:
            chunks.append(remaining)
            break
        split_idx = remaining.rfind("\n\n", 0, max_chars)
        if split_idx < min_soft_break:
            split_idx = remaining.rfind("\n", 0, max_chars)
        if split_idx < min_soft_break:
            split_idx = remaining.rfind(" ", 0, max_chars)
        if split_idx <= 0:
            split_idx = max_chars
        chunk = remaining[:split_idx].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_idx:].strip()
    return chunks or [""]


async def handle_user_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle incoming text messages and reply with the agent response."""
    if not update.message or not update.message.text or not update.effective_chat:
        return
    chat_id = update.effective_chat.id
    user_text = update.message.text.strip()
    if not user_text:
        return

    try:
        ai_response, chart_path = await _run_with_progress(
            update=update,
            context=context,
            status_text="Đang phân tích dữ liệu thị trường...",
            user_message=user_text,
            chat_id=chat_id,
        )
        for chunk in split_telegram_message(ai_response):
            if chunk:
                await update.message.reply_text(chunk)
        ticker_tag = _extract_ticker_from_chart_path(chart_path)
        caption = f"[{ticker_tag}] Biểu đồ phân tích kỹ thuật" if ticker_tag else "Biểu đồ phân tích kỹ thuật"
        await _send_and_cleanup_chart(context, chat_id, chart_path, caption=caption)
    except Exception as exc:
        logger.exception(f"Error processing Telegram user message: {exc}")
        await update.message.reply_text(_format_user_error(exc))


async def handle_analyze_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /analyze <ticker> [details] by running the analysis workflow."""
    if not update.message or not update.effective_chat:
        return
    chat_id = update.effective_chat.id
    if not context.args:
        usage = (
            "Vui lòng nhập mã tài sản sau lệnh.\n"
            "Ví dụ: <code>/analyze HPG</code> hoặc <code>/analyze BTC xu hướng RSI</code>"
        )
        await update.message.reply_text(usage, parse_mode="HTML")
        return

    ticker = context.args[0].upper().strip()
    extra_details = " ".join(context.args[1:]).strip() if len(context.args) > 1 else ""

    if extra_details:
        simulated_message = f"Phân tích chuyên sâu mã {ticker}, vẽ biểu đồ kỹ thuật và giải đáp yêu cầu: {extra_details}"
    else:
        simulated_message = f"Phân tích chuyên sâu mã {ticker} và vẽ biểu đồ kỹ thuật tổng quan của nó."

    try:
        ai_response, chart_path = await _run_with_progress(
            update=update,
            context=context,
            status_text=f"[{ticker}] Đang tổng hợp dữ liệu và vẽ biểu đồ...",
            user_message=simulated_message,
            chat_id=chat_id,
        )
        for chunk in split_telegram_message(ai_response):
            if chunk:
                await update.message.reply_text(chunk)
        await _send_and_cleanup_chart(
            context, chat_id, chart_path, caption=f"[{ticker}] Biểu đồ phân tích kỹ thuật"
        )
    except Exception as exc:
        logger.exception(f"Error executing /analyze for {ticker}: {exc}")
        await update.message.reply_text(_format_user_error(exc, ticker=ticker))


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Log Telegram polling errors without crashing the bot."""
    if isinstance(context.error, NetworkError):
        logger.warning(f"Telegram polling transient network drop ({context.error}). Auto-reconnecting...")
    else:
        logger.error(f"Telegram Bot error encountered: {context.error}", exc_info=context.error)


async def post_init(application: Application) -> None:
    """Run async setup for the LangGraph checkpointer and register bot commands."""
    if hasattr(redis_checkpointer, "asetup"):
        await redis_checkpointer.asetup()
        logger.info("LangGraph AsyncRedisSaver setup completed successfully.")
    else:
        logger.info(f"LangGraph checkpointer ({type(redis_checkpointer).__name__}) initialized (no async setup required).")

    bot = getattr(application, "bot", None)
    set_commands = getattr(bot, "set_my_commands", None)
    if callable(set_commands):
        commands = [
            BotCommand("start", "Hướng dẫn sử dụng FinAgent"),
            BotCommand("analyze", "Phân tích mã và vẽ biểu đồ (vd: /analyze HPG)"),
            BotCommand("model", "Chọn mô hình AI phân tích"),
        ]
        try:
            result = set_commands(commands)
            if inspect.isawaitable(result):
                await result
        except Exception as exc:
            logger.warning(f"Could not register Telegram bot commands: {exc}")


def main() -> None:
    """Start the Telegram bot in polling mode."""
    if not TELEGRAM_BOT_TOKEN:
        logger.error("Missing TELEGRAM_BOT_TOKEN in settings. Bot cannot start.")
        return

    application = Application.builder().token(TELEGRAM_BOT_TOKEN).post_init(post_init).build()

    application.add_error_handler(error_handler)
    application.add_handler(CommandHandler("start", command_start))
    application.add_handler(CommandHandler("model", command_model))
    application.add_handler(CommandHandler("analyze", handle_analyze_command))
    application.add_handler(CallbackQueryHandler(handle_model_callback))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_user_message))

    logger.info("FinAgent Telegram Bot is running in polling mode...")
    application.run_polling()
