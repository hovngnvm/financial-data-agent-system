from typing import Any
from src.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


def get_langfuse_handler() -> Any | None:
    """Return a fresh Langfuse v2 callback handler when credentials are configured."""
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return None
    try:
        from langfuse.callback import CallbackHandler
        handler = CallbackHandler(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
        logger.info(f"Langfuse telemetry tracing enabled connected to {settings.langfuse_host}")
        return handler
    except Exception as e:
        logger.warning(f"Failed to initialize Langfuse callback handler: {e}")
        return None


def flush_langfuse_handler(handler: Any | None) -> None:
    """Flush pending Langfuse traces for the request handler."""
    if handler is None:
        return
    try:
        handler.flush()
    except Exception:
        pass

