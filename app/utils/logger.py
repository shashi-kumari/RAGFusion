from loguru import logger

from app.config.settings import get_settings


_configured = False


def setup_logger() -> None:
    global _configured
    if _configured:
        return
    settings = get_settings()
    logger.remove()
    logger.add(
        sink=lambda message: print(message, end=""),
        level=settings.log_level,
        backtrace=False,
        diagnose=False,
    )
    _configured = True
