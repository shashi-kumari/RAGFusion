from fastapi import FastAPI

from app.api.routes import router
from app.config.settings import get_settings
from app.utils.logger import setup_logger

setup_logger()
settings = get_settings()

app = FastAPI(title=settings.app_name)
app.include_router(router)
