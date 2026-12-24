"""FastAPI package exports."""

from vicaption.api.main import app, get_service
from vicaption.api.services import ViCaptionService

__all__ = ["app", "get_service", "ViCaptionService"]
