"""FastAPI application entry point shim re-exporting ``src.api.main:app``."""

from src.api.main import app, create_app

__all__ = ["app", "create_app"]
