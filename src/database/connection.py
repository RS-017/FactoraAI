"""SQLAlchemy 2.x PostgreSQL engine, connection pooling, and session lifecycle management."""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Generator, Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from src.utils.logger import get_logger

logger = get_logger("factora_ai.database.connection")


class DatabaseManager:
    """Manages SQLAlchemy Engine and SessionLocal lifecycle."""

    def __init__(self, database_url: Optional[str] = None) -> None:
        self.database_url = (
            database_url
            if database_url is not None
            else (os.getenv("DATABASE_URL") or "").strip()
        )
        self.engine: Optional[Engine] = None
        self.SessionLocal: Optional[sessionmaker[Session]] = None

        if self.database_url:
            kwargs: dict = {"pool_pre_ping": True, "future": True}
            if not self.database_url.startswith("sqlite"):
                kwargs.update({"pool_size": 5, "max_overflow": 10, "pool_timeout": 10})
            self.engine = create_engine(self.database_url, **kwargs)
            self.SessionLocal = sessionmaker(
                bind=self.engine, autoflush=False, autocommit=False, expire_on_commit=False
            )

    def is_configured(self) -> bool:
        return self.engine is not None and self.SessionLocal is not None

    def check_health(self) -> dict[str, str]:
        if not self.is_configured() or self.engine is None:
            return {"status": "not_configured", "detail": "DATABASE_URL is not set."}
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return {"status": "connected", "detail": "PostgreSQL connection healthy."}
        except Exception as exc:
            logger.warning("Database health check failed: %s", type(exc).__name__)
            return {"status": "unavailable", "detail": f"Connection failed ({type(exc).__name__})."}

    @contextmanager
    def session_scope(self) -> Generator[Session, None, None]:
        """Provide a transactional session scope with automatic rollback on failure."""
        if self.SessionLocal is None:
            raise RuntimeError("Database is not configured.")
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def dispose(self) -> None:
        if self.engine is not None:
            self.engine.dispose()
            logger.info("Database engine disposed.")
