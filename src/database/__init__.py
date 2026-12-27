"""PostgreSQL database connection, ORM models, and repositories."""

from src.database.connection import DatabaseManager
from src.database.models import (
    AnalysisRecord,
    Base,
    EvidenceRecord,
    ExtractedClaimRecord,
    MLPredictionRecord,
    ModelMetadataRecord,
    VerificationSummaryRecord,
)
from src.database.repositories import AnalysisRepository

__all__ = [
    "AnalysisRecord",
    "AnalysisRepository",
    "Base",
    "DatabaseManager",
    "EvidenceRecord",
    "ExtractedClaimRecord",
    "MLPredictionRecord",
    "ModelMetadataRecord",
    "VerificationSummaryRecord",
]
