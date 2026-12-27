"""Pydantic v2 request schemas with input validation and OpenAPI examples."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field, field_validator

MAX_ARTICLE_LENGTH = int(os.getenv("MAX_ARTICLE_LENGTH") or 50000)
ModelNameLiteral = Literal["bilstm", "bert", "hybrid"]


class PredictRequest(BaseModel):
    headline: str = Field(..., min_length=1, max_length=1000, examples=["Senate Passes Budget Bill"])
    text: str = Field(
        ...,
        min_length=1,
        max_length=MAX_ARTICLE_LENGTH,
        examples=["The Senate voted late Thursday to approve the annual spending package."],
    )
    model: ModelNameLiteral = Field(default="bilstm")
    include_explanation: bool = Field(default=False)

    @field_validator("headline", "text")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Field must not be empty or whitespace only.")
        return stripped


class VerifyRequest(BaseModel):
    headline: str = Field(..., min_length=1, max_length=1000, examples=["NASA launched Artemis I"])
    text: str = Field(
        ...,
        min_length=1,
        max_length=MAX_ARTICLE_LENGTH,
        examples=["NASA launched the Artemis I rocket from Kennedy Space Center on Nov. 16, 2022."],
    )
    max_claims: int = Field(default=5, ge=1, le=15)

    @field_validator("headline", "text")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Field must not be empty or whitespace only.")
        return stripped


class AnalyzeRequest(BaseModel):
    headline: str = Field(..., min_length=1, max_length=1000, examples=["NASA launched Artemis I"])
    text: str = Field(
        ...,
        min_length=1,
        max_length=MAX_ARTICLE_LENGTH,
        examples=["NASA launched the Artemis I rocket from Kennedy Space Center on Nov. 16, 2022."],
    )
    model: ModelNameLiteral = Field(default="bilstm")
    include_verification: bool = Field(default=True)
    include_explanation: bool = Field(default=False)
    max_claims: int = Field(default=5, ge=1, le=15)

    @field_validator("headline", "text")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Field must not be empty or whitespace only.")
        return stripped
