from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class Settings:
    # Artifact path for the trained router (classifier + vectorizer).
    router_artifact_path: str = os.getenv(
        "ROUTER_ARTIFACT_PATH", "models/router.joblib"
    )

    # Used only for optional transformer-based features (not required for defaults).
    embedding_model_name: str = os.getenv(
        "EMBEDDING_MODEL_NAME", "distilbert-base-uncased"
    )

    # Fallback routing when model artifacts are missing.
    # Format: JSON object is not required; we keep it simple and production-safe.
    # Keys are route identifiers; values are keyword lists.
    fallback_keywords: Dict[str, list[str]] = None  # type: ignore[assignment]

    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    # LLM API settings
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_timeout_seconds: float = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "30"))

    # Selected model -> provider model mapping (easy to swap via env)
    cheap_model_name: str = os.getenv("CHEAP_MODEL_NAME", "gpt-3.5-turbo")
    mid_model_name: str = os.getenv("MID_MODEL_NAME", "gpt-4o-mini")
    expensive_model_name: str = os.getenv("EXPENSIVE_MODEL_NAME", "gpt-4o")

    def __post_init__(self) -> None:
        # Frozen dataclasses can't be mutated; so we populate defaults via object.__setattr__.
        if self.fallback_keywords is None:
            object.__setattr__(
                self,
                "fallback_keywords",
                {
                    "sql": ["sql", "query", "select", "from", "where", "join"],
                    "code": ["code", "python", "javascript", "bug", "error", "stack trace"],
                    "math": ["math", "equation", "derivative", "integral", "probability"],
                    "general": ["explain", "summarize", "overview", "help"],
                },
            )


def get_settings() -> Settings:
    return Settings()

