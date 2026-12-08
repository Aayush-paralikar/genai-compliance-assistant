"""Application configuration and environment management.

Loads environment variables from a local `.env` file using `python-dotenv`
without ever exposing secrets in logs or source code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
PLACEHOLDER_API_KEYS = frozenset({"", "YOUR_API_KEY_HERE", "REPLACE_ME"})
PLACEHOLDER_MODEL_IDS = frozenset({"", "YOUR_SUPPORTED_MODEL_ID", "REPLACE_ME"})

RECOMMENDED_MODELS = (
    "gemini-4-hydrogen",
    "gemini-4-argon",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
)


def _parse_int_env(name: str, default: int, minimum: int, maximum: int) -> int:
    """Safely parse a bounded integer environment variable."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def _parse_float_env(name: str, default: float, minimum: float, maximum: float) -> float:
    """Safely parse a bounded float environment variable."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime configuration for the compliance review assistant."""

    gemini_api_key: Optional[str]
    gemini_model: str
    gemini_model_from_env: bool
    gemini_model_is_placeholder: bool
    max_upload_mb: int = 10
    max_pages: int = 50
    chunk_size: int = 1000
    chunk_overlap: int = 180
    top_k_chunks: int = 5
    min_similarity_threshold: float = 0.05
    max_retries: int = 3
    request_timeout_seconds: float = 60.0

    @property
    def max_upload_bytes(self) -> int:
        """Maximum allowed PDF upload size in bytes."""
        return self.max_upload_mb * 1024 * 1024

    @property
    def is_api_key_configured(self) -> bool:
        """Return True if a non-placeholder Gemini API key is present."""
        return bool(
            self.gemini_api_key
            and self.gemini_api_key.strip() not in PLACEHOLDER_API_KEYS
        )

    @property
    def api_key_status_label(self) -> str:
        """Return a safe, secret-free human-readable API key status."""
        if self.is_api_key_configured:
            return "Configured (stored safely in environment)"
        return "Not configured"


def load_config(env_path: Optional[Path] = None) -> AppConfig:
    """Load configuration from environment variables and `.env` file."""
    dotenv_file = env_path or (BASE_DIR / ".env")
    if dotenv_file.exists():
        load_dotenv(dotenv_path=dotenv_file, override=False)
    else:
        load_dotenv(override=False)

    raw_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    api_key = None if raw_api_key in PLACEHOLDER_API_KEYS else raw_api_key

    raw_model = os.getenv("GEMINI_MODEL", "").strip()
    is_placeholder_model = raw_model in PLACEHOLDER_MODEL_IDS
    gemini_model = DEFAULT_GEMINI_MODEL if is_placeholder_model else raw_model

    chunk_size = _parse_int_env("CHUNK_SIZE", default=1000, minimum=300, maximum=4000)
    chunk_overlap = _parse_int_env(
        "CHUNK_OVERLAP", default=180, minimum=0, maximum=max(0, chunk_size - 50)
    )

    return AppConfig(
        gemini_api_key=api_key,
        gemini_model=gemini_model,
        gemini_model_from_env=bool(raw_model) and not is_placeholder_model,
        gemini_model_is_placeholder=raw_model in {"YOUR_SUPPORTED_MODEL_ID", "REPLACE_ME"},
        max_upload_mb=_parse_int_env("MAX_UPLOAD_MB", default=10, minimum=1, maximum=50),
        max_pages=_parse_int_env("MAX_PAGES", default=50, minimum=1, maximum=200),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k_chunks=_parse_int_env("TOP_K_CHUNKS", default=5, minimum=1, maximum=15),
        min_similarity_threshold=_parse_float_env(
            "MIN_SIMILARITY_THRESHOLD", default=0.05, minimum=0.0, maximum=0.9
        ),
        max_retries=_parse_int_env("GEMINI_MAX_RETRIES", default=3, minimum=1, maximum=5),
        request_timeout_seconds=_parse_float_env(
            "GEMINI_TIMEOUT_SECONDS", default=60.0, minimum=10.0, maximum=180.0
        ),
    )
