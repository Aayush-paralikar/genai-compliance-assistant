"""Dedicated Google Gemini API client wrapper using the official `google-genai` SDK.

Uses the recommended Gemini Interactions API (`client.interactions.create`) with
`store=False`, explicit `system_instruction`, and JSON Schema `response_format`
for structured, deterministic policy and compliance analysis.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Optional, Type, TypeVar

from google import genai
from google.genai import _interactions_errors, errors as genai_errors, types
from pydantic import BaseModel

from src.config import AppConfig, load_config
from src.response_validator import parse_structured_response, sanitize_output_text

logger = logging.getLogger(__name__)
SchemaT = TypeVar("SchemaT", bound=BaseModel)


class GeminiServiceError(Exception):
    """User-friendly error raised for API, network, model, or parsing failures."""

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.retryable = retryable


class GeminiConfigurationError(GeminiServiceError):
    """Raised when GEMINI_API_KEY is missing or misconfigured."""


def _extract_status_code(exc: BaseException) -> Optional[int]:
    """Read HTTP status code safely from Interactions or legacy SDK exceptions."""
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    return None


def _extract_error_text(exc: BaseException) -> str:
    """Return a secret-sanitized diagnostic message from an SDK exception."""
    raw = getattr(exc, "message", None) or str(exc) or exc.__class__.__name__
    return sanitize_output_text(str(raw))


def _classify_exception(exc: BaseException) -> GeminiServiceError:
    """Map SDK and transport exceptions to clear, actionable user messages."""
    status_code = _extract_status_code(exc)
    detail = _extract_error_text(exc)
    lower_detail = detail.lower()

    if isinstance(
        exc,
        (_interactions_errors.AuthenticationError, _interactions_errors.PermissionDeniedError),
    ) or status_code in (401, 403) or "api key not valid" in lower_detail or "api_key_invalid" in lower_detail:
        return GeminiServiceError(
            "Authentication failed with Google Gemini API. Verify that GEMINI_API_KEY in your "
            ".env file is valid and active.",
            status_code=status_code or 401,
            retryable=False,
        )

    if isinstance(exc, _interactions_errors.NotFoundError) or status_code == 404:
        return GeminiServiceError(
            "The configured Gemini model was not found or is unavailable for your API key. "
            "Check GEMINI_MODEL in your .env file and ensure it matches a currently supported model ID.",
            status_code=404,
            retryable=False,
        )

    if isinstance(exc, _interactions_errors.RateLimitError) or status_code == 429 or "resource_exhausted" in lower_detail:
        return GeminiServiceError(
            "Gemini API rate limit or quota reached (HTTP 429). Please wait briefly and try again.",
            status_code=429,
            retryable=True,
        )

    if isinstance(
        exc,
        (_interactions_errors.BadRequestError, _interactions_errors.UnprocessableEntityError),
    ) or status_code in (400, 422):
        return GeminiServiceError(
            f"Gemini API rejected the request (HTTP {status_code or 400}). Please check the configured "
            f"model parameters or reduce input size. Details: {detail[:240]}",
            status_code=status_code or 400,
            retryable=False,
        )

    if isinstance(
        exc,
        (_interactions_errors.APITimeoutError, _interactions_errors.APIConnectionError, TimeoutError, ConnectionError),
    ):
        return GeminiServiceError(
            "Network connection or request timeout while contacting the Google Gemini API. "
            "Check your internet connection and try again.",
            status_code=status_code,
            retryable=True,
        )

    if isinstance(exc, _interactions_errors.InternalServerError) or (status_code is not None and 500 <= status_code < 600):
        return GeminiServiceError(
            f"Temporary Google Gemini service error (HTTP {status_code or 503}). Please retry shortly.",
            status_code=status_code or 503,
            retryable=True,
        )

    if isinstance(exc, (genai_errors.APIError, _interactions_errors.GeminiNextGenAPIClientError)):
        is_transient = status_code in (408, 429, 500, 502, 503, 504)
        return GeminiServiceError(
            f"Gemini API error (HTTP {status_code or 'unknown'}): {detail[:240]}",
            status_code=status_code,
            retryable=is_transient,
        )

    return GeminiServiceError(
        f"Unexpected error communicating with Gemini API: {detail[:240]}",
        status_code=status_code,
        retryable=False,
    )


def _extract_interaction_text(interaction: Any) -> str:
    """Safely extract text output from an Interactions API response object."""
    output_text = getattr(interaction, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    # Fallback: check interaction.outputs or interaction.steps if output_text property is empty.
    outputs = getattr(interaction, "outputs", None) or []
    for item in reversed(outputs):
        text_val = getattr(item, "text", None)
        if isinstance(text_val, str) and text_val.strip():
            return text_val.strip()

    steps = getattr(interaction, "steps", None) or []
    for step in reversed(steps):
        if getattr(step, "type", None) == "model_output":
            for block in getattr(step, "content", None) or []:
                text_val = getattr(block, "text", None)
                if isinstance(text_val, str) and text_val.strip():
                    return text_val.strip()

    return ""


class GeminiService:
    """Thread-safe wrapper around `google.genai.Client` using the Interactions API."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        client: Optional[Any] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config or load_config()
        self.model_name = self.config.gemini_model
        self._sleep = sleep_fn
        self._client = client

    def _get_client(self) -> Any:
        """Lazily initialize the official Google GenAI client after checking API key."""
        if self._client is not None:
            return self._client

        if not self.config.is_api_key_configured:
            raise GeminiConfigurationError(
                "GEMINI_API_KEY is not configured. Add your key to a local .env file "
                "(copied from .env.example) to enable AI features."
            )

        # Disable SDK-level automatic retries so our service controls retry counts predictably.
        self._client = genai.Client(
            api_key=self.config.gemini_api_key,
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=1)
            ),
        )
        return self._client

    def generate_structured(
        self,
        prompt: str,
        system_instruction: str,
        response_schema: Type[SchemaT],
        max_output_tokens: int = 4096,
    ) -> SchemaT:
        """Call Gemini Interactions API with JSON schema constraints and transient-error retries."""
        client = self._get_client()
        schema_dict = response_schema.model_json_schema()

        last_error: Optional[GeminiServiceError] = None
        attempts = max(1, self.config.max_retries)

        for attempt in range(attempts):
            try:
                interaction = client.interactions.create(
                    model=self.model_name,
                    input=prompt,
                    system_instruction=system_instruction,
                    store=False,
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": schema_dict,
                    },
                    generation_config={
                        "max_output_tokens": max_output_tokens,
                    },
                    timeout=self.config.request_timeout_seconds,
                )
                raw_text = _extract_interaction_text(interaction)
                return parse_structured_response(raw_text, response_schema)
            except GeminiServiceError:
                raise
            except Exception as exc:
                # ResponseValidationError from malformed JSON is non-retryable after 1 extra try or surface clearly.
                if exc.__class__.__name__ == "ResponseValidationError":
                    last_error = GeminiServiceError(
                        f"Gemini returned malformed structured output: {exc}",
                        retryable=True,
                    )
                else:
                    last_error = _classify_exception(exc)

                logger.warning(
                    "Gemini request failed (attempt %d/%d, retryable=%s, status=%s).",
                    attempt + 1,
                    attempts,
                    last_error.retryable,
                    last_error.status_code,
                )

                if not last_error.retryable or attempt >= attempts - 1:
                    raise last_error from exc

                delay_seconds = min(8.0, 1.0 * (2**attempt))
                self._sleep(delay_seconds)

        assert last_error is not None
        raise last_error
