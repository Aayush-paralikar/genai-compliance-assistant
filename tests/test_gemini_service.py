"""Tests for GeminiService error handling, missing API key, retries, and Interactions API usage."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from google.genai import _interactions_errors

from src.config import AppConfig, load_config
from src.gemini_service import GeminiConfigurationError, GeminiService, GeminiServiceError
from src.schemas import AnswerStatus, GroundedAnswerLLM


def _cfg(api_key: str | None = "dummy-test-key", max_retries: int = 3) -> AppConfig:
    return AppConfig(
        gemini_api_key=api_key,
        gemini_model="gemini-4-hydrogen",
        gemini_model_from_env=True,
        gemini_model_is_placeholder=False,
        max_retries=max_retries,
    )


def test_missing_api_key_raises_configuration_error_without_secret_leak() -> None:
    service = GeminiService(config=_cfg(api_key=None))
    with pytest.raises(GeminiConfigurationError, match="GEMINI_API_KEY is not configured"):
        service.generate_structured("test", "sys", GroundedAnswerLLM)


def test_placeholder_api_key_treated_as_unconfigured(tmp_path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=YOUR_API_KEY_HERE\nGEMINI_MODEL=YOUR_SUPPORTED_MODEL_ID\n", encoding="utf-8")
    cfg = load_config(env_path=env_file)
    assert cfg.is_api_key_configured is False
    assert cfg.gemini_model_is_placeholder is True


def test_successful_interactions_call_uses_store_false_and_validates_schema() -> None:
    captured_kwargs = {}

    class FakeInteractions:
        def create(self, **kwargs):
            captured_kwargs.update(kwargs)
            return SimpleNamespace(
                output_text=(
                    '{"answer":"Retention is 7 years.","evidence_summary":"Page 5.",'
                    '"cited_chunk_ids":["c1"],"cited_pages":[5],'
                    '"supporting_excerpts":["retained for seven (7) years"],'
                    '"answer_status":"SUPPORTED","facts_vs_interpretation":"Fact.",'
                    '"limitations":"Human review advised."}'
                )
            )

    fake_client = SimpleNamespace(interactions=FakeInteractions())
    service = GeminiService(config=_cfg(), client=fake_client)
    res = service.generate_structured("Q", "Sys", GroundedAnswerLLM)

    assert res.answer_status == AnswerStatus.SUPPORTED
    assert captured_kwargs["model"] == "gemini-4-hydrogen"
    assert captured_kwargs["store"] is False
    assert captured_kwargs["response_format"]["mime_type"] == "application/json"
    assert "temperature" not in captured_kwargs["generation_config"]


def test_transient_timeout_retries_then_succeeds() -> None:
    attempts = {"count": 0}
    sleeps: list[float] = []

    class FlakyInteractions:
        def create(self, **kwargs):
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise _interactions_errors.APITimeoutError(request=None)  # type: ignore[arg-type]
            return SimpleNamespace(
                output_text=(
                    '{"answer":"This information was not found in the provided document.",'
                    '"evidence_summary":"None.","cited_chunk_ids":[],"cited_pages":[],'
                    '"supporting_excerpts":[],"answer_status":"NOT_FOUND",'
                    '"facts_vs_interpretation":"Fact.","limitations":"None."}'
                )
            )

    service = GeminiService(
        config=_cfg(max_retries=3),
        client=SimpleNamespace(interactions=FlakyInteractions()),
        sleep_fn=sleeps.append,
    )
    res = service.generate_structured("Q", "Sys", GroundedAnswerLLM)
    assert res.answer_status == AnswerStatus.NOT_FOUND
    assert attempts["count"] == 3
    assert sleeps == [1.0, 2.0]


def test_non_retryable_connection_or_auth_error_does_not_retry_auth() -> None:
    attempts = {"count": 0}

    class FakeResponse:
        status_code = 401
        request = None

    class BadAuthInteractions:
        def create(self, **kwargs):
            attempts["count"] += 1
            raise _interactions_errors.AuthenticationError(
                "API key not valid",
                response=FakeResponse(),  # type: ignore[arg-type]
                body={"error": "invalid"},
            )

    service = GeminiService(
        config=_cfg(max_retries=3),
        client=SimpleNamespace(interactions=BadAuthInteractions()),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(GeminiServiceError, match="Authentication failed"):
        service.generate_structured("Q", "Sys", GroundedAnswerLLM)
    assert attempts["count"] == 1
