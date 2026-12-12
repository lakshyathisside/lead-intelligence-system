"""Tests for follow-up email generation, multi-LLM provider errors, and local-only isolation."""

from __future__ import annotations

import httpx
import pytest

from app.config import Settings
from app.email_generator import generate_follow_up_email
from app.llm_provider import (
    GroqProvider,
    LLMConfigurationError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMTimeoutError,
    OllamaProvider,
    get_llm_provider,
)
from tests.conftest import FakeLLMProvider


def test_follow_up_email_generation_mocked():
    provider = FakeLLMProvider(
        [
            {
                "email_subject": "Quotation Request: Commercial Solar Installation in Mumbai",
                "email_body": (
                    "Hi Rahul,\n\nThank you for reaching out regarding a solar installation "
                    "for your commercial building in Mumbai within the next month.\n\n"
                    "Could you share your building's roof area and an email/phone number "
                    "so our team can prepare a tailored quotation?"
                ),
                "recommended_next_action": "Request contact details and monthly electricity consumption.",
            }
        ]
    )

    draft = generate_follow_up_email(
        customer_name="Rahul",
        product_or_service="Solar installation for commercial building",
        budget_amount=800000.0,
        budget_currency="INR",
        location="Mumbai",
        purchase_timeline="Within one month",
        inquiry_intent="Quotation request",
        lead_priority="Warm Lead",
        original_inquiry="Hi, I'm Rahul from Mumbai...",
        tone="Professional",
        provider=provider,
    )
    assert "Mumbai" in draft.email_subject
    assert "Rahul" in draft.email_body
    assert draft.recommended_next_action


def test_missing_groq_api_key_raises_configuration_error():
    settings = Settings(
        llm_provider="groq",
        groq_api_key="your_groq_api_key_here",
        groq_model="llama-3.1-8b-instant",
        ollama_base_url="http://localhost:11434",
        ollama_model="qwen2.5:3b",
        database_url="sqlite:///:memory:",
        backend_url="http://127.0.0.1:8000",
        request_timeout=10,
    )
    with pytest.raises(LLMConfigurationError):
        get_llm_provider("groq", settings=settings)


def test_local_only_ollama_selection_ignores_groq_completely():
    called_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": '{"inquiry_intent": "General inquiry", "purchase_timeline": "Unknown", "classification_explanation": "Local test."}'
                }
            },
        )

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    ollama = OllamaProvider(
        base_url="http://localhost:11434",
        model_name="qwen2.5:3b",
        http_client=mock_client,
    )
    from app.lead_classifier import classify_lead

    res = classify_lead("Tell me about your services", ollama)
    assert res.inquiry_intent == "General inquiry"
    assert len(called_urls) == 1
    assert called_urls[0].startswith("http://localhost:11434/")
    assert all("groq.com" not in url for url in called_urls)


def test_groq_error_handling_auth_rate_limit_timeout():
    def auth_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "Invalid API Key"}})

    p_auth = GroqProvider(
        api_key="test-key",
        model_name="llama-3.1-8b-instant",
        http_client=httpx.Client(transport=httpx.MockTransport(auth_handler)),
    )
    from app.lead_classifier import classify_lead

    with pytest.raises(LLMConfigurationError):
        classify_lead("Hello", p_auth)

    def rate_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "Rate limit exceeded"}})

    p_rate = GroqProvider(
        api_key="test-key",
        model_name="llama-3.1-8b-instant",
        http_client=httpx.Client(transport=httpx.MockTransport(rate_handler)),
    )
    with pytest.raises(LLMRateLimitError):
        classify_lead("Hello", p_rate)

    def timeout_handler(_req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out")

    p_timeout = GroqProvider(
        api_key="test-key",
        model_name="llama-3.1-8b-instant",
        http_client=httpx.Client(transport=httpx.MockTransport(timeout_handler)),
    )
    with pytest.raises(LLMTimeoutError):
        classify_lead("Hello", p_timeout)


def test_ollama_unavailable_model_and_connection_error():
    def missing_model_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'missing' not found"})

    p_missing = OllamaProvider(
        base_url="http://localhost:11434",
        model_name="missing",
        http_client=httpx.Client(transport=httpx.MockTransport(missing_model_handler)),
    )
    from app.lead_classifier import classify_lead

    with pytest.raises(LLMConnectionError):
        classify_lead("Hello", p_missing)

    def conn_error_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=req)

    p_conn = OllamaProvider(
        base_url="http://localhost:11434",
        model_name="qwen2.5:3b",
        http_client=httpx.Client(transport=httpx.MockTransport(conn_error_handler)),
    )
    with pytest.raises(LLMConnectionError):
        classify_lead("Hello", p_conn)
