"""Optional live integration tests against local Ollama and Groq API when available."""

from __future__ import annotations

import httpx
import pytest

from app.config import get_settings
from app.email_generator import generate_follow_up_email
from app.lead_classifier import classify_lead
from app.lead_extractor import extract_lead_info
from app.lead_scoring import calculate_lead_score
from app.llm_provider import get_llm_provider


def _is_ollama_ready() -> bool:
    cfg = get_settings()
    try:
        resp = httpx.get(f"{cfg.ollama_base_url}/api/tags", timeout=2.0)
        if resp.status_code != 200:
            return False
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        return any(cfg.ollama_model in name for name in models)
    except httpx.HTTPError:
        return False


def _is_groq_ready() -> bool:
    cfg = get_settings()
    return bool(
        cfg.groq_api_key and cfg.groq_api_key != "your_groq_api_key_here"
    )


SAMPLE_INQUIRY = (
    "Hi, I'm Rahul from Mumbai. I'm looking for a solar installation for my "
    "commercial building. My budget is around ₹8 lakh, and I want to complete "
    "the installation within the next month. Please send me a quotation."
)


@pytest.mark.skipif(
    not _is_ollama_ready(),
    reason="Local Ollama service or qwen2.5:3b model is not currently reachable.",
)
def test_live_ollama_full_pipeline():
    provider = get_llm_provider("ollama")
    extracted = extract_lead_info(SAMPLE_INQUIRY, provider)
    classification = classify_lead(SAMPLE_INQUIRY, provider)
    scoring = calculate_lead_score(
        inquiry_intent=classification.inquiry_intent,
        purchase_timeline=classification.purchase_timeline,
        budget_amount=extracted.budget_amount,
        budget_precision=extracted.budget_precision,
        email=extracted.email,
        phone_number=extracted.phone_number,
        product_or_service=extracted.product_or_service,
        requirement_clarity=extracted.requirement_clarity,
    )
    draft = generate_follow_up_email(
        customer_name=extracted.customer_name,
        product_or_service=extracted.product_or_service,
        budget_amount=extracted.budget_amount,
        budget_currency=extracted.budget_currency,
        location=extracted.location,
        purchase_timeline=classification.purchase_timeline,
        inquiry_intent=classification.inquiry_intent,
        lead_priority=scoring.priority,
        original_inquiry=SAMPLE_INQUIRY,
        tone="Professional",
        provider=provider,
    )

    assert extracted.original_inquiry == SAMPLE_INQUIRY
    assert extracted.customer_name is not None
    assert 0 <= scoring.total_score <= 100
    assert draft.email_subject
    assert draft.email_body


@pytest.mark.skipif(
    not _is_groq_ready(),
    reason="GROQ_API_KEY is not configured in environment or .env.",
)
def test_live_groq_full_pipeline():
    provider = get_llm_provider("groq")
    extracted = extract_lead_info(SAMPLE_INQUIRY, provider)
    classification = classify_lead(SAMPLE_INQUIRY, provider)
    scoring = calculate_lead_score(
        inquiry_intent=classification.inquiry_intent,
        purchase_timeline=classification.purchase_timeline,
        budget_amount=extracted.budget_amount,
        budget_precision=extracted.budget_precision,
        email=extracted.email,
        phone_number=extracted.phone_number,
        product_or_service=extracted.product_or_service,
        requirement_clarity=extracted.requirement_clarity,
    )
    assert extracted.original_inquiry == SAMPLE_INQUIRY
    assert 0 <= scoring.total_score <= 100
