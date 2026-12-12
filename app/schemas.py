"""Pydantic schemas for request/response validation and LLM output parsing."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

InquiryIntentType = Literal[
    "Purchase inquiry",
    "Quotation request",
    "Product information",
    "General inquiry",
    "Support request",
    "Other",
]

PurchaseTimelineType = Literal[
    "Immediate",
    "Within one month",
    "Within three months",
    "Long-term",
    "Unknown",
]

LeadPriorityType = Literal["Hot Lead", "Warm Lead", "Cold Lead"]

LeadStatusType = Literal["New", "Contacted", "Qualified", "Converted", "Closed"]

EmailToneType = Literal["Professional", "Friendly", "Concise"]

ProviderType = Literal["groq", "ollama"]

BudgetPrecisionType = Literal["specific", "approximate", "mentioned_unspecified", "none"]

RequirementClarityType = Literal["clear", "partial", "unclear"]


def _clean_optional_str(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped or stripped.lower() in {"null", "none", "n/a", "unknown"}:
        return None
    return stripped


class LeadExtractionFields(BaseModel):
    """Structured lead fields returned by LLM extraction (normalized & validated)."""

    customer_name: str | None = None
    email: str | None = None
    phone_number: str | None = None
    location: str | None = None
    product_or_service: str | None = None
    budget_amount: float | None = Field(default=None, ge=0)
    budget_currency: str | None = None
    budget_precision: BudgetPrecisionType = "none"
    purchase_timeline: PurchaseTimelineType = "Unknown"
    inquiry_intent: InquiryIntentType = "Other"
    additional_requirements: str | None = None
    requirement_clarity: RequirementClarityType = "unclear"

    @field_validator(
        "customer_name",
        "email",
        "phone_number",
        "location",
        "product_or_service",
        "budget_currency",
        "additional_requirements",
        mode="before",
    )
    @classmethod
    def normalize_optional_strings(cls, v):
        if isinstance(v, str):
            return _clean_optional_str(v)
        return v

    @field_validator("budget_amount", mode="before")
    @classmethod
    def normalize_budget_amount(cls, v):
        if v is None or v == "":
            return None
        if isinstance(v, str):
            cleaned = v.replace(",", "").strip()
            if not cleaned or cleaned.lower() in {"null", "none", "unknown", "n/a"}:
                return None
            try:
                val = float(cleaned)
                return val if val >= 0 else None
            except ValueError:
                return None
        if isinstance(v, (int, float)):
            return float(v) if v >= 0 else None
        return None


class ExtractedLeadInfo(LeadExtractionFields):
    """Validated structured fields plus the preserved original customer inquiry."""

    original_inquiry: str


class LeadClassificationResult(BaseModel):
    """LLM classification output separated from deterministic scoring."""

    inquiry_intent: InquiryIntentType = "Other"
    purchase_timeline: PurchaseTimelineType = "Unknown"
    classification_explanation: str = Field(
        default="Insufficient information to classify specifically."
    )


class ScoringCriterion(BaseModel):
    """Single rule evaluation inside the deterministic lead score."""

    points: int = Field(ge=0)
    max_points: int = Field(gt=0)
    reason: str


class ScoringBreakdown(BaseModel):
    """Full transparent breakdown of a lead's 0-100 score."""

    purchase_intent: ScoringCriterion
    purchase_timeline: ScoringCriterion
    budget_information: ScoringCriterion
    contact_information: ScoringCriterion
    requirement_clarity: ScoringCriterion
    total_score: int = Field(ge=0, le=100)
    max_score: int = 100
    priority: LeadPriorityType
    disclaimer: str = (
        "Illustrative business rules (0-100 scale), not a trained prediction model "
        "or validated conversion probability."
    )


class AnalyzeLeadRequest(BaseModel):
    """Request payload for analyzing a raw customer inquiry."""

    inquiry: str = Field(min_length=5, max_length=5000)
    provider: ProviderType | None = None

    @field_validator("inquiry")
    @classmethod
    def inquiry_must_not_be_blank(cls, v: str) -> str:
        cleaned = v.strip()
        if len(cleaned) < 5:
            raise ValueError("Customer inquiry must contain at least 5 non-whitespace characters.")
        return cleaned


class AnalyzeLeadResponse(BaseModel):
    """Result returned by POST /leads/analyze before persistence."""

    extracted: ExtractedLeadInfo
    classification: LeadClassificationResult
    scoring: ScoringBreakdown
    provider_used: str
    model_used: str


class LeadCreateRequest(BaseModel):
    """Validated payload for creating and persisting a reviewed lead."""

    customer_name: str | None = None
    email: str | None = None
    phone_number: str | None = None
    location: str | None = None
    product_or_service: str | None = None
    budget_amount: float | None = Field(default=None, ge=0)
    budget_currency: str | None = None
    budget_precision: BudgetPrecisionType | None = None
    purchase_timeline: PurchaseTimelineType = "Unknown"
    inquiry_intent: InquiryIntentType = "Other"
    additional_requirements: str | None = None
    requirement_clarity: RequirementClarityType | None = None
    lead_status: LeadStatusType = "New"
    original_inquiry: str = Field(min_length=5, max_length=5000)
    classification_explanation: str | None = None
    generated_email_subject: str | None = None
    generated_email_body: str | None = None
    recommended_next_action: str | None = None

    @field_validator(
        "customer_name",
        "email",
        "phone_number",
        "location",
        "product_or_service",
        "budget_currency",
        "additional_requirements",
        "classification_explanation",
        "generated_email_subject",
        "generated_email_body",
        "recommended_next_action",
        mode="before",
    )
    @classmethod
    def clean_strings(cls, v):
        if isinstance(v, str):
            return _clean_optional_str(v)
        return v


class LeadUpdateRequest(BaseModel):
    """Partial update payload for PATCH /leads/{lead_id}."""

    customer_name: str | None = None
    email: str | None = None
    phone_number: str | None = None
    location: str | None = None
    product_or_service: str | None = None
    budget_amount: float | None = Field(default=None, ge=0)
    budget_currency: str | None = None
    budget_precision: BudgetPrecisionType | None = None
    purchase_timeline: PurchaseTimelineType | None = None
    inquiry_intent: InquiryIntentType | None = None
    additional_requirements: str | None = None
    requirement_clarity: RequirementClarityType | None = None
    lead_status: LeadStatusType | None = None
    classification_explanation: str | None = None
    generated_email_subject: str | None = None
    generated_email_body: str | None = None
    recommended_next_action: str | None = None


class LeadResponse(BaseModel):
    """Serialized lead record returned by API endpoints."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    customer_name: str | None
    email: str | None
    phone_number: str | None
    location: str | None
    product_or_service: str | None
    budget_amount: float | None
    budget_currency: str | None
    budget_precision: str | None
    purchase_timeline: str
    inquiry_intent: str
    additional_requirements: str | None
    requirement_clarity: str
    lead_score: int
    lead_priority: str
    lead_status: str
    original_inquiry: str
    classification_explanation: str | None
    scoring_breakdown: dict
    generated_email_subject: str | None
    generated_email_body: str | None
    recommended_next_action: str | None
    created_at: datetime
    updated_at: datetime


class FollowUpRequest(BaseModel):
    """Request payload for generating a follow-up email draft."""

    tone: EmailToneType = "Professional"
    provider: ProviderType | None = None


class FollowUpDraft(BaseModel):
    """LLM-generated personalized follow-up email draft."""

    email_subject: str = Field(min_length=1, max_length=500)
    email_body: str = Field(min_length=1)
    recommended_next_action: str = Field(min_length=1)


class FollowUpResponse(BaseModel):
    """API response after generating and saving a follow-up email draft."""

    lead: LeadResponse
    draft: FollowUpDraft
    provider_used: str
    model_used: str


class AnalyticsResponse(BaseModel):
    """Database-derived lead statistics."""

    total_leads: int
    hot_leads: int
    warm_leads: int
    cold_leads: int
    average_lead_score: float
    status_distribution: dict[str, int]
    priority_distribution: dict[str, int]
    intent_distribution: dict[str, int]


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    database: str
    default_provider: str
    groq_configured: bool
    ollama_model: str
