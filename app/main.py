"""FastAPI REST API for the AI-Powered Lead Intelligence & Follow-up System."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app import crud
from app.config import get_settings
from app.database import get_db, init_db
from app.email_generator import generate_follow_up_email
from app.lead_classifier import classify_lead
from app.lead_extractor import extract_lead_info
from app.lead_scoring import calculate_lead_score
from app.llm_provider import (
    LLMConfigurationError,
    LLMConnectionError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
    get_llm_provider,
)
from app.schemas import (
    AnalyticsResponse,
    AnalyzeLeadRequest,
    AnalyzeLeadResponse,
    FollowUpRequest,
    FollowUpResponse,
    HealthResponse,
    LeadCreateRequest,
    LeadPriorityType,
    LeadResponse,
    LeadStatusType,
    LeadUpdateRequest,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite tables automatically at application startup."""
    init_db()
    yield


app = FastAPI(
    title="AI-Powered Lead Intelligence & Follow-up System",
    description=(
        "Domain-independent lead extraction, classification, deterministic scoring, "
        "persistent storage, and follow-up email drafting API."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _map_llm_error(exc: LLMProviderError) -> HTTPException:
    if isinstance(exc, LLMConfigurationError):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    if isinstance(exc, LLMRateLimitError):
        return HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)
        )
    if isinstance(exc, LLMTimeoutError):
        return HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc)
        )
    if isinstance(exc, LLMConnectionError):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        )
    if isinstance(exc, LLMResponseError):
        return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))
    return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    """Verify backend availability and database connectivity."""
    settings = get_settings()
    db_status = "ok"
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError:
        logger.exception("Database health check failed")
        db_status = "unavailable"

    groq_configured = bool(
        settings.groq_api_key
        and settings.groq_api_key != "your_groq_api_key_here"
    )
    return HealthResponse(
        status="ok" if db_status == "ok" else "degraded",
        database=db_status,
        default_provider=settings.llm_provider,
        groq_configured=groq_configured,
        ollama_model=settings.ollama_model,
    )


@app.post("/leads/analyze", response_model=AnalyzeLeadResponse, tags=["Analysis"])
def analyze_lead(payload: AnalyzeLeadRequest) -> AnalyzeLeadResponse:
    """Extract structured info, classify intent/urgency, and score a raw inquiry."""
    try:
        provider = get_llm_provider(payload.provider)
        extracted = extract_lead_info(payload.inquiry, provider)
        classification = classify_lead(payload.inquiry, provider)
    except LLMProviderError as exc:
        raise _map_llm_error(exc) from exc

    # Align extracted intent/timeline with dedicated classification output
    merged_extracted = extracted.model_copy(
        update={
            "inquiry_intent": classification.inquiry_intent,
            "purchase_timeline": classification.purchase_timeline,
        }
    )

    scoring = calculate_lead_score(
        inquiry_intent=merged_extracted.inquiry_intent,
        purchase_timeline=merged_extracted.purchase_timeline,
        budget_amount=merged_extracted.budget_amount,
        budget_precision=merged_extracted.budget_precision,
        email=merged_extracted.email,
        phone_number=merged_extracted.phone_number,
        product_or_service=merged_extracted.product_or_service,
        requirement_clarity=merged_extracted.requirement_clarity,
    )

    return AnalyzeLeadResponse(
        extracted=merged_extracted,
        classification=classification,
        scoring=scoring,
        provider_used=provider.provider_name,
        model_used=provider.model_name,
    )


@app.post(
    "/leads",
    response_model=LeadResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Leads"],
)
def create_lead_endpoint(
    payload: LeadCreateRequest, db: Session = Depends(get_db)
) -> LeadResponse:
    """Validate and store a reviewed lead in SQLite."""
    try:
        lead = crud.create_lead(db, payload)
        return LeadResponse.model_validate(lead)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Failed to create lead")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save lead due to a database error.",
        ) from exc


@app.get("/leads", response_model=list[LeadResponse], tags=["Leads"])
def list_leads_endpoint(
    search: str | None = Query(default=None, max_length=200),
    priority: LeadPriorityType | None = Query(default=None),
    lead_status: LeadStatusType | None = Query(default=None, alias="status"),
    intent: str | None = Query(default=None, max_length=64),
    sort_by: str = Query(
        default="created_at", pattern="^(lead_score|created_at|updated_at)$"
    ),
    sort_order: str = Query(default="desc", pattern="^(asc|desc)$"),
    db: Session = Depends(get_db),
) -> list[LeadResponse]:
    """List saved leads with optional search, filtering, and sorting."""
    try:
        leads = crud.list_leads(
            db,
            search=search,
            priority=priority,
            status=lead_status,
            intent=intent,
            sort_by=sort_by,
            sort_order=sort_order,
        )
        return [LeadResponse.model_validate(item) for item in leads]
    except SQLAlchemyError as exc:
        logger.exception("Failed to list leads")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve leads due to a database error.",
        ) from exc


@app.get("/leads/{lead_id}", response_model=LeadResponse, tags=["Leads"])
def get_lead_endpoint(
    lead_id: int, db: Session = Depends(get_db)
) -> LeadResponse:
    """Retrieve a single lead by ID."""
    try:
        lead = crud.get_lead(db, lead_id)
    except SQLAlchemyError as exc:
        logger.exception("Failed to fetch lead %s", lead_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve lead due to a database error.",
        ) from exc

    if lead is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Lead {lead_id} not found.",
        )
    return LeadResponse.model_validate(lead)


@app.patch("/leads/{lead_id}", response_model=LeadResponse, tags=["Leads"])
def update_lead_endpoint(
    lead_id: int, payload: LeadUpdateRequest, db: Session = Depends(get_db)
) -> LeadResponse:
    """Update a lead and recalculate its deterministic score and priority."""
    try:
        lead = crud.update_lead(db, lead_id, payload)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Failed to update lead %s", lead_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update lead due to a database error.",
        ) from exc

    if lead is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Lead {lead_id} not found.",
        )
    return LeadResponse.model_validate(lead)


@app.delete("/leads/{lead_id}", tags=["Leads"])
def delete_lead_endpoint(lead_id: int, db: Session = Depends(get_db)) -> dict:
    """Delete a lead permanently from the database."""
    try:
        deleted = crud.delete_lead(db, lead_id)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Failed to delete lead %s", lead_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete lead due to a database error.",
        ) from exc

    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Lead {lead_id} not found.",
        )
    return {"deleted": True, "lead_id": lead_id}


@app.post(
    "/leads/{lead_id}/follow-up",
    response_model=FollowUpResponse,
    tags=["Follow-up"],
)
def generate_follow_up_endpoint(
    lead_id: int, payload: FollowUpRequest, db: Session = Depends(get_db)
) -> FollowUpResponse:
    """Generate and persist a personalized follow-up email draft for a lead."""
    try:
        lead = crud.get_lead(db, lead_id)
    except SQLAlchemyError as exc:
        logger.exception("Failed to load lead %s for follow-up", lead_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load lead due to a database error.",
        ) from exc

    if lead is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Lead {lead_id} not found.",
        )

    try:
        provider = get_llm_provider(payload.provider)
        draft = generate_follow_up_email(
            customer_name=lead.customer_name,
            product_or_service=lead.product_or_service,
            budget_amount=lead.budget_amount,
            budget_currency=lead.budget_currency,
            location=lead.location,
            purchase_timeline=lead.purchase_timeline,
            inquiry_intent=lead.inquiry_intent,
            lead_priority=lead.lead_priority,
            original_inquiry=lead.original_inquiry,
            tone=payload.tone,
            provider=provider,
        )
    except LLMProviderError as exc:
        raise _map_llm_error(exc) from exc

    try:
        updated = crud.save_follow_up_draft(
            db,
            lead_id,
            subject=draft.email_subject,
            body=draft.email_body,
            next_action=draft.recommended_next_action,
        )
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Failed to save follow-up draft for lead %s", lead_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save follow-up draft due to a database error.",
        ) from exc

    return FollowUpResponse(
        lead=LeadResponse.model_validate(updated),
        draft=draft,
        provider_used=provider.provider_name,
        model_used=provider.model_name,
    )


@app.get("/analytics", response_model=AnalyticsResponse, tags=["Analytics"])
def analytics_endpoint(db: Session = Depends(get_db)) -> AnalyticsResponse:
    """Return lead statistics calculated from stored database records."""
    try:
        return crud.get_analytics(db)
    except SQLAlchemyError as exc:
        logger.exception("Failed to compute analytics")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to compute analytics due to a database error.",
        ) from exc
