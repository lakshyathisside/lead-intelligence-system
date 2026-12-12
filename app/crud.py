"""Database CRUD operations and analytics queries for leads."""

from __future__ import annotations

from sqlalchemy import asc, desc, func, or_
from sqlalchemy.orm import Session

from app.lead_scoring import (
    calculate_lead_score,
    resolve_budget_precision,
    resolve_requirement_clarity,
)
from app.models import Lead
from app.schemas import AnalyticsResponse, LeadCreateRequest, LeadUpdateRequest


def _compute_scoring_fields(
    *,
    inquiry_intent: str,
    purchase_timeline: str,
    budget_amount: float | None,
    budget_precision: str | None,
    email: str | None,
    phone_number: str | None,
    product_or_service: str | None,
    requirement_clarity: str | None,
) -> tuple[int, str, dict, str, str]:
    resolved_budget = resolve_budget_precision(budget_amount, budget_precision)
    resolved_clarity = resolve_requirement_clarity(
        product_or_service, requirement_clarity
    )
    breakdown = calculate_lead_score(
        inquiry_intent=inquiry_intent,
        purchase_timeline=purchase_timeline,
        budget_amount=budget_amount,
        budget_precision=resolved_budget,
        email=email,
        phone_number=phone_number,
        product_or_service=product_or_service,
        requirement_clarity=resolved_clarity,
    )
    return (
        breakdown.total_score,
        breakdown.priority,
        breakdown.model_dump(),
        resolved_budget,
        resolved_clarity,
    )


def create_lead(db: Session, payload: LeadCreateRequest) -> Lead:
    """Create and persist a new lead with deterministic score calculation."""
    score, priority, breakdown_dict, budget_prec, req_clarity = (
        _compute_scoring_fields(
            inquiry_intent=payload.inquiry_intent,
            purchase_timeline=payload.purchase_timeline,
            budget_amount=payload.budget_amount,
            budget_precision=payload.budget_precision,
            email=payload.email,
            phone_number=payload.phone_number,
            product_or_service=payload.product_or_service,
            requirement_clarity=payload.requirement_clarity,
        )
    )

    lead = Lead(
        customer_name=payload.customer_name,
        email=payload.email,
        phone_number=payload.phone_number,
        location=payload.location,
        product_or_service=payload.product_or_service,
        budget_amount=payload.budget_amount,
        budget_currency=payload.budget_currency,
        budget_precision=budget_prec,
        purchase_timeline=payload.purchase_timeline,
        inquiry_intent=payload.inquiry_intent,
        additional_requirements=payload.additional_requirements,
        requirement_clarity=req_clarity,
        lead_score=score,
        lead_priority=priority,
        lead_status=payload.lead_status,
        original_inquiry=payload.original_inquiry,
        classification_explanation=payload.classification_explanation,
        scoring_breakdown=breakdown_dict,
        generated_email_subject=payload.generated_email_subject,
        generated_email_body=payload.generated_email_body,
        recommended_next_action=payload.recommended_next_action,
    )
    db.add(lead)
    db.commit()
    db.refresh(lead)
    return lead


def get_lead(db: Session, lead_id: int) -> Lead | None:
    """Fetch a single lead by ID."""
    return db.query(Lead).filter(Lead.id == lead_id).first()


def list_leads(
    db: Session,
    *,
    search: str | None = None,
    priority: str | None = None,
    status: str | None = None,
    intent: str | None = None,
    sort_by: str = "created_at",
    sort_order: str = "desc",
) -> list[Lead]:
    """Retrieve leads with optional search, filtering, and sorting."""
    query = db.query(Lead)

    if search and search.strip():
        pattern = f"%{search.strip()}%"
        query = query.filter(
            or_(
                Lead.customer_name.ilike(pattern),
                Lead.email.ilike(pattern),
                Lead.phone_number.ilike(pattern),
                Lead.location.ilike(pattern),
                Lead.product_or_service.ilike(pattern),
                Lead.original_inquiry.ilike(pattern),
            )
        )

    if priority and priority.strip():
        query = query.filter(Lead.lead_priority == priority.strip())
    if status and status.strip():
        query = query.filter(Lead.lead_status == status.strip())
    if intent and intent.strip():
        query = query.filter(Lead.inquiry_intent == intent.strip())

    sort_columns = {
        "lead_score": Lead.lead_score,
        "created_at": Lead.created_at,
        "updated_at": Lead.updated_at,
    }
    column = sort_columns.get(sort_by, Lead.created_at)
    order_fn = asc if sort_order.lower() == "asc" else desc
    return query.order_by(order_fn(column), desc(Lead.id)).all()


def update_lead(
    db: Session, lead_id: int, payload: LeadUpdateRequest
) -> Lead | None:
    """Update an existing lead and recalculate score when relevant fields change."""
    lead = get_lead(db, lead_id)
    if lead is None:
        return None

    updates = payload.model_dump(exclude_unset=True)
    for field, value in updates.items():
        if isinstance(value, str):
            cleaned = value.strip()
            value = cleaned if cleaned else None
        setattr(lead, field, value)

    # Always derive requirement_clarity cleanly if product_or_service changed without explicit clarity
    if "product_or_service" in updates and "requirement_clarity" not in updates:
        lead.requirement_clarity = resolve_requirement_clarity(
            lead.product_or_service, None
        )
    if "budget_amount" in updates and "budget_precision" not in updates:
        lead.budget_precision = resolve_budget_precision(
            lead.budget_amount,
            "approximate" if lead.budget_precision == "approximate" else None,
        )

    score, priority, breakdown_dict, budget_prec, req_clarity = (
        _compute_scoring_fields(
            inquiry_intent=lead.inquiry_intent,
            purchase_timeline=lead.purchase_timeline,
            budget_amount=lead.budget_amount,
            budget_precision=lead.budget_precision,
            email=lead.email,
            phone_number=lead.phone_number,
            product_or_service=lead.product_or_service,
            requirement_clarity=lead.requirement_clarity,
        )
    )
    lead.lead_score = score
    lead.lead_priority = priority
    lead.scoring_breakdown = breakdown_dict
    lead.budget_precision = budget_prec
    lead.requirement_clarity = req_clarity

    db.commit()
    db.refresh(lead)
    return lead


def delete_lead(db: Session, lead_id: int) -> bool:
    """Delete a lead by ID. Returns True if deleted, False if not found."""
    lead = get_lead(db, lead_id)
    if lead is None:
        return False
    db.delete(lead)
    db.commit()
    return True


def save_follow_up_draft(
    db: Session,
    lead_id: int,
    *,
    subject: str,
    body: str,
    next_action: str,
) -> Lead | None:
    """Persist generated follow-up email fields onto an existing lead."""
    lead = get_lead(db, lead_id)
    if lead is None:
        return None
    lead.generated_email_subject = subject
    lead.generated_email_body = body
    lead.recommended_next_action = next_action
    db.commit()
    db.refresh(lead)
    return lead


def get_analytics(db: Session) -> AnalyticsResponse:
    """Compute lead statistics directly from stored database records."""
    total = db.query(func.count(Lead.id)).scalar() or 0
    avg_score_raw = db.query(func.avg(Lead.lead_score)).scalar()
    avg_score = round(float(avg_score_raw), 2) if avg_score_raw is not None else 0.0

    priority_rows = (
        db.query(Lead.lead_priority, func.count(Lead.id))
        .group_by(Lead.lead_priority)
        .all()
    )
    priority_dist: dict[str, int] = {
        "Hot Lead": 0,
        "Warm Lead": 0,
        "Cold Lead": 0,
    }
    for key, count in priority_rows:
        if key:
            priority_dist[key] = int(count)

    status_rows = (
        db.query(Lead.lead_status, func.count(Lead.id))
        .group_by(Lead.lead_status)
        .all()
    )
    status_dist: dict[str, int] = {
        "New": 0,
        "Contacted": 0,
        "Qualified": 0,
        "Converted": 0,
        "Closed": 0,
    }
    for key, count in status_rows:
        if key:
            status_dist[key] = int(count)

    intent_rows = (
        db.query(Lead.inquiry_intent, func.count(Lead.id))
        .group_by(Lead.inquiry_intent)
        .all()
    )
    intent_dist: dict[str, int] = {}
    for key, count in intent_rows:
        if key:
            intent_dist[key] = int(count)

    return AnalyticsResponse(
        total_leads=int(total),
        hot_leads=priority_dist.get("Hot Lead", 0),
        warm_leads=priority_dist.get("Warm Lead", 0),
        cold_leads=priority_dist.get("Cold Lead", 0),
        average_lead_score=avg_score,
        status_distribution=status_dist,
        priority_distribution=priority_dist,
        intent_distribution=intent_dist,
    )
