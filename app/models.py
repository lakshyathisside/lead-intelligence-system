"""SQLAlchemy ORM model for persistent lead storage."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Lead(Base):
    """Persistent customer lead record."""

    __tablename__ = "leads"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    customer_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    email: Mapped[str | None] = mapped_column(String(255), nullable=True)
    phone_number: Mapped[str | None] = mapped_column(String(64), nullable=True)
    location: Mapped[str | None] = mapped_column(String(255), nullable=True)
    product_or_service: Mapped[str | None] = mapped_column(Text, nullable=True)
    budget_amount: Mapped[float | None] = mapped_column(Float, nullable=True)
    budget_currency: Mapped[str | None] = mapped_column(String(16), nullable=True)
    budget_precision: Mapped[str | None] = mapped_column(String(32), nullable=True)
    purchase_timeline: Mapped[str] = mapped_column(
        String(64), nullable=False, default="Unknown"
    )
    inquiry_intent: Mapped[str] = mapped_column(
        String(64), nullable=False, default="Other"
    )
    additional_requirements: Mapped[str | None] = mapped_column(Text, nullable=True)
    requirement_clarity: Mapped[str] = mapped_column(
        String(32), nullable=False, default="unclear"
    )

    lead_score: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    lead_priority: Mapped[str] = mapped_column(
        String(32), nullable=False, default="Cold Lead"
    )
    lead_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="New"
    )

    original_inquiry: Mapped[str] = mapped_column(Text, nullable=False)
    classification_explanation: Mapped[str | None] = mapped_column(Text, nullable=True)
    scoring_breakdown: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)

    generated_email_subject: Mapped[str | None] = mapped_column(
        String(500), nullable=True
    )
    generated_email_body: Mapped[str | None] = mapped_column(Text, nullable=True)
    recommended_next_action: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )
