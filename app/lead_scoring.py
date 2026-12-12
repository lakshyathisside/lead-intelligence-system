"""Deterministic rule-based lead scoring engine (0-100 scale).

These rules are illustrative business criteria and not a trained machine learning
model or a statistically validated conversion probability.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.schemas import (
    BudgetPrecisionType,
    LeadPriorityType,
    RequirementClarityType,
    ScoringBreakdown,
    ScoringCriterion,
)


@dataclass(frozen=True)
class ScoringRules:
    """Configurable point tables and priority thresholds."""

    intent_points: dict[str, int]
    intent_max: int
    timeline_points: dict[str, int]
    timeline_max: int
    budget_points: dict[str, int]
    budget_max: int
    contact_both_points: int
    contact_one_points: int
    contact_none_points: int
    contact_max: int
    clarity_points: dict[str, int]
    clarity_max: int
    hot_threshold: int
    warm_threshold: int


DEFAULT_SCORING_RULES = ScoringRules(
    intent_points={
        "Purchase inquiry": 30,
        "Quotation request": 25,
        "Product information": 15,
        "General inquiry": 5,
        "Support request": 0,
        "Other": 0,
    },
    intent_max=30,
    timeline_points={
        "Immediate": 25,
        "Within one month": 20,
        "Within three months": 10,
        "Long-term": 5,
        "Unknown": 0,
    },
    timeline_max=25,
    budget_points={
        "specific": 20,
        "approximate": 15,
        "mentioned_unspecified": 5,
        "none": 0,
    },
    budget_max=20,
    contact_both_points=15,
    contact_one_points=10,
    contact_none_points=0,
    contact_max=15,
    clarity_points={
        "clear": 10,
        "partial": 5,
        "unclear": 0,
    },
    clarity_max=10,
    hot_threshold=75,
    warm_threshold=40,
)


def resolve_budget_precision(
    budget_amount: float | None,
    budget_precision: BudgetPrecisionType | str | None,
) -> BudgetPrecisionType:
    """Normalize budget precision when budget_amount is edited or missing."""
    if budget_amount is not None:
        if budget_precision == "approximate":
            return "approximate"
        return "specific"
    if budget_precision == "mentioned_unspecified":
        return "mentioned_unspecified"
    return "none"


def resolve_requirement_clarity(
    product_or_service: str | None,
    requirement_clarity: RequirementClarityType | str | None,
) -> RequirementClarityType:
    """Resolve requirement clarity consistently with product_or_service text."""
    text = (product_or_service or "").strip()
    if not text:
        return "unclear"
    if requirement_clarity in ("clear", "partial", "unclear"):
        return requirement_clarity  # type: ignore[return-value]
    return "clear" if len(text) >= 15 else "partial"


def determine_priority(
    score: int, rules: ScoringRules = DEFAULT_SCORING_RULES
) -> LeadPriorityType:
    """Map a 0-100 numerical score to Hot, Warm, or Cold Lead."""
    if score >= rules.hot_threshold:
        return "Hot Lead"
    if score >= rules.warm_threshold:
        return "Warm Lead"
    return "Cold Lead"


def calculate_lead_score(
    *,
    inquiry_intent: str,
    purchase_timeline: str,
    budget_amount: float | None = None,
    budget_precision: str | None = None,
    email: str | None = None,
    phone_number: str | None = None,
    product_or_service: str | None = None,
    requirement_clarity: str | None = None,
    rules: ScoringRules = DEFAULT_SCORING_RULES,
) -> ScoringBreakdown:
    """Deterministically score a lead on a 0-100 scale using configured business rules."""
    # 1. Purchase intent (max 30)
    intent_pts = rules.intent_points.get(inquiry_intent, 0)
    intent_criterion = ScoringCriterion(
        points=intent_pts,
        max_points=rules.intent_max,
        reason=f"Intent classified as '{inquiry_intent}'.",
    )

    # 2. Purchase timeline (max 25)
    timeline_pts = rules.timeline_points.get(purchase_timeline, 0)
    timeline_criterion = ScoringCriterion(
        points=timeline_pts,
        max_points=rules.timeline_max,
        reason=f"Purchase timeline assessed as '{purchase_timeline}'.",
    )

    # 3. Budget information (max 20)
    resolved_budget = resolve_budget_precision(budget_amount, budget_precision)
    budget_pts = rules.budget_points.get(resolved_budget, 0)
    budget_reasons = {
        "specific": "Specific budget amount provided.",
        "approximate": "Approximate budget range or estimate provided.",
        "mentioned_unspecified": "Budget mentioned without a specific amount.",
        "none": "No budget information provided.",
    }
    budget_criterion = ScoringCriterion(
        points=budget_pts,
        max_points=rules.budget_max,
        reason=budget_reasons[resolved_budget],
    )

    # 4. Contact information (max 15)
    has_email = bool(email and email.strip())
    has_phone = bool(phone_number and phone_number.strip())
    if has_email and has_phone:
        contact_pts = rules.contact_both_points
        contact_reason = "Both email and phone number available."
    elif has_email or has_phone:
        contact_pts = rules.contact_one_points
        contact_reason = "One contact channel available (email or phone)."
    else:
        contact_pts = rules.contact_none_points
        contact_reason = "Neither email nor phone number provided."
    contact_criterion = ScoringCriterion(
        points=contact_pts,
        max_points=rules.contact_max,
        reason=contact_reason,
    )

    # 5. Requirement clarity (max 10)
    resolved_clarity = resolve_requirement_clarity(
        product_or_service, requirement_clarity
    )
    clarity_pts = rules.clarity_points.get(resolved_clarity, 0)
    clarity_reasons = {
        "clear": "Clear product or service requirement specified.",
        "partial": "Partially specified product or service requirement.",
        "unclear": "Product or service requirement is unclear or missing.",
    }
    clarity_criterion = ScoringCriterion(
        points=clarity_pts,
        max_points=rules.clarity_max,
        reason=clarity_reasons[resolved_clarity],
    )

    raw_total = (
        intent_pts + timeline_pts + budget_pts + contact_pts + clarity_pts
    )
    total_score = max(0, min(100, raw_total))
    priority = determine_priority(total_score, rules)

    return ScoringBreakdown(
        purchase_intent=intent_criterion,
        purchase_timeline=timeline_criterion,
        budget_information=budget_criterion,
        contact_information=contact_criterion,
        requirement_clarity=clarity_criterion,
        total_score=total_score,
        max_score=100,
        priority=priority,
    )
