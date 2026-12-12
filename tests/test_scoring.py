"""Unit tests for deterministic rule-based lead scoring."""

from __future__ import annotations

import pytest

from app.lead_scoring import (
    DEFAULT_SCORING_RULES,
    ScoringRules,
    calculate_lead_score,
    determine_priority,
)


def test_maximum_score_hot_lead():
    breakdown = calculate_lead_score(
        inquiry_intent="Purchase inquiry",
        purchase_timeline="Immediate",
        budget_amount=1500000.0,
        budget_precision="specific",
        email="buyer@example.com",
        phone_number="+91-9876543210",
        product_or_service="25 enterprise laptops and docking stations",
        requirement_clarity="clear",
    )
    assert breakdown.purchase_intent.points == 30
    assert breakdown.purchase_timeline.points == 25
    assert breakdown.budget_information.points == 20
    assert breakdown.contact_information.points == 15
    assert breakdown.requirement_clarity.points == 10
    assert breakdown.total_score == 100
    assert breakdown.priority == "Hot Lead"


def test_rahul_mumbai_example_score():
    breakdown = calculate_lead_score(
        inquiry_intent="Quotation request",
        purchase_timeline="Within one month",
        budget_amount=800000.0,
        budget_precision="approximate",
        email=None,
        phone_number=None,
        product_or_service="Solar installation for commercial building",
        requirement_clarity="clear",
    )
    # 25 (quotation) + 20 (within 1 month) + 15 (approx budget) + 0 (no contact) + 10 (clear) = 70
    assert breakdown.total_score == 70
    assert breakdown.priority == "Warm Lead"


def test_minimum_score_cold_lead():
    breakdown = calculate_lead_score(
        inquiry_intent="Support request",
        purchase_timeline="Unknown",
        budget_amount=None,
        budget_precision="none",
        email=None,
        phone_number=None,
        product_or_service=None,
        requirement_clarity="unclear",
    )
    assert breakdown.total_score == 0
    assert breakdown.priority == "Cold Lead"


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0, "Cold Lead"),
        (39, "Cold Lead"),
        (40, "Warm Lead"),
        (74, "Warm Lead"),
        (75, "Hot Lead"),
        (100, "Hot Lead"),
    ],
)
def test_score_priority_boundaries(score: int, expected: str):
    assert determine_priority(score) == expected


def test_score_capped_at_100_even_with_custom_rules():
    inflated_rules = ScoringRules(
        intent_points={"Purchase inquiry": 60},
        intent_max=60,
        timeline_points={"Immediate": 60},
        timeline_max=60,
        budget_points={"specific": 30},
        budget_max=30,
        contact_both_points=20,
        contact_one_points=10,
        contact_none_points=0,
        contact_max=20,
        clarity_points={"clear": 20},
        clarity_max=20,
        hot_threshold=75,
        warm_threshold=40,
    )
    breakdown = calculate_lead_score(
        inquiry_intent="Purchase inquiry",
        purchase_timeline="Immediate",
        budget_amount=1000.0,
        budget_precision="specific",
        email="a@example.com",
        phone_number="1234567890",
        product_or_service="Commercial solar system",
        requirement_clarity="clear",
        rules=inflated_rules,
    )
    assert breakdown.total_score == 100
    assert breakdown.priority == "Hot Lead"


def test_single_contact_channel_and_partial_clarity():
    breakdown = calculate_lead_score(
        inquiry_intent="Product information",
        purchase_timeline="Within three months",
        budget_amount=None,
        budget_precision="mentioned_unspecified",
        email="info@example.com",
        phone_number=None,
        product_or_service="Printer",
        requirement_clarity="partial",
    )
    # 15 + 10 + 5 + 10 + 5 = 45
    assert breakdown.total_score == 45
    assert breakdown.priority == "Warm Lead"
    assert "illustrative" in breakdown.disclaimer.lower()
    assert DEFAULT_SCORING_RULES.hot_threshold == 75
