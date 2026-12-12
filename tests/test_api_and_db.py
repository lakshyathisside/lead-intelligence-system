"""Integration tests for FastAPI endpoints, SQLite persistence, and end-to-end flow."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy.orm import sessionmaker

from app import crud
from app.database import create_db_engine, init_db
from app.llm_provider import LLMConnectionError
from app.schemas import LeadCreateRequest
from tests.conftest import FakeLLMProvider


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["database"] == "ok"


def test_end_to_end_workflow_and_crud_recalculation(client, monkeypatch):
    fake_provider = FakeLLMProvider(
        [
            # 1. Extraction response
            {
                "customer_name": "Rahul",
                "email": None,
                "phone_number": None,
                "location": "Mumbai",
                "product_or_service": "Solar installation for commercial building",
                "budget_amount": 800000,
                "budget_currency": "INR",
                "budget_precision": "approximate",
                "purchase_timeline": "Within one month",
                "inquiry_intent": "Quotation request",
                "additional_requirements": None,
                "requirement_clarity": "clear",
            },
            # 2. Classification response
            {
                "inquiry_intent": "Quotation request",
                "purchase_timeline": "Within one month",
                "classification_explanation": "Rahul explicitly requested a quotation within one month.",
            },
            # 3. Follow-up email response
            {
                "email_subject": "Solar Installation Quotation Follow-Up — Mumbai",
                "email_body": "Hi Rahul,\n\nThanks for contacting us about commercial solar in Mumbai...",
                "recommended_next_action": "Collect email/phone and schedule site assessment.",
            },
        ],
        provider_name="groq",
        model_name="llama-3.1-8b-instant",
    )
    monkeypatch.setattr("app.main.get_llm_provider", lambda _p=None: fake_provider)

    inquiry_text = (
        "Hi, I'm Rahul from Mumbai. I'm looking for a solar installation for my "
        "commercial building. My budget is around ₹8 lakh, and I want to complete "
        "the installation within the next month. Please send me a quotation."
    )

    # Step 1: Analyze
    analyze_resp = client.post(
        "/leads/analyze", json={"inquiry": inquiry_text, "provider": "groq"}
    )
    assert analyze_resp.status_code == 200
    analyzed = analyze_resp.json()
    assert analyzed["scoring"]["total_score"] == 70
    assert analyzed["scoring"]["priority"] == "Warm Lead"
    assert analyzed["extracted"]["original_inquiry"] == inquiry_text

    # Step 2: Review & Save (user adds Rahul's email and phone during review -> score becomes 85 Hot Lead)
    create_payload = {
        **analyzed["extracted"],
        "email": "rahul@example.com",
        "phone_number": "+91-9876543210",
        "classification_explanation": analyzed["classification"]["classification_explanation"],
        "lead_status": "New",
    }
    create_resp = client.post("/leads", json=create_payload)
    assert create_resp.status_code == 201
    created = create_resp.json()
    lead_id = created["id"]
    assert created["lead_score"] == 85
    assert created["lead_priority"] == "Hot Lead"

    # Step 3: Retrieve & Filter
    list_resp = client.get("/leads", params={"priority": "Hot Lead", "search": "Mumbai"})
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 1

    get_resp = client.get(f"/leads/{lead_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["customer_name"] == "Rahul"

    # Step 4: Follow-up email generation & persistence
    followup_resp = client.post(
        f"/leads/{lead_id}/follow-up", json={"tone": "Professional", "provider": "groq"}
    )
    assert followup_resp.status_code == 200
    followup_data = followup_resp.json()
    assert "Mumbai" in followup_data["draft"]["email_subject"]
    assert followup_data["lead"]["generated_email_body"] is not None

    # Step 5: Update lead -> remove contact info and change status -> score recalculates
    patch_resp = client.patch(
        f"/leads/{lead_id}",
        json={"email": None, "phone_number": None, "lead_status": "Contacted"},
    )
    assert patch_resp.status_code == 200
    patched = patch_resp.json()
    assert patched["lead_score"] == 70
    assert patched["lead_priority"] == "Warm Lead"
    assert patched["lead_status"] == "Contacted"

    # Step 6: Analytics reflects actual stored record
    analytics_resp = client.get("/analytics")
    assert analytics_resp.status_code == 200
    stats = analytics_resp.json()
    assert stats["total_leads"] == 1
    assert stats["warm_leads"] == 1
    assert stats["average_lead_score"] == 70.0
    assert stats["status_distribution"]["Contacted"] == 1

    # Step 7: Delete lead & confirm 404 afterward
    del_resp = client.delete(f"/leads/{lead_id}")
    assert del_resp.status_code == 200
    assert client.get(f"/leads/{lead_id}").status_code == 404


def test_invalid_inputs_and_missing_records(client):
    assert client.post("/leads/analyze", json={"inquiry": "hi"}).status_code == 422
    assert (
        client.post("/leads/analyze", json={"inquiry": "Valid text", "provider": "bad"}).status_code
        == 422
    )
    assert client.get("/leads/9999").status_code == 404
    assert client.patch("/leads/9999", json={"lead_status": "Qualified"}).status_code == 404
    assert client.delete("/leads/9999").status_code == 404


def test_api_failure_returns_clean_http_status(client, monkeypatch):
    def _fail(_provider=None):
        raise LLMConnectionError("Local Ollama server unreachable.")

    monkeypatch.setattr("app.main.get_llm_provider", _fail)
    resp = client.post(
        "/leads/analyze", json={"inquiry": "Need 10 laptops urgently", "provider": "ollama"}
    )
    assert resp.status_code == 503
    assert "unreachable" in resp.json()["detail"].lower()


def test_sqlite_persistence_across_engine_restarts(tmp_path: Path):
    db_file = tmp_path / "persisted.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    # Session 1: initialize and insert lead
    engine_one = create_db_engine(db_url)
    init_db(engine_one)
    SessionOne = sessionmaker(bind=engine_one, future=True)
    with SessionOne() as db1:
        created = crud.create_lead(
            db1,
            LeadCreateRequest(
                customer_name="Persisted User",
                email="persist@example.com",
                product_or_service="Warehouse pallet racking",
                inquiry_intent="Purchase inquiry",
                purchase_timeline="Immediate",
                original_inquiry="Need warehouse pallet racking immediately.",
            ),
        )
        saved_id = created.id
    engine_one.dispose()

    # Session 2: fresh engine & session simulate app restart
    engine_two = create_db_engine(db_url)
    init_db(engine_two)
    SessionTwo = sessionmaker(bind=engine_two, future=True)
    with SessionTwo() as db2:
        fetched = crud.get_lead(db2, saved_id)
        assert fetched is not None
        assert fetched.customer_name == "Persisted User"
        assert fetched.lead_score > 0
    engine_two.dispose()
