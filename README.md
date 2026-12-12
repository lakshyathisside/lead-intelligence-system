# AI-Powered Lead Intelligence & Follow-up System

## Project Overview

The **AI-Powered Lead Intelligence & Follow-up System** is a domain-independent lead qualification and follow-up drafting application built with Python, FastAPI, SQLAlchemy, SQLite, Streamlit, Groq, and optional local Ollama support. It converts unstructured customer inquiries (emails, contact-form submissions, chat messages) into validated structured records, classifies intent and urgency, computes a deterministic 0–100 lead score with an explicit rule breakdown, stores leads in SQLite, and generates editable personalized follow-up email drafts.

## Business Problem

Inbound customer inquiries arrive in free-form text across industries (hardware, industrial equipment, commercial installations, SaaS, services) with inconsistent details—missing budgets, missing contact info, varied timelines, and mixed intents (purchase, quotation, product info, support). Manual triage is slow, inconsistent, and error-prone, delaying responses to high-urgency prospects.

## Proposed Solution

Separate probabilistic AI tasks from deterministic business rules:
1. **LLM-based extraction & classification** converts unstructured text into schema-validated JSON (`Pydantic`), treating customer input strictly as untrusted data.
2. **Deterministic Python scoring** evaluates five transparent business criteria (`0–100` points) so priority rankings are reproducible, auditable, and configurable without ML training.
3. **Human-in-the-loop review** lets operators inspect and edit extracted fields before persistence and review/edit generated follow-up drafts prior to manual sending.

## Implemented Features

- **Structured Information Extraction**: Extracts customer name, email, phone, location, product/service requirement, normalized numeric budget & currency, budget precision, purchase timeline, inquiry intent, requirement clarity, and additional requirements while preserving the verbatim original inquiry.
- **Intent & Urgency Classification**: Assigns intent (`Purchase inquiry`, `Quotation request`, `Product information`, `General inquiry`, `Support request`, `Other`), purchase timeline (`Immediate`, `Within one month`, `Within three months`, `Long-term`, `Unknown`), and a grounded classification explanation.
- **Deterministic Rule-Based Scoring Engine**: Calculates a capped `0–100` score and classifies leads into `Hot Lead` (75–100), `Warm Lead` (40–74), or `Cold Lead` (0–39), returning a criterion-by-criterion breakdown.
- **Personalized Follow-up Email Drafting**: Generates email subject, body, and recommended next action in `Professional`, `Friendly`, or `Concise` tone for manual review, editing, copy, and `.txt` download (no automated sending).
- **Multi-LLM Provider Architecture**: Uses **Groq** (`openai/gpt-oss-20b`) as the default cloud provider and supports **Ollama** (`qwen2.5:3b`) as an optional local-only integration (no cloud fallback when Ollama is selected).
- **Human-in-the-Loop Review & SQLAlchemy Persistence**: Operators inspect and edit extracted lead fields before saving to SQLite via SQLAlchemy 2.x, with automatic table initialization at startup, full CRUD, search/filtering/sorting, and automatic score recalculation on updates.
- **Streamlit UI & Analytics Dashboard**: Four-section interface covering Lead Analysis, Lead Management, Follow-up Email Generator, and a real-time Analytics Dashboard computed strictly from stored SQLite records.

## Technology Stack

- **Language**: Python 3.13
- **Backend**: FastAPI, Uvicorn, Pydantic v2
- **Database**: SQLite, SQLAlchemy 2.x
- **Frontend**: Streamlit
- **LLM Integration**: `httpx` REST client for Groq API and local Ollama API
- **Configuration & Testing**: `python-dotenv`, `pytest`

## Architecture Diagram

```mermaid
flowchart LR
    U["User / Operator"] --> UI["Streamlit Frontend (frontend/ui.py)"]
    UI -->|HTTP JSON| API["FastAPI Backend (app/main.py)"]

    API --> EXT["Lead Extractor (app/lead_extractor.py)"]
    API --> CLS["Lead Classifier (app/lead_classifier.py)"]
    API --> SCR["Deterministic Scoring Engine (app/lead_scoring.py)"]
    API --> EML["Email Generator (app/email_generator.py)"]
    API --> CRUD["CRUD & Analytics (app/crud.py)"]

    EXT --> LLM["LLM Provider Interface (app/llm_provider.py)"]
    CLS --> LLM
    EML --> LLM

    LLM -->|Default Cloud| GROQ["Groq API"]
    LLM -->|Local-Only Option| OLLAMA["Local Ollama (qwen2.5:3b)"]

    CRUD --> DB[("SQLite Database (data/leads.db)")]
```

## Information Extraction Workflow

1. The inquiry string is wrapped in `<customer_inquiry>` delimiters after neutralizing closing tag sequences (`sanitize_untrusted_text`) to defend against prompt injection.
2. `app/lead_extractor.py` requests structured JSON from the selected provider (`GroqProvider` using `response_format: {"type": "json_object"}` or `OllamaProvider` using JSON schema `format`).
3. `parse_json_payload` strips optional markdown code fences, parses JSON, and validates fields via `LeadExtractionFields` (`app/schemas.py`), normalizing `"unknown"`/`"N/A"`/`"null"` strings to `None` and comma-formatted budget strings to `float`.
4. Python attaches the unmodified `original_inquiry` verbatim so the LLM cannot alter or truncate customer source text.
5. `app/lead_classifier.py` classifies `inquiry_intent`, `purchase_timeline`, and a grounded `classification_explanation` separately from scoring.
6. In the Streamlit **Lead Analysis** view, the user reviews and optionally corrects any extracted or classified field before clicking **Save Lead to Database**; `POST /leads` recalculates the deterministic score from the reviewed fields.

## Lead Scoring Methodology

Scoring is computed deterministically in `app/lead_scoring.py` using configurable `DEFAULT_SCORING_RULES`:

| Criterion | Rule Tiers | Max Points |
|---|---|---:|
| **Purchase Intent** | Purchase inquiry (30), Quotation request (25), Product information (15), General inquiry (5), Support request / Other (0) | 30 |
| **Purchase Timeline** | Immediate (25), Within one month (20), Within three months (10), Long-term (5), Unknown (0) | 25 |
| **Budget Information** | Specific budget (20), Approximate budget/range (15), Mentioned but unspecified (5), None (0) | 20 |
| **Contact Information** | Both email & phone (15), Email or phone (10), Neither (0) | 15 |
| **Requirement Clarity** | Clear requirement (10), Partially specified (5), Unclear (0) | 10 |
| **Total** | Capped at 100 (`Hot Lead`: 75–100, `Warm Lead`: 40–74, `Cold Lead`: 0–39) | **100** |

> **Note**: These point weights are illustrative business rules for operational triage—not a trained predictive model or validated conversion probability.

## Follow-up Email Generation Workflow

1. User selects a saved lead and tone (`Professional`, `Friendly`, or `Concise`) in Streamlit or sends `POST /leads/{lead_id}/follow-up`.
2. `app/email_generator.py` supplies only structured lead attributes and the sanitized original inquiry to the LLM with instructions not to fabricate pricing, specs, discounts, or policies.
3. The LLM returns `email_subject`, `email_body`, and `recommended_next_action`, which are validated via `FollowUpDraft` and persisted to the `leads` table.
4. The operator reviews/edits the draft in the UI, saves edits via `PATCH /leads/{lead_id}`, and copies or downloads the `.txt` draft for manual sending. Email drafts are never sent automatically.

## Database Schema & SQLAlchemy Integration

`app/database.py` configures the SQLAlchemy 2.x engine and `SessionLocal` dependency (`get_db`), creating parent directories and initializing tables automatically at FastAPI startup via `init_db()` in `lifespan`. `app/crud.py` encapsulates safe parameterized ORM queries for CRUD, filtering, score recalculation on `PATCH`, and `GET /analytics` aggregations (total leads, priority counts, average score, and status/priority/intent distributions).

SQLite table `leads` defined in `app/models.py`:

| Column | Type | Nullable | Description |
|---|---|---|---|
| `id` | Integer (PK) | No | Auto-increment lead identifier |
| `customer_name` | String(255) | Yes | Extracted or edited customer name |
| `email` | String(255) | Yes | Customer email address |
| `phone_number` | String(64) | Yes | Customer phone number |
| `location` | String(255) | Yes | Customer city/region |
| `product_or_service` | Text | Yes | Requested product or service |
| `budget_amount` | Float | Yes | Normalized numeric budget |
| `budget_currency` | String(16) | Yes | Currency code/symbol (e.g., `INR`, `USD`) |
| `budget_precision` | String(32) | Yes | `specific`, `approximate`, `mentioned_unspecified`, `none` |
| `purchase_timeline` | String(64) | No | `Immediate`, `Within one month`, `Within three months`, `Long-term`, `Unknown` |
| `inquiry_intent` | String(64) | No | `Purchase inquiry`, `Quotation request`, `Product information`, `General inquiry`, `Support request`, `Other` |
| `additional_requirements` | Text | Yes | Extra constraints or specifications |
| `requirement_clarity` | String(32) | No | `clear`, `partial`, `unclear` |
| `lead_score` | Integer | No | Deterministic score (`0–100`) |
| `lead_priority` | String(32) | No | `Hot Lead`, `Warm Lead`, `Cold Lead` |
| `lead_status` | String(32) | No | `New`, `Contacted`, `Qualified`, `Converted`, `Closed` |
| `original_inquiry` | Text | No | Verbatim original customer message |
| `classification_explanation` | Text | Yes | Grounded explanation for assigned intent/urgency |
| `scoring_breakdown` | JSON | No | Full criterion breakdown and disclaimer |
| `generated_email_subject` | String(500) | Yes | Saved follow-up email subject |
| `generated_email_body` | Text | Yes | Saved follow-up email body |
| `recommended_next_action` | Text | Yes | Saved next action for sales/ops |
| `created_at` | DateTime(UTC) | No | Record creation timestamp |
| `updated_at` | DateTime(UTC) | No | Last update timestamp |

## REST API Endpoints

Interactive Swagger docs are available at `http://127.0.0.1:8000/docs`.

| Method | Path | Description | Success Status |
|---|---|---|---|
| `GET` | `/health` | Check backend health, DB connectivity, and default provider config | `200 OK` |
| `POST` | `/leads/analyze` | Extract fields, classify intent/urgency, and calculate score without saving | `200 OK` |
| `POST` | `/leads` | Validate and store a reviewed lead in SQLite | `201 Created` |
| `GET` | `/leads` | List leads with optional `search`, `priority`, `status`, `intent`, `sort_by`, `sort_order` | `200 OK` |
| `GET` | `/leads/{lead_id}` | Retrieve a single lead by ID | `200 OK` / `404` |
| `PATCH` | `/leads/{lead_id}` | Update lead fields/status and recalculate score & priority | `200 OK` / `404` |
| `DELETE` | `/leads/{lead_id}` | Delete a lead permanently | `200 OK` / `404` |
| `POST` | `/leads/{lead_id}/follow-up` | Generate and persist a follow-up email draft for the lead | `200 OK` / `404` |
| `GET` | `/analytics` | Return DB-derived totals, average score, and distributions | `200 OK` |

## Installation Instructions

From the `lead-intelligence-system` directory (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Environment Variable Configuration

Copy `.env.example` to `.env` and fill in your credentials:

```powershell
Copy-Item .env.example .env
```

Variables supported in `.env`:

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `groq` | Default provider (`groq` or `ollama`) |
| `GROQ_API_KEY` | *(placeholder)* | Your Groq API key |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq chat model name (`llama-3.1-8b-instant` returned HTTP 404) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server URL |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Local Ollama model name |
| `DATABASE_URL` | `sqlite:///./data/leads.db` | SQLAlchemy database URL |
| `BACKEND_URL` | `http://127.0.0.1:8000` | FastAPI URL used by Streamlit frontend |
| `REQUEST_TIMEOUT` | `30` | HTTP request timeout in seconds |

## Startup Commands

Start the FastAPI backend (Terminal 1):

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Start the Streamlit frontend (Terminal 2):

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend/ui.py --server.port 8501
```

Run the automated test suite:

```powershell
.\.venv\Scripts\pytest.exe -v
```

## Example Customer Inquiries

Eleven synthetic scenarios are provided in `sample_data/sample_inquiries.json`, including:

- **Quotation Request**: *"Hi, I'm Rahul from Mumbai. I'm looking for a solar installation for my commercial building. My budget is around ₹8 lakh, and I want to complete the installation within the next month. Please send me a quotation."*
- **High-Intent Purchase**: *"Hello, this is Ananya Verma, Procurement Lead at Verve Logistics in Bengaluru. We are ready to purchase 25 enterprise laptops and docking stations this week. Our approved budget is ₹18,50,000..."*
- **Support Request**: *"Hi support, our inverter unit installed last year (Serial #INV-4491) is showing an E04 grid voltage fault since this morning..."*
- Plus urgent, missing-budget, missing-contact, multi-product, low-intent, long-term, product-info, and ambiguous inquiries.

## Test Results

- **Automated Mocked & Integration Suite (`pytest -v`)**: **28 passed, 2 skipped** (30 total) covering deterministic scoring boundaries, mocked LLM extraction/classification, malformed JSON handling, provider error mapping, local-only Ollama isolation, SQLite persistence across engine restarts, and end-to-end FastAPI CRUD/analytics workflows.
- **Live Cloud LLM (Groq)**: Initial testing with `llama-3.1-8b-instant` returned HTTP 404; switching `.env` to `GROQ_MODEL=openai/gpt-oss-20b` resolved the issue, and `tests/test_live_llm.py::test_live_groq_full_pipeline` **passed** against the live Groq API.
- **Live Local LLM (Ollama)**: `test_live_ollama_full_pipeline` **failed** during live testing due to a host-level Ollama CUDA runtime error (`HTTP 500: llama-server process has terminated ... CUDA error: device kernel image is invalid`).
- **Startup Probes**: Verified `uvicorn app.main:app` (`/health` and `/docs` returned `200`) and `streamlit run frontend/ui.py` (`/_stcore/health` returned `200 ok`).

## Known Limitations

- Lead scoring uses predefined illustrative business rules rather than a trained machine learning model or validated conversion probability.
- Generated follow-up emails are editable drafts only and are not automatically sent.
- **Optional Ollama Integration**: Local inference via `qwen2.5:3b` encountered a host CUDA runtime error (`0xc0000409`) during live testing and is therefore documented as an optional integration with a known runtime limitation rather than verified working local inference.
- `llama-3.1-8b-instant` returned HTTP 404 on Groq; use `GROQ_MODEL=openai/gpt-oss-20b` in `.env`.
- Single-user local development setup without authentication, multi-tenancy, or external CRM integration.

## Future Improvements

- Configurable scoring weights editable via API or admin UI settings.
- CSV/JSON export of filtered leads from Lead Management.
- Optional batch analysis endpoint for importing multiple inquiries at once.
- Integration tests against live Groq API once credentials are supplied in `.env`.
