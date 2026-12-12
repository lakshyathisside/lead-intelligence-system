"""Streamlit frontend for the AI-Powered Lead Intelligence & Follow-up System."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx
import streamlit as st
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").strip().rstrip("/")
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "60") or "60")
SAMPLE_DATA_PATH = BASE_DIR / "sample_data" / "sample_inquiries.json"

INTENT_OPTIONS = [
    "Purchase inquiry",
    "Quotation request",
    "Product information",
    "General inquiry",
    "Support request",
    "Other",
]
TIMELINE_OPTIONS = [
    "Immediate",
    "Within one month",
    "Within three months",
    "Long-term",
    "Unknown",
]
STATUS_OPTIONS = ["New", "Contacted", "Qualified", "Converted", "Closed"]
PRIORITY_OPTIONS = ["Hot Lead", "Warm Lead", "Cold Lead"]
BUDGET_PRECISION_OPTIONS = ["specific", "approximate", "mentioned_unspecified", "none"]
CLARITY_OPTIONS = ["clear", "partial", "unclear"]
TONE_OPTIONS = ["Professional", "Friendly", "Concise"]


def _api_request(
    method: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
) -> tuple[bool, Any]:
    url = f"{BACKEND_URL}{path}"
    try:
        with httpx.Client(timeout=REQUEST_TIMEOUT) as client:
            resp = client.request(method, url, json=json_body, params=params)
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except ValueError:
                detail = resp.text
            return False, f"API Error ({resp.status_code}): {detail}"
        return True, resp.json()
    except httpx.ConnectError:
        return (
            False,
            f"Cannot connect to backend at {BACKEND_URL}. "
            "Start FastAPI with: uvicorn app.main:app --reload",
        )
    except httpx.TimeoutException:
        return False, f"Request timed out after {REQUEST_TIMEOUT}s."
    except httpx.HTTPError as exc:
        return False, f"HTTP request failed: {exc}"


def _load_sample_inquiries() -> list[dict[str, str]]:
    if not SAMPLE_DATA_PATH.exists():
        return []
    try:
        return json.loads(SAMPLE_DATA_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def _render_scoring_breakdown(scoring: dict[str, Any]) -> None:
    st.subheader("Lead Score & Breakdown")
    col1, col2 = st.columns(2)
    col1.metric("Lead Score", f"{scoring['total_score']} / {scoring.get('max_score', 100)}")
    col2.metric("Priority", scoring["priority"])

    rows = []
    labels = {
        "purchase_intent": "Purchase Intent",
        "purchase_timeline": "Purchase Timeline",
        "budget_information": "Budget Information",
        "contact_information": "Contact Information",
        "requirement_clarity": "Requirement Clarity",
    }
    for key, label in labels.items():
        crit = scoring.get(key, {})
        rows.append(
            {
                "Criterion": label,
                "Points": crit.get("points", 0),
                "Max": crit.get("max_points", 0),
                "Reason": crit.get("reason", ""),
            }
        )
    st.table(rows)
    st.caption(
        scoring.get(
            "disclaimer",
            "Illustrative business rules (0-100 scale), not a trained prediction model or validated conversion probability.",
        )
    )


def _render_lead_analysis_section(selected_provider: str) -> None:
    st.header("Lead Analysis")
    st.write(
        "Paste an unstructured customer inquiry or load a sample inquiry to extract "
        "structured fields, classify intent/urgency, compute a deterministic score, "
        "and review before saving."
    )

    samples = _load_sample_inquiries()
    if samples:
        sample_labels = ["-- Enter custom inquiry --"] + [
            f"{item['scenario']}" for item in samples
        ]
        chosen = st.selectbox("Load Sample Inquiry (Optional)", sample_labels)
        if chosen != "-- Enter custom inquiry --":
            idx = sample_labels.index(chosen) - 1
            if st.button("Populate Sample Text"):
                st.session_state["inquiry_input"] = samples[idx]["inquiry"]

    inquiry_text = st.text_area(
        "Customer Inquiry",
        key="inquiry_input",
        height=140,
        placeholder="Paste customer message, email, or web form inquiry here...",
    )

    if st.button("Analyze Inquiry", type="primary"):
        if not inquiry_text or len(inquiry_text.strip()) < 5:
            st.warning("Please enter at least 5 characters for the customer inquiry.")
        else:
            with st.spinner(f"Analyzing inquiry with {selected_provider}..."):
                ok, result = _api_request(
                    "POST",
                    "/leads/analyze",
                    json_body={
                        "inquiry": inquiry_text.strip(),
                        "provider": selected_provider,
                    },
                )
            if ok:
                st.session_state["analysis_result"] = result
                st.success(
                    f"Analyzed using **{result['provider_used']}** (`{result['model_used']}`)."
                )
            else:
                st.error(result)

    analysis = st.session_state.get("analysis_result")
    if not analysis:
        return

    extracted = analysis["extracted"]
    classification = analysis["classification"]
    scoring = analysis["scoring"]

    st.divider()
    st.caption(
        f"Provider used: `{analysis['provider_used']}` | Model: `{analysis['model_used']}`"
    )

    with st.expander("Classification Explanation", expanded=True):
        c1, c2 = st.columns(2)
        c1.write(f"**Inquiry Intent:** {classification['inquiry_intent']}")
        c2.write(f"**Purchase Timeline:** {classification['purchase_timeline']}")
        st.write(f"**Explanation:** {classification['classification_explanation']}")

    _render_scoring_breakdown(scoring)

    st.subheader("Review & Edit Extracted Lead Before Saving")
    with st.form("save_lead_form"):
        c1, c2 = st.columns(2)
        customer_name = c1.text_input(
            "Customer Name", value=extracted.get("customer_name") or ""
        )
        email = c2.text_input("Email Address", value=extracted.get("email") or "")
        phone_number = c1.text_input(
            "Phone Number", value=extracted.get("phone_number") or ""
        )
        location = c2.text_input("Location", value=extracted.get("location") or "")

        product_or_service = st.text_input(
            "Product or Service Requirement",
            value=extracted.get("product_or_service") or "",
        )

        b1, b2, b3 = st.columns(3)
        raw_budget = extracted.get("budget_amount")
        budget_str = b1.text_input(
            "Budget Amount (numeric)",
            value="" if raw_budget is None else str(raw_budget),
        )
        budget_currency = b2.text_input(
            "Budget Currency", value=extracted.get("budget_currency") or ""
        )
        budget_precision = b3.selectbox(
            "Budget Precision",
            BUDGET_PRECISION_OPTIONS,
            index=BUDGET_PRECISION_OPTIONS.index(
                extracted.get("budget_precision", "none")
                if extracted.get("budget_precision") in BUDGET_PRECISION_OPTIONS
                else "none"
            ),
        )

        m1, m2, m3 = st.columns(3)
        intent_val = extracted.get("inquiry_intent", "Other")
        inquiry_intent = m1.selectbox(
            "Inquiry Intent",
            INTENT_OPTIONS,
            index=INTENT_OPTIONS.index(intent_val) if intent_val in INTENT_OPTIONS else 5,
        )
        timeline_val = extracted.get("purchase_timeline", "Unknown")
        purchase_timeline = m2.selectbox(
            "Purchase Timeline",
            TIMELINE_OPTIONS,
            index=TIMELINE_OPTIONS.index(timeline_val)
            if timeline_val in TIMELINE_OPTIONS
            else 4,
        )
        clarity_val = extracted.get("requirement_clarity", "unclear")
        requirement_clarity = m3.selectbox(
            "Requirement Clarity",
            CLARITY_OPTIONS,
            index=CLARITY_OPTIONS.index(clarity_val)
            if clarity_val in CLARITY_OPTIONS
            else 2,
        )

        additional_requirements = st.text_area(
            "Additional Requirements",
            value=extracted.get("additional_requirements") or "",
            height=80,
        )
        lead_status = st.selectbox("Initial Lead Status", STATUS_OPTIONS, index=0)

        submitted = st.form_submit_button("Save Lead to Database", type="primary")
        if submitted:
            parsed_budget: float | None = None
            if budget_str.strip():
                try:
                    parsed_budget = float(budget_str.replace(",", "").strip())
                    if parsed_budget < 0:
                        st.error("Budget amount cannot be negative.")
                        return
                except ValueError:
                    st.error("Budget amount must be a valid number or left blank.")
                    return

            payload = {
                "customer_name": customer_name.strip() or None,
                "email": email.strip() or None,
                "phone_number": phone_number.strip() or None,
                "location": location.strip() or None,
                "product_or_service": product_or_service.strip() or None,
                "budget_amount": parsed_budget,
                "budget_currency": budget_currency.strip() or None,
                "budget_precision": budget_precision,
                "purchase_timeline": purchase_timeline,
                "inquiry_intent": inquiry_intent,
                "additional_requirements": additional_requirements.strip() or None,
                "requirement_clarity": requirement_clarity,
                "lead_status": lead_status,
                "original_inquiry": extracted["original_inquiry"],
                "classification_explanation": classification.get(
                    "classification_explanation"
                ),
            }
            ok, saved = _api_request("POST", "/leads", json_body=payload)
            if ok:
                st.success(
                    f"Lead #{saved['id']} saved! Final Score: {saved['lead_score']}/100 ({saved['lead_priority']})."
                )
            else:
                st.error(saved)


def _render_lead_management_section() -> None:
    st.header("Lead Management")

    f1, f2, f3, f4 = st.columns(4)
    search_query = f1.text_input("Search", placeholder="Name, email, product, city...")
    priority_filter = f2.selectbox("Priority", ["All"] + PRIORITY_OPTIONS)
    status_filter = f3.selectbox("Status", ["All"] + STATUS_OPTIONS)
    intent_filter = f4.selectbox("Intent", ["All"] + INTENT_OPTIONS)

    s1, s2 = st.columns(2)
    sort_by = s1.selectbox("Sort By", ["lead_score", "created_at", "updated_at"])
    sort_order = s2.selectbox("Sort Order", ["desc", "asc"])

    params: dict[str, Any] = {"sort_by": sort_by, "sort_order": sort_order}
    if search_query.strip():
        params["search"] = search_query.strip()
    if priority_filter != "All":
        params["priority"] = priority_filter
    if status_filter != "All":
        params["status"] = status_filter
    if intent_filter != "All":
        params["intent"] = intent_filter

    ok, leads = _api_request("GET", "/leads", params=params)
    if not ok:
        st.error(leads)
        return

    if not leads:
        st.info("No leads match the current filters.")
        return

    table_rows = [
        {
            "ID": lead["id"],
            "Name": lead["customer_name"] or "Unknown",
            "Requirement": lead["product_or_service"] or "-",
            "Location": lead["location"] or "-",
            "Intent": lead["inquiry_intent"],
            "Timeline": lead["purchase_timeline"],
            "Score": lead["lead_score"],
            "Priority": lead["lead_priority"],
            "Status": lead["lead_status"],
        }
        for lead in leads
    ]
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    lead_map = {
        f"#{lead['id']} — {lead['customer_name'] or 'Unknown'} ({lead['lead_priority']}, {lead['lead_score']})": lead
        for lead in leads
    }
    selected_label = st.selectbox("Select Lead to View / Update / Delete", list(lead_map.keys()))
    lead = lead_map[selected_label]

    with st.expander("Original Inquiry & Scoring Breakdown", expanded=False):
        st.write("**Original Inquiry:**")
        st.info(lead["original_inquiry"])
        if lead.get("classification_explanation"):
            st.write(f"**Classification Explanation:** {lead['classification_explanation']}")
        if lead.get("scoring_breakdown"):
            _render_scoring_breakdown(lead["scoring_breakdown"])

    st.subheader(f"Update Lead #{lead['id']}")
    with st.form(f"update_lead_form_{lead['id']}"):
        c1, c2 = st.columns(2)
        name_val = c1.text_input("Customer Name", value=lead["customer_name"] or "")
        email_val = c2.text_input("Email", value=lead["email"] or "")
        phone_val = c1.text_input("Phone", value=lead["phone_number"] or "")
        loc_val = c2.text_input("Location", value=lead["location"] or "")
        prod_val = st.text_input("Product / Service", value=lead["product_or_service"] or "")

        u1, u2, u3 = st.columns(3)
        budget_str = u1.text_input(
            "Budget Amount",
            value="" if lead["budget_amount"] is None else str(lead["budget_amount"]),
        )
        currency_val = u2.text_input("Currency", value=lead["budget_currency"] or "")
        status_val = u3.selectbox(
            "Lead Status",
            STATUS_OPTIONS,
            index=STATUS_OPTIONS.index(lead["lead_status"])
            if lead["lead_status"] in STATUS_OPTIONS
            else 0,
        )

        u4, u5 = st.columns(2)
        intent_val = u4.selectbox(
            "Inquiry Intent",
            INTENT_OPTIONS,
            index=INTENT_OPTIONS.index(lead["inquiry_intent"])
            if lead["inquiry_intent"] in INTENT_OPTIONS
            else 5,
        )
        timeline_val = u5.selectbox(
            "Purchase Timeline",
            TIMELINE_OPTIONS,
            index=TIMELINE_OPTIONS.index(lead["purchase_timeline"])
            if lead["purchase_timeline"] in TIMELINE_OPTIONS
            else 4,
        )

        if st.form_submit_button("Save Updates", type="primary"):
            parsed_budget: float | None = None
            if budget_str.strip():
                try:
                    parsed_budget = float(budget_str.replace(",", "").strip())
                    if parsed_budget < 0:
                        st.error("Budget amount cannot be negative.")
                        return
                except ValueError:
                    st.error("Budget amount must be numeric.")
                    return

            patch_payload = {
                "customer_name": name_val.strip() or None,
                "email": email_val.strip() or None,
                "phone_number": phone_val.strip() or None,
                "location": loc_val.strip() or None,
                "product_or_service": prod_val.strip() or None,
                "budget_amount": parsed_budget,
                "budget_currency": currency_val.strip() or None,
                "lead_status": status_val,
                "inquiry_intent": intent_val,
                "purchase_timeline": timeline_val,
            }
            ok_upd, updated = _api_request("PATCH", f"/leads/{lead['id']}", json_body=patch_payload)
            if ok_upd:
                st.success(
                    f"Lead #{updated['id']} updated! Recalculated Score: {updated['lead_score']}/100 ({updated['lead_priority']})."
                )
                st.rerun()
            else:
                st.error(updated)

    with st.expander("Danger Zone — Delete Lead"):
        confirm_delete = st.checkbox(
            f"Confirm permanent deletion of Lead #{lead['id']}",
            key=f"confirm_del_{lead['id']}",
        )
        if st.button("Delete Lead", key=f"del_btn_{lead['id']}", disabled=not confirm_delete):
            ok_del, res_del = _api_request("DELETE", f"/leads/{lead['id']}")
            if ok_del:
                st.success(f"Lead #{lead['id']} deleted.")
                st.rerun()
            else:
                st.error(res_del)


def _render_follow_up_section(selected_provider: str) -> None:
    st.header("Follow-up Email Generator")
    st.write(
        "Generate a personalized draft for manual review. Automated email sending is intentionally disabled."
    )

    ok, leads = _api_request("GET", "/leads", params={"sort_by": "created_at", "sort_order": "desc"})
    if not ok:
        st.error(leads)
        return
    if not leads:
        st.info("No saved leads found. Analyze and save a lead first.")
        return

    lead_map = {
        f"#{lead['id']} — {lead['customer_name'] or 'Unknown'} | {lead['product_or_service'] or 'No requirement'} ({lead['lead_priority']})": lead
        for lead in leads
    }
    chosen_label = st.selectbox("Select Saved Lead", list(lead_map.keys()))
    lead = lead_map[chosen_label]

    col1, col2 = st.columns(2)
    tone = col1.selectbox("Email Tone", TONE_OPTIONS)
    col2.text_input("LLM Provider", value=selected_provider, disabled=True)

    if st.button("Generate Follow-up Draft", type="primary"):
        with st.spinner(f"Generating {tone.lower()} draft with {selected_provider}..."):
            ok_gen, gen_res = _api_request(
                "POST",
                f"/leads/{lead['id']}/follow-up",
                json_body={"tone": tone, "provider": selected_provider},
            )
        if ok_gen:
            st.success(
                f"Draft generated with **{gen_res['provider_used']}** (`{gen_res['model_used']}`) and saved."
            )
            lead = gen_res["lead"]
            st.session_state[f"draft_subject_{lead['id']}"] = lead["generated_email_subject"] or ""
            st.session_state[f"draft_body_{lead['id']}"] = lead["generated_email_body"] or ""
            st.session_state[f"draft_action_{lead['id']}"] = lead["recommended_next_action"] or ""
        else:
            st.error(gen_res)

    subj_key = f"draft_subject_{lead['id']}"
    body_key = f"draft_body_{lead['id']}"
    act_key = f"draft_action_{lead['id']}"

    if subj_key not in st.session_state:
        st.session_state[subj_key] = lead.get("generated_email_subject") or ""
    if body_key not in st.session_state:
        st.session_state[body_key] = lead.get("generated_email_body") or ""
    if act_key not in st.session_state:
        st.session_state[act_key] = lead.get("recommended_next_action") or ""

    edited_subject = st.text_input("Email Subject", key=subj_key)
    edited_body = st.text_area("Email Body (Editable)", key=body_key, height=220)
    edited_action = st.text_input("Recommended Next Action", key=act_key)

    b1, b2 = st.columns(2)
    if b1.button("Save Edited Draft"):
        ok_save, save_res = _api_request(
            "PATCH",
            f"/leads/{lead['id']}",
            json_body={
                "generated_email_subject": edited_subject.strip() or None,
                "generated_email_body": edited_body.strip() or None,
                "recommended_next_action": edited_action.strip() or None,
            },
        )
        if ok_save:
            st.success("Edited draft saved to database.")
        else:
            st.error(save_res)

    full_email_text = f"Subject: {edited_subject}\n\n{edited_body}".strip()
    b2.download_button(
        "Download Draft (.txt)",
        data=full_email_text,
        file_name=f"lead_{lead['id']}_followup.txt",
        mime="text/plain",
        disabled=not bool(edited_body.strip()),
    )

    if edited_body.strip():
        st.caption("Copyable Draft Preview:")
        st.code(full_email_text, language="text")


def _render_dashboard_section() -> None:
    st.header("Lead Analytics Dashboard")
    st.caption("All statistics below are computed directly from stored SQLite records.")

    ok, stats = _api_request("GET", "/analytics")
    if not ok:
        st.error(stats)
        return

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Leads", stats["total_leads"])
    m2.metric("Hot Leads", stats["hot_leads"])
    m3.metric("Warm Leads", stats["warm_leads"])
    m4.metric("Cold Leads", stats["cold_leads"])
    m5.metric("Avg Score", f"{stats['average_lead_score']:.1f}")

    if stats["total_leads"] == 0:
        st.info("No leads stored yet. Analyze and save leads to populate charts.")
        return

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Priority Distribution")
        st.bar_chart(stats["priority_distribution"])
    with c2:
        st.subheader("Status Distribution")
        st.bar_chart(stats["status_distribution"])

    if stats.get("intent_distribution"):
        st.subheader("Inquiry Intent Distribution")
        st.bar_chart(stats["intent_distribution"])


def main() -> None:
    st.set_page_config(
        page_title="AI Lead Intelligence & Follow-up System",
        layout="wide",
    )
    st.title("AI-Powered Lead Intelligence & Follow-up System")

    with st.sidebar:
        st.subheader("System Configuration")
        ok_health, health = _api_request("GET", "/health")
        if ok_health:
            st.success(f"Backend: {health['status'].upper()} | DB: {health['database']}")
            default_prov = health.get("default_provider", "groq")
            groq_ok = health.get("groq_configured", False)
            ollama_model = health.get("ollama_model", "qwen2.5:3b")
            st.caption(
                f"Groq key configured: {'Yes' if groq_ok else 'No'} | Ollama model: `{ollama_model}`"
            )
        else:
            st.error("Backend unreachable")
            st.caption(health)
            default_prov = "groq"

        provider_options = ["groq", "ollama"]
        default_idx = 1 if default_prov == "ollama" else 0
        selected_provider = st.radio(
            "LLM Provider",
            provider_options,
            index=default_idx,
            help="Choose Groq (cloud) or Ollama (local-only processing).",
        )
        if selected_provider == "ollama":
            st.info("Local-only mode: inquiries stay on localhost and are never sent to cloud APIs.")

        st.divider()
        section = st.radio(
            "Navigation",
            [
                "Lead Analysis",
                "Lead Management",
                "Follow-up Email Generator",
                "Dashboard",
            ],
        )

    if section == "Lead Analysis":
        _render_lead_analysis_section(selected_provider)
    elif section == "Lead Management":
        _render_lead_management_section()
    elif section == "Follow-up Email Generator":
        _render_follow_up_section(selected_provider)
    else:
        _render_dashboard_section()


if __name__ == "__main__":
    main()
