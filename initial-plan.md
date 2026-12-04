# Project Specification: Medtech Post-Market Adverse Event & Device Failure Triage Agent

## 1. Objective & Business Context

Build a lightweight, deterministic-guardrailed AI agent prototype tailored for **Uniphar Medtech** (a healthcare and medical device distributor operating across Ireland and the UK).

**Operational Problem:** Distributors have regulatory vigilance obligations to monitor post-market medical device incidents. Real incident narratives submitted by clinicians and patients are unedited, high-variance free text that mix hardware faults, user setup errors, and patient clinical outcomes, and submitters frequently misclassify incident severity.

**Core Goal:** Ingest real, unstructured medical device adverse event reports from the **openFDA MAUDE API**, extract structured engineering and clinical findings, cross-reference live recall databases via tool calling, enforce deterministic Responsible AI safety guardrails, and output a standardized **Quality Engineering Handover Brief** for human review.

---

## 2. Data Sources (100% Real, Public APIs — Zero Synthetic Text)

1. **Primary Event Data (`openFDA MAUDE API`):**
* Endpoint: `[https://api.fda.gov/device/event.json](https://api.fda.gov/device/event.json)`
* Example Query: `?search=device.generic_name:glucose+AND+_exists_:mdr_text.text&limit=20`
* Key Fields to Extract:
* `mdr_report_key` (Unique report ID)
* `event_type` (Submitter's initial label: `Malfunction`, `Injury`, `Death`, `Other`)
* `date_received`
* `device[].brand_name`, `device[].generic_name`, `device[].manufacturer_d_name`, `device[].device_report_product_code`
* `mdr_text[].text` (Concatenate entries where `text_type_code` is `Description of Event or Problem` or `Additional Manufacturer Narrative`)




2. **Recall Cross-Reference Tool (`openFDA Device Recall API`):**
* Endpoint: `[https://api.fda.gov/device/recall.json](https://api.fda.gov/device/recall.json)`
* Query logic: Search by `product_code` or `brand_name` to check if an active/historical Class I, II, or III recall exists for the reported device.



---

## 3. System Architecture & Agent Workflow

### Step 1: Data Ingestion & Normalization (`data_loader.py`)

* Fetch real records from `device/event.json` and cache a curated set of 15–20 diverse records locally (`sample_maude_events.json`) so the UI works reliably offline/instantly, while retaining a live-fetch option.
* Ensure the cached sample includes:
* Standard hardware/consumable malfunctions (e.g., sensor adhesive failure, occlusion alarm).
* **Misclassified severity edge cases** (where `event_type == Malfunction`, but `mdr_text.text` describes patient injury/hospitalization).
* **Ambiguous/truncated narratives** (insufficient detail to determine root cause).



### Step 2: Structured Narrative Extraction (`agent.py`)

Use an LLM with strict **Structured Outputs (Pydantic schema)** to parse `mdr_text.text` into:

* `device_identified`: `str`
* `failure_mode`: `str` (Concise technical summary of what failed)
* `root_cause_category`: `Literal[Hardware_Software_Defect, Consumable_Batch_Issue, User_Setup_Error, Clinical_Biological_Reaction, INSUFFICIENT_DATA]`
* `clinical_harm_detected`: `bool`
* `clinical_harm_summary`: `Optional[str]`
* `recommended_urgency`: `Literal[Routine_Log, QA_Investigation, Urgent_Vigilance_Escalation]`
* `evidence_quote`: `str` (Must be an **exact verbatim substring** copied directly from `mdr_text.text` justifying the classification)
* `reasoning_trace`: `str` (Brief 2-sentence explanation for a non-technical stakeholder)

### Step 3: Tool Calling (`tools.py`)

Equip the agent with a Python tool `check_active_recalls(product_code: str, brand_name: str) -> dict` that queries `api.fda.gov/device/recall.json` and returns:

* `recall_found`: `bool`
* `recall_count`: `int`
* `most_recent_recall_reason`: `Optional[str]`
* `recall_classification`: `Optional[str]` (Class I / II / III)

### Step 4: Responsible AI Guardrails (`guardrails.py`)

Run deterministic Python validation checks **after** LLM extraction and **before** generating the final output:

1. **Verbatim Grounding Check (Anti-Hallucination):**
* Verify `extraction.evidence_quote.strip() in raw_narrative` (using case-insensitive normalized whitespace check).
* If `False`, flag `HALLUCINATION_WARNING` and force re-extraction or human review.


2. **Calibrated Abstention Check:**
* If `len(raw_narrative.split()) < 15` or narrative contains redaction/truncation markers without a clear failure description, enforce `root_cause_category == INSUFFICIENT_DATA` and set action to `REQUEST_HOSPITAL_FOLLOWUP`.


3. **Deterministic Safety Override (Fail-Safe):**
* Scan raw metadata (`event_type in [Injury, Death]`) and raw text against high-risk clinical keywords (`[hospitalized, hospitalisation, emergency room, er visit, unconscious, seizure, burn, severe hypoglycemia, diabetic ketoacidosis, dka, death, died]`).
* If triggered AND the LLM rated urgency below `Urgent_Vigilance_Escalation`, **deterministically override** urgency to `Urgent_Vigilance_Escalation` and log `GUARDRAIL_OVERRIDE_TRIGGERED: Clinical risk detected in source text/metadata`.


4. **Human-in-the-Loop (HITL) Lock:**
* All outputs terminate with `status = PENDING_QA_SPECIALIST_APPROVAL`. The agent never auto-submits regulatory reports.



### Step 5: Handover Output & UI (`app.py`)

Build a clean, single-page **Streamlit** application containing:

1. **Input Selector:** Dropdown of pre-loaded real MAUDE reports (labeled by report key and device) + a button to fetch a random live record from openFDA.
2. **Side-by-Side View:**
* **Left Column:** Raw MAUDE metadata (`event_type`, `brand_name`, `product_code`) and unedited `mdr_text` narrative.
* **Right Column:**
* **Guardrail Status Banner:** Green (`PASSED`) or Amber/Red (`SAFETY OVERRIDE TRIGGERED` / `INSUFFICIENT DATA ABSTENTION`).
* **Structured Triage Card:** Failure mode, root cause, clinical harm status, and highlighted verbatim `evidence_quote`.
* **Live Recall Check Result:** Output from the `device/recall.json` tool call.
* **QA Handover Summary:** Clean, non-technical briefing ready for copy/approval, plus expandable raw JSON/audit log.




3. **Evaluation Tab:** A static benchmark table showing how the agent + guardrails performed across 10–15 real test cases (specifically highlighting cases caught by the deterministic safety override and abstention rules).

---

## 4. Technical Stack & Constraints

* **Language:** Python 3.11+
* **Libraries:** `requests`, `pydantic`, `streamlit`, `openai` (or `google-genai` / `anthropic` — configure via environment variable `LLM_API_KEY` so model provider is swappable).
* **Session Rate Limiting:** Cap live LLM calls per Streamlit session (e.g., `max_runs = 15` in `st.session_state`) to protect API credits during public recruiter demos.
* **Code Structure:**
```text
├── app.py                  # Streamlit UI & session rate limiting
├── data_loader.py          # openFDA MAUDE API client & sample caching
├── tools.py                # openFDA Device Recall lookup tool
├── agent.py                # Pydantic schemas & LLM structured extraction + tool loop
├── guardrails.py           # Deterministic grounding, abstention & safety overrides
├── evaluate.py             # Script to batch-run 15 real records and save eval metrics
├── data/
│   ├── sample_events.json  # 15-20 cached real MAUDE records (including edge cases)
│   └── eval_results.json   # Pre-computed benchmark results for the UI Evaluation tab
├── requirements.txt
└── README.md               # Architecture diagram, business ROI, and Responsible AI breakdown

```



## 5. Definition of Done

* Running `streamlit run app.py` launches cleanly with zero manual setup beyond setting `LLM_API_KEY`.
* Every classification is backed by a verified verbatim substring from `mdr_text`.
* At least 2 cached test cases demonstrably trigger the **Deterministic Safety Override** (catching clinical harm hidden inside a `Malfunction`-labeled report) and 1 triggers **Calibrated Abstention**.
* `README.md` clearly documents why an LLM is required (unstructured clinical prose + entity/cause disambiguation), how the agent routes across quality/vigilance functions, and how each guardrail mitigates regulatory risk.
