# Maude Triage Agent — Build Plan

> A portfolio prototype for a graduate AI-agent developer role at Uniphar Medtech.
> This is the original build spec kept for historical context. The shipped
> demo-only behavior is documented in `README.md`; this plan still describes
> earlier live-mode ideas that the app no longer implements.

---

## 1. In plain English

Medical device companies have a legal duty to watch for problems with their
devices after they are sold ("post-market surveillance"). Hospitals, patients,
and clinicians send in free-text incident reports. Those reports are messy: they
mix hardware faults, user errors, and patient injuries, and people often label
the severity wrong.

This project builds a small, careful AI assistant that reads one of those real
reports and turns it into a clean, structured summary for a human quality
specialist to review. It never files a regulatory report by itself — a person
always makes the final call.

The interesting engineering is not "call an LLM." It is the **safety layer
around the LLM**: every claim must be backed by an exact quote from the source,
high-risk cases are caught by deterministic rules even if the model misses them,
and the assistant says "I don't have enough information" when the report is too
thin.

**Why it matters to Uniphar Medtech:** Uniphar distributes medical devices across
Ireland and the UK. Distributors carry vigilance obligations. This prototype
shows how an AI assistant could triage the flood of incident narratives and
route the serious ones to the right team faster, with an auditable trail.

**Why it is a strong portfolio piece:** it uses only real public data, it shows
responsible-AI engineering (not just prompting), it has measurable evaluation,
and it demonstrates domain awareness of medical-device vigilance in the Irish/UK
regulatory context.

---

## 2. What "done" looks like

Running `streamlit run app.py` opens a working app **with no API key at all**
in demo mode, using precomputed results for the cached reports. When an LLM key
is configured, a "Run live" control can process the selected report live. A
user can pick a real cached MAUDE report or fetch a live one, and sees:

- the raw report on the left,
- a structured triage card on the right,
- a guardrail status banner,
- a live recall check,
- and a plain-English handover summary ready for a QA specialist.

An Analytics tab aggregates every processed report by failure mode, owner,
urgency, guardrail status, and clinical-harm rate.

Every classification is backed by a verbatim quote from the narrative. At least
two cached cases demonstrably trigger the deterministic safety override, and at
least one triggers the abstention rule. The README explains the architecture,
the business value, and the Responsible AI design in language a non-engineer can
follow.

---

## 3. Scope

### In scope

- A Python 3.11+ prototype with a Streamlit single-page app.
- Real data from the openFDA MAUDE and Device Recall APIs.
- A curated cache of 15–20 real reports, including deliberate edge cases.
- LLM structured extraction into a strict schema.
- Deterministic guardrails after extraction.
- A recall cross-reference tool.
- A small evaluation harness with metrics.
- Similar-event clustering (stretch, but included).
- An Analytics tab aggregating failure mode, owner, urgency, guardrail status,
  and clinical-harm rate. Guardrail status is a mutually exclusive primary
  status; the tab separately shows the count of any safety-override flag.
- A no-key demo mode backed by committed `data/demo_results.json`, plus an
  optional live mode.
- Hosting preparation for Streamlit Community Cloud.
- Unit tests for the deterministic logic.
- A README with architecture, ROI, and Responsible AI sections.

### Out of scope (explicitly)

- No autonomous regulatory submission.
- No production deployment, auth, or database. Hosting *preparation* is in
  scope; the actual Streamlit Community Cloud deployment is a later firstmate /
  captain step.
- No EU/UK live data ingestion (we use US MAUDE as a real public proxy and
  document the mapping — see section 5).
- No fine-tuning.
- No handling of real patient-identifiable data beyond local demo caching.
- No video deliverable.

---

## 4. Data sources (100% real, public)

### 4.1 Primary event data — openFDA MAUDE

- Endpoint: `https://api.fda.gov/device/event.json`
- Example query:
  `?search=device.generic_name:glucose+AND+_exists_:mdr_text.text&limit=20`
- This is live and verified: the example query returns ~4.1 million matching
  records.

Fields to extract per report:

- `mdr_report_key` — unique report ID
- `event_type` — submitter's label: `Malfunction`, `Injury`, `Death`, `Other`
- `date_received`
- `device[].brand_name`
- `device[].generic_name`
- `device[].manufacturer_d_name`
- `device[].device_report_product_code`
- `device[].udi_di` — preferred recall-matching key when present
- `mdr_text[].text` — concatenate entries whose `text_type_code` is
  `Description of Event or Problem` or `Additional Manufacturer Narrative`
  (both values verified present in live data)

### 4.2 Recall cross-reference — openFDA Device Recall

- Endpoint: `https://api.fda.gov/device/recall.json`
- Match on `product_code` and/or `udi_di` first; fall back to `brand_name`.
- **Important correction:** the device recall endpoint does **not** expose a
  Class I/II/III `classification` field. (That field exists on the drug recall
  endpoint, not the device one.) Return `recall_status`,
  `reason_for_recall`, and the most recent date instead, and be explicit about
  match confidence.

### 4.3 Authentication and rate limits

- openFDA requires an API key for comfortable use. It is free.
- Without a key: 240 requests/minute, **1,000 requests/day per IP**.
- With a key: 240 requests/minute, 120,000 requests/day.
- Read the key from an environment variable (e.g. `OPENFDA_API_KEY`) and
  document that the app still works without one for small demos.

### 4.4 Cached sample

Fetch and cache 15–20 real reports in `data/sample_events.json`. The cache must
include, and label, these edge cases:

- Standard hardware/consumable malfunctions (e.g. sensor adhesive failure,
  occlusion alarm).
- **Misclassified severity:** `event_type == "Malfunction"` but the narrative
  describes a patient injury or hospitalisation.
- **Ambiguous/truncated narratives:** too little detail to determine a root
  cause.

Record the exact query and retrieval date for each cached record so provenance
is auditable.

---

## 5. Irish/UK regulatory mapping (important)

MAUDE is **US FDA** data. Uniphar Medtech operates in **Ireland** and the
**UK**, where post-market vigilance is governed by:

- **Ireland:** HPRA (Health Products Regulatory Authority), under EU MDR
  2017/745.
- **UK:** MHRA, under UK MDR 2002 (as amended).
- **EU:** EUDAMED and the manufacturer's vigilance reporting obligations.

This prototype deliberately uses US MAUDE as a **real, public, high-quality
proxy** because equivalent Irish/UK incident narratives are not openly
downloadable. The README must include a short section, "Why US MAUDE for an
Irish distributor?", that explains:

- the pipeline is data-source-agnostic;
- the structured fields map cleanly to EU vigilance concepts (device
  identification, failure mode, clinical outcome, seriousness);
- a production version would ingest HPRA/MHRA/EUDAMED and internal
  complaint/ERP data;
- the guardrails and human-in-the-loop model are the parts that transfer, and
  they are the hard part.

This turns the biggest apparent weakness into evidence of domain maturity.

---

## 6. Architecture and pipeline

```
openFDA MAUDE ──► data_loader.py ──► cached sample + live fetch
                                            │
                                            ▼
                                     agent.py (LLM)
                              structured extraction (Pydantic)
                                            │
                                            ▼
                                   guardrails.py (deterministic)
                     grounding · abstention · safety override · PII
                                            │
                    ┌───────────────────────┼───────────────────────┐
                    ▼                       ▼                       ▼
             tools.py recall         clustering.py            audit log
                    │                       │                       │
                    └───────────────────────┴───────────────────────┘
                                            ▼
                                      app.py (Streamlit)
```

### 6.1 `data_loader.py`

- Fetch reports from MAUDE.
- Curate and cache the sample set.
- Normalise into a small internal record shape.
- Support both "load from cache" and "fetch one live record".

### 6.2 `agent.py` — structured extraction

Use one primary LLM provider behind a thin adapter. Do **not** claim seamless
provider swapping unless it is actually implemented. Recommended: OpenAI-style
structured outputs, or the `instructor` library to normalise providers.

Extraction schema:

```python
class Extraction(BaseModel):
    device_identified: str
    failure_mode: str
    root_cause_category: Literal[
        "Hardware_Software_Defect",
        "Consumable_Batch_Issue",
        "User_Setup_Error",
        "Clinical_Biological_Reaction",
        "INSUFFICIENT_DATA",
    ]
    clinical_harm_detected: bool
    clinical_harm_summary: str | None
    recommended_urgency: Literal[
        "Routine_Log",
        "QA_Investigation",
        "Urgent_Vigilance_Escalation",
    ]
    routed_to: Literal[
        "QA_Engineering",
        "Regulatory_Vigilance",
        "Clinical_Safety",
    ]
    evidence_quote: str  # exact verbatim substring of the narrative
    risk_signals: list[str]  # verbatim harm/risk substrings; may be empty
    reasoning_trace: str  # 2 sentences for a non-technical stakeholder
```

`routed_to` is new: it makes the "routes across quality/vigilance" claim real.

### 6.3 `tools.py` — recall lookup

```python
def check_active_recalls(product_code: str, brand_name: str,
                         udi_di: str | None = None) -> dict:
    ...
```

Returns:

```python
{
    "recall_found": bool,
    "recall_count": int,
    "most_recent_recall_reason": str | None,
    "recall_status": str | None,          # e.g. "Terminated", "Ongoing"
    "most_recent_recall_date": str | None,
    "match_confidence": Literal["high", "medium", "low"],
}
```

Match priority: `udi_di` → `product_code` → `brand_name`. Always handle the
"no match" path explicitly; never invent a classification.

### 6.4 `guardrails.py` — deterministic checks

Run **after** extraction and **before** any output.

1. **Verbatim grounding (anti-hallucination).**
   Verify `evidence_quote` appears in the raw narrative under a
   case-insensitive, whitespace-normalised comparison. If not, set
   `HALLUCINATION_WARNING` and require human review (or one re-extraction).

2. **Calibrated abstention.**
   If the narrative is too short or lacks a clear failure description, force
   `root_cause_category = INSUFFICIENT_DATA` and action
   `REQUEST_HOSPITAL_FOLLOWUP`. Do not rely on a single word count alone;
   combine length with missing-field and truncation signals.

3. **Deterministic safety override (fail-safe).**
   Scan `event_type` and the raw text for high-risk clinical terms
   (`hospitalized`, `hospitalisation`, `emergency room`, `ER visit`,
   `unconscious`, `seizure`, `burn`, `severe hypoglycemia`,
   `diabetic ketoacidosis`, `DKA`, `death`, `died`, and close variants).
   If triggered and the model rated urgency below
   `Urgent_Vigilance_Escalation`, override it upward and log
   `GUARDRAIL_OVERRIDE_TRIGGERED`.
   - This is an **additive fail-safe net**, never a downgrade.
   - Document its limits: it can miss paraphrased harm and can be fooled by
     negations ("no hospitalisation") and false positives ("burn-in").
   - Basic negation handling is expected; perfect coverage is not.

4. **PII redaction (GDPR).**
   Detect and redact likely personal data (names, phone numbers, emails,
   precise dates/locations) from the display copy and audit log. Keep the
   original narrative only in the local cached demo data.

5. **Prompt-injection note.**
   Treat narratives as untrusted input. Extraction is constrained by the schema
   and HITL lock, so injected instructions cannot trigger actions. Document
   this in the README.

6. **Human-in-the-loop lock.**
   Every output ends with `status = REQUIRES_HUMAN_REVIEW`. The agent
   never submits anything.

### 6.5 `clustering.py` — similar-event clustering (stretch, included)

Group cached reports by device + failure mode using TF-IDF or simple embeddings.
Surface "this report looks like N others" in the UI. This demonstrates signal
aggregation, which is what real vigilance teams actually need.

### 6.6 `evaluate.py` — evaluation harness

Batch-run the cached set and write `data/eval_results.json` with:

- grounding pass rate,
- `clinical_harm_detected` precision/recall against a small hand-labelled set,
- urgency confusion matrix vs the submitter's `event_type`,
- count of safety-override catches,
- count of correct abstentions,
- average latency and estimated token cost per report.

The UI Evaluation tab renders these numbers; they must not be hand-typed.

---

## 7. Streamlit UI (`app.py`)

Single page, clean and demo-friendly. The app starts in **demo mode** and does
not require an API key.

1. **Mode banner:** clear demo/live indicator. Demo mode is the default and
   reads committed results; live mode is opt-in and requires an LLM key.
2. **Input selector:** dropdown of cached real reports (labelled by report key
   and device) + a button to fetch a random live record. Live fetching is
   disabled in demo mode.
3. **Run control:** a single "Run live" button in live mode, disabled in demo
   mode. Demo selections are instant because they are precomputed.
4. **Side-by-side view:**
   - Left: raw metadata (`event_type`, `brand_name`, `product_code`) and the
     unedited narrative.
   - Right:
     - Guardrail banner: green `PASSED`, amber warning with
       `SAFETY_OVERRIDE_TRIGGERED` / `INSUFFICIENT_DATA_ABSTENTION` flags, red
       `HALLUCINATION_WARNING`.
     - Structured triage card: failure mode, root cause, clinical harm,
       routing, highlighted verbatim evidence quote.
     - Live recall result with match confidence.
     - Similar-event count.
     - QA handover summary plus expandable raw JSON / audit log.
5. **Analytics tab:** aggregates all loaded reports by failure mode, root
   cause, owner, urgency, guardrail status, clinical-harm rate, and an
   urgency × owner crosstab. Guardrail status uses a mutually exclusive primary
   status (a report with several flags is counted once), and a separate stat
   counts any report carrying a safety-override flag. It works in both demo and
   live mode.
6. **Evaluation tab:** benchmark table and metrics from `eval_results.json`.
7. **Session rate limiting:** cap live LLM calls per session (e.g. `max_runs =
   15` in `st.session_state`) to protect API credits during demos.

### Demo results builder

`build_demo_results.py` runs the full pipeline over `data/sample_events.json`
and writes `data/demo_results.json` (commit this file). It retries transient
provider errors and is the only script that needs an LLM key at build time.
This keeps the hosted demo deterministic and free to run.

### Hosting

- `.streamlit/config.toml` is committed with theme and headless settings.
- `.streamlit/secrets.toml` is ignored; the key is provided via Streamlit
  Community Cloud secrets as `GEMINI_API_KEY`.
- Intended live URL: `https://maude-triage-agent.streamlit.app/` (deployment
  is a later firstmate/captain step; the README documents it).

### Deliverable note

- No video deliverable.

---

## 8. Repository structure

```
├── app.py                  # Streamlit UI, demo/live mode, tabs
├── pipeline.py             # shared triage orchestration + serialization
├── analytics.py            # deterministic analytics aggregation
├── build_demo_results.py   # precompute data/demo_results.json
├── data_loader.py          # openFDA MAUDE client & sample caching
├── tools.py                # openFDA Device Recall lookup
├── agent.py                # Pydantic schemas, LLM extraction, provider adapter
├── guardrails.py           # grounding, abstention, safety override, PII
├── clustering.py           # similar-event clustering
├── evaluate.py             # batch evaluation -> data/eval_results.json
├── data/
│   ├── sample_events.json  # 19 cached real MAUDE records
│   ├── demo_results.json   # precomputed full pipeline output
│   ├── hand_labels.json    # hand-labelled harm set
│   └── eval_results.json   # generated benchmark results
├── tests/
│   ├── conftest.py         # shared fixtures
│   ├── test_guardrails.py  # deterministic unit tests
│   ├── test_tools.py       # mocked HTTP tests
│   ├── test_analytics.py   # analytics aggregation tests
│   └── test_demo_artifacts.py  # generated demo/eval artifact checks
├── .streamlit/
│   └── config.toml         # committed theme / server settings
├── requirements.txt
├── .env.example            # GEMINI_API_KEY, OPENFDA_API_KEY
└── README.md               # architecture, ROI, Responsible AI
```

---

## 9. Definition of done

- `streamlit run app.py` launches cleanly **with no API key** in demo mode.
- With a key configured, "Run live" processes the selected report live and the
  live-fetch control works.
- Every classification has a verified verbatim quote.
- At least 2 cached cases trigger the deterministic safety override.
- At least 1 cached case triggers abstention.
- The recall tool returns honest results, including "no match", with no
  invented classification.
- `pytest` passes; guardrail and analytics logic are covered by unit tests.
- `evaluate.py` produces `eval_results.json`, and the Evaluation tab shows its
  metrics.
- The Analytics tab aggregates demo and live runs by failure mode, owner,
  urgency, guardrail status, and clinical-harm rate, with guardrail status
  counted as a mutually exclusive primary status plus a separate any-flag
  safety-override count.
- `data/demo_results.json` is committed and regenerable with
  `build_demo_results.py`.
- `.streamlit/config.toml` is committed, secrets are ignored, and the README
  documents the intended Streamlit Community Cloud URL.
- The README explains, in plain language: the problem, the architecture, why an
  LLM is needed, how the guardrails reduce regulatory risk, the Irish/UK
  mapping, the GDPR/PII handling, and the EU AI Act / "not a medical device"
  disclaimer.
- The app is demo-ready: coherent layout, no crashes, sensible empty states.
- No video is produced; the README is the narrative deliverable.

---

## 10. Responsible AI and compliance framing

**Framing decision (captain-approved):** lead with the device-failure triage
workflow, grounded in the medtech regulatory domain — "A grounded in C". The
README hero, the app's first screen, and the demo narrative lead with the triage
workflow (device failure → root cause → owning team → recall cross-reference →
similar events → urgency/harm → human handover), with responsible-AI safety as
the supporting trust pillar (guardrails, abstention, PII redaction, human
handover), and MAUDE, recall cross-referencing, and the HPRA/MHRA/EUDAMED mapping
as the real-world setting that makes those safety choices matter.

- **Decision support, not a medical device.** The tool does not diagnose or
  treat; it drafts a triage summary for a qualified human.
- **Human-in-the-loop.** Every output is `REQUIRES_HUMAN_REVIEW`.
- **Auditable.** Every run keeps the source, the model output, the guardrail
  decisions, and the final status.
- **GDPR-aware.** PII is redacted in display and logs; demo data is local.
- **EU AI Act-aware.** The README notes that clinical decision support is
  high-risk and explains why HITL, logging, and deterministic safeguards are
  the right posture for this domain.

---

## 11. Build phases

1. **Core logic (no UI):** `data_loader.py`, `agent.py`, `guardrails.py`,
   `tests/`, and the cached sample. Prove the pipeline and guardrails work on
   the edge cases.
2. **Tools and UI:** `tools.py`, `clustering.py`, `pipeline.py`, `app.py`. Make
   it demoable.
3. **Evaluation and analytics:** `evaluate.py`, `eval_results.json`,
   `analytics.py`, Analytics and Evaluation tabs.
4. **Demo and hosting polish:** `build_demo_results.py`, committed
   `data/demo_results.json`, demo/live mode, `.streamlit/config.toml`, README,
   architecture diagram, ROI section, Responsible AI section, hosting notes.

Each phase should leave the repo runnable.

---

## 12. Glossary (for a non-specialist reader)

- **MAUDE:** FDA's public database of medical device adverse-event reports.
- **MDR:** Medical Device Report; one incident report.
- **Post-market surveillance:** watching for problems after a device is sold.
- **Vigilance:** the regulated process for reporting and acting on incidents.
- **HPRA / MHRA:** the Irish / UK medical-device regulators.
- **Class I/II/III recall:** FDA severity bands (I is most serious).
- **Grounding:** requiring the model's claim to be supported by an exact quote.
- **Abstention:** the model saying "not enough information" instead of guessing.
- **HITL:** human-in-the-loop; a person approves before anything is submitted.
- **Structured output:** forcing the model to return data in a fixed schema.

---

## Addendum: grounded model risk signals (layer on the safety override)

A fixed keyword list cannot enumerate every high-risk phrasing, so the safety
override has a second, model-assisted layer that stays fully auditable:

- **Model proposes, deterministic check decides.** `Extraction` gains
  `risk_signals: list[str]`: zero or more EXACT verbatim substrings copied from
  the narrative that each indicate potential patient harm or a serious safety
  risk. `guardrails.py` verifies every entry against the narrative with the same
  case-insensitive, whitespace-normalised comparison used for `evidence_quote`.
  The model is instructed to list only genuine harm phrases and never denials.
- **Additive only.** Any verbatim-grounded signal sets urgency to
  `Urgent_Vigilance_Escalation`, adds `SAFETY_OVERRIDE_TRIGGERED`, and records the
  signals in the audit log. It can never lower urgency. Model signals are not run
  through a negation filter: a fragile filter here suppresses real harm such as
  "no pulse was detected", so a verbatim-grounded proposal always escalates.
- **Ungrounded signals are flagged, not trusted.** A proposed signal that is not
  found verbatim is flagged `UNGROUNDED_RISK_SIGNAL` and logged, but must not
  escalate.
- **Deterministic keyword floor remains.** `HIGH_RISK_TERMS` is expanded with
  phrases such as "sent to hospital", "taken to the emergency room", "hospital
  visit", "fracture", "broken arm/leg/wrist/hip", "surgery", "intensive care",
  "ICU", "life support", "amputation", "anaphylaxis", "stroke", "cardiac arrest",
  "respiratory arrest", "hemorrhage"/"haemorrhage", "transfusion", and "permanent
  injury". Specific phrases are preferred over a bare "broken" to avoid device
  false positives, and the floor keeps its own negation and `burn-in` handling as
  an independent backstop.
- **Fail-safe negation semantics.** The model-signal layer treats every
  verbatim-grounded proposal as genuine, so a proposed denial can over-escalate and
  a specific finding expressed as an absence (such as "no pulse was detected")
  still escalates; this rare false alarm is accepted because a human always reviews
  the handover and a missed harm is worse. The keyword floor keeps the simpler
  same-clause negation: it suppresses a listed term that is directly negated (such
  as "no fracture") and can still miss a genuine finding hidden in a comma list.
  The model-signal layer therefore prefers over-escalation over missing harm.
- **Tests and data.** Guardrail tests cover grounded escalation, ungrounded
  flagging, the real "SENT TO HOSPITAL ... BROKEN ARM" injury case, the fatal
  "NO PULSE WAS DETECTED" and "no fever but developed a severe infection" cases,
  the fail-safe escalation of a proposed denial, and the keyword-floor negation
  cases. `data/demo_results.json` and `data/eval_results.json` are regenerated with
  the new schema.

---

## Addendum: triage-workflow framing, walkthrough, and evaluation extensions

- The README and the app's first screen lead with the device-failure triage
  workflow (failure -> root cause -> owning team -> recall cross-reference ->
  similar events -> urgency/harm -> human handover). Responsible-AI safety is the
  supporting pillar.
- A 60-second walkthrough uses real cached reports for five scenarios: a routine
  malfunction routed to QA_Engineering, a reportable no-injury malfunction routed
  to Regulatory_Vigilance, a mislabelled Malfunction with harm escalated, an
  abstention, and a recall match.
- The system prompt routes a no-injury malfunction that could cause death or
  serious injury on recurrence to Regulatory_Vigilance as a reportability concern.
- `data/hand_labels.json` gains illustrative `root_cause_category` and `routed_to`
  for all 19 cached reports plus `recall_match_expected`; `evaluate.py` and the
  Evaluation tab render root-cause accuracy, routing accuracy, and recall-match
  accuracy alongside the existing metrics.
- This framing and evaluation extension leaves the guardrail design unchanged.
