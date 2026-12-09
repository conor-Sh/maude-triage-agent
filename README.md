# MAUDE Triage Agent

**Turn a messy medical-device adverse-event report into a reviewable triage handover.**

This portfolio prototype for a graduate AI-agent-developer role at **Uniphar
Medtech** takes one real openFDA MAUDE report and moves it through the workflow a
vigilance team actually needs:

**device failure → root cause → owning team → recall cross-reference → similar
events → urgency and harm → human handover.**

The hard part is not "call an LLM." It is making that handover trustworthy, so a
**responsible-AI safety layer is the supporting pillar**:

- every claim must be backed by a verbatim quote from the source narrative,
- high-risk language triggers a deterministic override even if the model misses it,
- thin reports abstain instead of guessing,
- PII is redacted before display, and
- every output is marked for human review; nothing is submitted automatically.

MAUDE, the recall cross-reference, and the HPRA/MHRA/EUDAMED setting are what make
those safety choices matter in a regulated medtech workflow.

This repository is a **demo that proves the classification ability**, not a
pretend production system. The Streamlit app serves committed precomputed results,
makes no model calls, and needs no API key. The live pipeline modules remain in the
repo as evidence behind the snapshot.

![Triage view showing source-vs-model provenance cards, a correction callout, and the safety-rule card](docs/screenshots/triage.png)

*Triage view: the **From report**, **Model**, and **Safety rule** cards separate the
submitter's record from the model's assessment and any deterministic rule change;
the correction callout names what the model changed.*

> **Decision support, not a medical device.** This tool does not diagnose, treat, or
> submit a regulatory report. A qualified human always makes the final call.

---

## The problem in plain English

Medical device companies have a legal duty to watch for problems after a device is
sold: **post-market surveillance**. Hospitals, patients, and clinicians send in
free-text incident reports. Those reports are messy. They mix hardware faults, user
errors, and patient injuries, and submitters frequently label the severity wrong.

A distributor such as Uniphar Medtech carries vigilance obligations across Ireland
and the UK. The hard part is not reading one report; it is triaging a flood of them
consistently, spotting the serious ones quickly, and keeping an auditable trail for
the quality and regulatory teams.

This demo turns one messy narrative into a clean, structured summary for a
qualified human reviewer. That person always makes the final call.

---

## What the demo shows

The first screen leads with the triage workflow, not the model call. For the
selected report it presents, in workflow order:

- A **source-vs-model comparison** tagged with explicit provenance. The source
  card (**From report**) shows the submitter's event type, brand, date received,
  manufacturer, and product code; the model card (**Model**) shows the extracted
  device, failure mode, root cause, clinical-harm judgement, urgency, and owning
  team; a third card (**Safety rule**) appears only when an override or abstention
  fires.
- A **"what the model corrected" callout** when the model's assessment disagrees
  with the submitter's event type, anchored to the verbatim evidence quote.
- A **correction badge in the report selector** for every case the deterministic
  detector finds, plus a short **notable corrections** line.
- A **verbatim evidence quote** highlighted in the source narrative, so a reviewer
  can check the claim against the source.
- A **compact device-recall cross-reference** with honest match confidence and an
  explicit no-match path.
- A **"similar cached events"** count from the TF-IDF clustering.
- A **copy-ready triage handover summary** and an expandable raw JSON / audit log.
- A **plain-language safety banner** as the supporting safety pillar: it names the
  matched phrases, says when the model already rated the case urgent, or says the
  report is too thin to classify. Raw flags stay in the collapsed audit log.
- A **short reviewer checklist** derived from the classification fields: check the
  quote, confirm harm, verify the recall match, route to the owning team.
- An **Analytics tab** aggregating failure mode, owner, urgency, guardrail status,
  and clinical-harm rate. Guardrail status is a mutually exclusive *primary*
  status, so a report carrying several flags is counted once; the tab also shows
  the count of *any* safety-override flag, which can be higher.
- An **Evaluation tab** that renders generated benchmark metrics, never hand-typed
  ones.

The app always serves the **committed precomputed results** in
`data/demo_results.json`, so it works with no API key and no quota. The triage view
fits one laptop screen: the provenance comparison and correction callout sit at the
top, then highlighted narrative on the left and evidence, review checklist, and
recall cross-reference on the right.

![Analytics view](docs/screenshots/analytics.png)

---

## 60-second walkthrough

Open the app (no key needed). It opens on report `10021422`, a correction case,
and the report selector adds a **Correction** badge to every case the deterministic
detector finds. These real cached reports exercise the workflow and safety layer:

1. **Correction: `Malfunction` → harm, `Urgent`, `Clinical_Safety`.** Report
   `10021422` is filed by the submitter as `event_type=Malfunction`. The source card
   shows that label; the model card shows the extracted device, failure mode, root
   cause, harm, urgency, and owning team. Because the model finds a hospitalisation
   from inappropriate ICD shock delivery, the **Correction** callout says so and is
   anchored to the verbatim evidence quote. The deterministic safety override also
   fires on the hospitalisation term; the model already rated the case `Urgent` and
   routed it to `Clinical_Safety`, so the override confirms rather than changes it.
2. **Second correction: handling error, not a device defect.** Report `10007263` is
   also filed as `Malfunction`, and the narrative describes a CADD-Legacy pump set
   to 4.3 instead of 4.1, a reported handling error, and a patient hospitalisation.
   The model sets `root_cause_category=User_Setup_Error`, finds clinical harm,
   escalates to `Urgent_Vigilance_Escalation`, and routes to `Clinical_Safety` -
   another **Correction** marked in the selector.
3. **Routine malfunction → `QA_Engineering`, no clinical harm.** Report `10044076`
   (vascular closure sealant fails to deploy) routes to `QA_Engineering` at
   `Routine_Log`; clinical harm is false and no safety override fires. The model
   does correct the root cause from a device defect to `User_Setup_Error`, so this
   is also a correction case, but not a severity escalation.
4. **Reportable malfunction, no injury → `Regulatory_Vigilance`.** Report `10000556`
   (insulin-pump keypad unresponsive). No patient harm is reported, but loss of
   insulin delivery could cause serious harm if it recurred, so the model routes it
   to `Regulatory_Vigilance` as a reportability concern (`QA_Investigation`). The
   system prompt tells the model that a no-injury malfunction which could cause
   death or serious injury on recurrence is a vigilance concern.
5. **Abstention.** Report `10000600` is a very short transmitter narrative. The
   guardrail abstains, forces `root_cause_category=INSUFFICIENT_DATA`, flags
   `INSUFFICIENT_DATA_ABSTENTION`, and asks for hospital follow-up instead of
   guessing. The safety-rule card explains the abstention; no correction callout
   appears because the model does not contradict the source label.
6. **Recall cross-reference.** Report `10013215` matches a real openFDA device
   recall at `high` confidence through its UDI-DI. The recall panel shows the
   reason, status, and date, and never invents a Class I/II/III classification
   because the device endpoint has none.

Every screen ends with a plain demo status: a person should review the output
before any action, and nothing is submitted.

---

## Architecture

```mermaid
flowchart LR
    A[openFDA MAUDE<br/>device/event.json] --> B[data_loader.py<br/>normalise + cache]
    B --> C[agent.py<br/>Gemini structured extraction]
    C --> D[guardrails.py<br/>deterministic checks]
    D --> E[tools.py<br/>device recall lookup]
    D --> F[clustering.py<br/>TF-IDF similar events]
    D --> G[audit log]
    E --> H[app.py<br/>Streamlit HITL handover]
    F --> H
    G --> H
    B --> H
    I[evaluate.py] --> J[data/eval_results.json]
    J --> H
```

Pipeline:

1. **`data_loader.py`** fetches real MAUDE reports, concatenates the relevant
   `mdr_text` entries, normalises the record, and caches a curated sample with
   per-record query and retrieval provenance.
2. **`agent.py`** sends one report to Google Gemini through a thin adapter and
   validates the response with a strict Pydantic schema.
3. **`guardrails.py`** runs deterministic checks after extraction: grounding,
   calibrated abstention, additive safety override, PII redaction, prompt-injection
   detection, and the HITL lock.
4. **`tools.py`** checks the openFDA device recall endpoint by UDI-DI, then product
   code, then brand name.
5. **`clustering.py`** groups similar cached reports with TF-IDF cosine similarity
   and shared product codes.
6. **`app.py`** presents the compact side-by-side demo review surface, using
   **`corrections.py`** to compare the source event type with the model's
   assessment and mark correction cases.
7. **`evaluate.py`** batch-runs the cached set and writes generated metrics.

Only one LLM provider is implemented: **Google Gemini**. The adapter is deliberately
thin and the app does not claim provider-agnostic structured-output support.

---

## Why an LLM is needed

A rules engine can find "hospitalized" or "DKA," but it cannot reliably turn a
1,000-word, inconsistent narrative into a concise failure mode, a root-cause
category, a clinical-harm judgement, and a routing decision. That requires language
understanding.

The LLM is used only for the part it is good at: **structured reading**. It is not
trusted to decide whether a case is reportable, and it is never allowed to submit
anything. The deterministic layer checks its work and can override it upward.

---

## Structured extraction schema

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
    evidence_quote: str          # exact verbatim substring of the narrative
    risk_signals: list[str]      # verbatim harm/risk substrings; may be empty
    reasoning_trace: str         # two plain-English sentences
```

The model is told that the narrative is untrusted data. The response is constrained
to this schema, then validated with Pydantic.

Routing treats a no-injury malfunction that could cause death or serious injury on
recurrence as a `Regulatory_Vigilance` reportability concern, so a serious-risk
device failure is not lost just because no one was hurt this time.

---

## Deterministic guardrails

These run **after** extraction and **before** any result is presented.

### 1. Verbatim grounding (anti-hallucination)

`evidence_quote` must appear in the source narrative under a case-insensitive,
whitespace-normalised comparison. If it does not, the result gets
`HALLUCINATION_WARNING` and human review is mandatory. The pipeline also makes one
corrective re-extraction attempt before giving up; the evaluation records whether
the retry was used and whether it succeeded.

### 2. Calibrated abstention

The agent must be able to say "not enough information." Abstention combines:

- narrative length and word count,
- missing device or failure-mode fields,
- strong truncation markers such as "no additional information" or
  "insufficient information",
- weak markers such as "unknown" or "not provided," and
- whether the model already selected `INSUFFICIENT_DATA`.

When the calibrated score crosses the threshold, the result is forced to
`root_cause_category = INSUFFICIENT_DATA`, routed to `Regulatory_Vigilance`, and
given the follow-up action `REQUEST_HOSPITAL_FOLLOWUP`.

### 3. Additive fail-safe safety override (layered)

A fixed keyword list cannot enumerate every way a narrative can describe harm, so
the safety override is deliberately layered. The model may *propose* risk, but a
deterministic check always *decides*:

- **Model proposes grounded signals.** The extraction schema includes
  `risk_signals: list[str]`: zero or more exact verbatim substrings copied from the
  narrative that each indicate potential patient harm or a serious safety risk
  (injury, hospitalisation, emergency care, death, severe deterioration, implant
  failure with harm, and similar). The model is told not to paraphrase.
- **Deterministic verification decides.** Every proposed signal is checked against
  the narrative with the same case-insensitive, whitespace-normalised comparison
  used for `evidence_quote`. Any verbatim-grounded signal escalates. This is a
  deliberate fail-safe: the model is instructed to propose only genuine harm
  phrases, and model signals are not run through a negation filter because that
  filter can suppress real harm such as "no pulse was detected".
- **The override is additive only.** A grounded signal raises urgency to
  `Urgent_Vigilance_Escalation`, adds `SAFETY_OVERRIDE_TRIGGERED`, and records the
  signals in the audit log. It can never lower urgency. Ungrounded signals do not
  escalate; they are flagged `UNGROUNDED_RISK_SIGNAL` and logged. The keyword floor
  described below still filters negation and `burn-in` false positives independently.
- **A keyword floor runs in parallel.** Independently of the model, the guardrail
  scans `event_type` and the raw text for high-risk terms: hospitalized/
  hospitalised, hospitalisation, sent/taken to hospital, hospital visit, emergency
  room, ER visit, unconscious, seizure, burn, severe hypoglycemia, diabetic
  ketoacidosis, DKA, death, died, fracture, broken bone/arm/leg/wrist/hip/etc.,
  surgery, intensive care, ICU, life support, amputation, anaphylaxis, stroke,
  cardiac arrest, respiratory arrest, hemorrhage/haemorrhage, transfusion,
  permanent injury, and close variants such as life-threatening and disability.

Specific phrases are used instead of a bare "broken" so that device wording such
as "broken reservoir tube" does not create a false positive. Basic negation
handling recognises phrases such as "patient was not hospitalized," and `burn-in`
is filtered as a known false positive.

**Documented limits and fail-safe trade-off.** Both layers can miss harms described
in unusual phrasing. The keyword floor keeps a deliberately simple negation window
that can suppress a genuine finding hidden in a comma list, and it can still produce
false positives (for example a hospitalisation the narrative explicitly attributes to
an unrelated cause). The model-signal layer avoids that negation trap by treating
every verbatim-grounded proposal as genuine, so a proposed denial can over-escalate;
this rare false alarm is accepted because a human always reviews the handover and a
missed harm is worse. In both layers the wording prefers over-escalation over
missing harm, so expect some false alarms. The model-proposed signals are only
trustworthy because they are verified verbatim, and the list is not a substitute for
clinical judgement. That is why the result is a handover, not a decision.

### 4. PII / GDPR redaction

Display copy and audit logs are redacted for likely emails, phone numbers, SSNs,
precise dates, and titled names. The original narrative stays only in the local
cached demo data. Detection is pattern-based, not full named-entity recognition, so
the README and UI are explicit about that limitation.

### 5. Prompt-injection awareness

Narratives are untrusted input. The extraction prompt says so, the response is
schema-constrained, and the HITL lock prevents injected text from triggering an
action. Instruction-like patterns are flagged as `PROMPT_INJECTION_SUSPECTED` for
the reviewer.

### 6. Human-in-the-loop lock

Every output ends with `status = REQUIRES_HUMAN_REVIEW`. The agent never submits
anything; the status is a plain statement that a person must review the result.

---

## Recall cross-reference

`tools.py` queries `https://api.fda.gov/device/recall.json`.

Match priority:

1. `udi_di` via the recall `code_info` field — **high** confidence,
2. `product_code` — **medium** confidence,
3. `brand_name` via `product_description` — **low** confidence.

The tool returns `recall_found`, `recall_count`, `most_recent_recall_reason`,
`recall_status`, `most_recent_recall_date`, and `match_confidence`, plus the
matching basis.

**Important correction:** the device recall endpoint does **not** expose the
Class I/II/III `classification` field that exists on the drug recall endpoint. This
prototype never invents one. It reports status, reason, and date instead, and the
no-match path is explicit: "no matching recall found," not "safe."

---

## Similar-event clustering

`clustering.py` uses a dependency-free TF-IDF + cosine-similarity implementation
over device metadata and narrative text. Reports sharing a product code are always
treated as related; otherwise narrative similarity above a threshold counts. The UI
shows the count of similar cached reports and a small table of the matches.

This is a demonstration of signal aggregation: real vigilance teams care about
patterns, not only single reports.

---

## Evaluation

`evaluate.py` batch-runs the cached set and writes `data/eval_results.json`. The
Streamlit Evaluation tab reads that file directly.

The hand-labelled set in `data/hand_labels.json` is deliberately small and was
created by the prototype author for demonstration. It is **not** a
clinician-validated benchmark.

Latest generated run (19 cached reports, Gemini):

| Metric | Result |
|---|---|
| Grounding pass rate | 100% |
| Clinical-harm precision | 85.7% |
| Clinical-harm recall | 100% |
| Root-cause accuracy | 63.2% |
| Routing accuracy | 89.5% |
| Recall-match accuracy | 68.4% |
| Safety overrides (net fired) | 14 |
| Safety-override cases caught | 10 / 10 expected |
| Urgency actually raised by override | 1 |
| Reports with a grounded model risk signal | 14 (28 signals) |
| Ungrounded model risk signals | 0 |
| Correct abstentions | 2 |
| Grounding failures | 0 |
| Average latency | ~2.0 s |
| Estimated token cost | ~$0.0048 |

Root-cause accuracy compares the post-guardrail `root_cause_category` to the
illustrative hand labels, routing accuracy does the same for `routed_to`, and
recall-match accuracy compares whether the tool found a recall to whether a
relevant recall plausibly exists for that report. The labels are the author's
judgement for demonstration, not a clinician- or regulator-validated ground truth.
Abstention deliberately trades root-cause precision for safety, so a thin report
can miss its root-cause label while still being correct to abstain; routing is
similarly conservative, and the model sometimes over-escalates device failures that
could interrupt therapy.

The override fires when the keyword floor matches high-risk terms or a
verbatim-grounded model risk signal is present, even if the model already rated the
case urgent; in that case the audit log records that urgency was already at the
maximum and was not changed. The "urgency actually raised" metric counts the subset
where the override changed the recommendation. "Safety overrides (net
fired)" counts every report carrying the override flag, including reports that also
carry an abstention or hallucination flag; the Analytics tab's "Safety override
(primary status)" card applies the mutually exclusive precedence and can therefore
be lower.

Cost is an estimate using configurable per-million-token rates, not a provider
invoice. The evaluation also records an urgency-vs-`event_type` confusion table and
per-report rows.

![Evaluation view](docs/screenshots/evaluation.png)

---

## Why US MAUDE for an Irish distributor?

MAUDE is **US FDA** data. Uniphar Medtech operates in **Ireland** and the **UK**,
where post-market vigilance is governed by:

- **Ireland:** HPRA (Health Products Regulatory Authority), under EU MDR 2017/745.
- **UK:** MHRA, under UK MDR 2002 (as amended).
- **EU:** EUDAMED and the manufacturer's vigilance reporting obligations.

This prototype deliberately uses US MAUDE as a **real, public, high-quality proxy**
because equivalent Irish/UK incident narratives are not openly downloadable.

The pipeline is data-source-agnostic, and the structured fields map cleanly to EU
vigilance concepts:

| MAUDE field / concept | EU vigilance mapping |
|---|---|
| `device[].brand_name`, `generic_name`, `udi_di` | Device identification, Basic UDI-DI / UDI-DI |
| `device[].manufacturer_d_name` | Manufacturer / authorised representative context |
| `event_type` (`Malfunction`, `Injury`, `Death`, `Other`) | Initial seriousness / outcome signal |
| `mdr_text[].text` narrative | Incident description and clinical context |
| Recall cross-reference | Field safety corrective action / vigilance action context |
| `recommended_urgency`, `routed_to` | Triage to QA, regulatory vigilance, or clinical safety |
| `evidence_quote`, audit log | Traceability for a vigilance file |

A production version would ingest HPRA/MHRA/EUDAMED and internal
complaint/ERP data. The guardrails and the human-in-the-loop model are the parts
that transfer, and they are the hard part. Using MAUDE openly and honestly is
evidence of domain maturity, not a claim that US and EU reporting rules are
identical.

---

## GDPR / PII handling

- The demo cache contains real public MAUDE reports, which are already partially
  de-identified by FDA (`(B)(6)` placeholders and similar).
- Display copy and audit logs pass through deterministic PII redaction for emails,
  phone numbers, SSNs, precise dates, and titled names.
- The original narrative remains only in the local cached demo data; nothing is sent
  anywhere except the LLM provider for extraction.
- No database, auth, or production deployment is included. This is a prototype.
- Redaction is pattern-based and can miss names or contextual identifiers. A
  production system would need a reviewed DLP/PII pipeline and a data-processing
  agreement with the LLM provider.

---

## Responsible AI and EU AI Act framing

- **Decision support, not a medical device.** The tool does not diagnose or treat.
  It drafts a triage summary for a qualified human.
- **Human-in-the-loop.** Every output is `REQUIRES_HUMAN_REVIEW`; nothing is
  submitted.
- **Auditable.** Every run keeps the source, the model output, the guardrail
  decisions, and the final status.
- **Fail-safe by design.** The safety override is layered: the model may propose
  risk signals, but a deterministic check verifies each one verbatim before it can
  act, and the override can only raise urgency. Ungrounded signals are flagged, not
  trusted.
- **Abstention is a feature.** The agent is allowed to say it does not have enough
  information.
- **EU AI Act-aware.** Clinical decision support is high-risk. Human oversight,
  logging, deterministic safeguards, and a clear intended-use boundary are the right
  posture for this domain. This prototype is not certified or CE-marked.

**Disclaimer:** This is a portfolio demonstration. It is not a medical device, not a
validated regulatory tool, and not legal or clinical advice. Do not use it to make
patient-care or regulatory-submission decisions.

---

## Demo data and hosting

- **Precomputed demo:** `data/demo_results.json` contains the full pipeline
  output for the 19 cached reports. It is generated by `build_demo_results.py`
  and committed. No API key is needed, no quota is used, and the same result
  appears on every run.
- **No live-run UI.** The app never calls a model, fetches a live report, or
  enforces a session limit. The live pipeline modules stay as evidence.
- **Hosting:** `.streamlit/config.toml` is committed; `.streamlit/secrets.toml`
  is ignored. No secrets are needed to serve the demo. Intended URL:
  `https://maude-triage-agent.streamlit.app/`.

Rebuild the demo snapshot after changing prompts, guardrails, or the cached set
(this step calls the LLM and needs `GEMINI_API_KEY`):

```bash
python build_demo_results.py
```

The builder retries transient provider errors and writes the snapshot only when
all reports succeed.

---

## Quick start

Requirements: Python 3.11+ (tested on Python 3.14). The app needs no LLM key.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py
```

The app launches with no key and no network. Regenerating the snapshot
(`build_demo_results.py`) or the evaluation (`evaluate.py`) is a maintainer step
that calls the model and does need a key.

### Rebuild the cache

```bash
python data_loader.py
```

This fetches the curated real reports from openFDA and rewrites
`data/sample_events.json`. Each record stores its discovery query and retrieval
timestamp.

### Regenerate the evaluation

```bash
python evaluate.py
```

This writes `data/eval_results.json`, which the Evaluation tab renders.

### Run the tests

```bash
pytest
```

The tests cover deterministic grounding, abstention, the safety override, negation
handling, PII redaction, prompt-injection detection, the HITL lock, mocked-HTTP
recall matching, analytics aggregation, the source-vs-model correction detector,
the demo artifact contract, and the demo-only app presentation. No network or LLM
key is needed for the tests.

---

## Repository structure

```
.
├── app.py                  # Streamlit demo UI: compact triage, analytics, evaluation
├── pipeline.py             # shared triage orchestration + serialization
├── analytics.py            # deterministic analytics aggregation
├── corrections.py          # deterministic source-vs-model correction detection
├── build_demo_results.py   # precompute data/demo_results.json
├── data_loader.py          # openFDA MAUDE client, normalisation, curated cache
├── tools.py                # openFDA device recall lookup
├── agent.py                # Pydantic schema, Gemini adapter, structured extraction
├── guardrails.py           # grounding, abstention, override, PII, prompt injection
├── clustering.py           # TF-IDF similar-event clustering
├── evaluate.py             # batch evaluation -> data/eval_results.json
├── data/
│   ├── sample_events.json  # 19 cached real MAUDE records with provenance
│   ├── demo_results.json   # precomputed full pipeline output (no-key demo)
│   ├── hand_labels.json    # small hand-labelled demonstration set
│   └── eval_results.json   # generated benchmark results
├── docs/
│   └── screenshots/        # triage, analytics, evaluation views
├── tests/
│   ├── conftest.py
│   ├── test_guardrails.py
│   ├── test_tools.py
│   ├── test_analytics.py
│   ├── test_app_demo.py
│   ├── test_corrections.py
│   └── test_demo_artifacts.py
├── .streamlit/
│   └── config.toml         # committed theme / server settings
├── plan.md                 # original build plan (historical)
├── requirements.txt
├── .env.example
└── README.md
```

---

## Data provenance

The cached set contains **19 real openFDA MAUDE reports**, selected to include:

- standard hardware/consumable malfunctions,
- at least two **misclassified-severity** cases where `event_type == "Malfunction"`
  but the narrative describes injury, hospitalisation, unconsciousness, or DKA,
- a real **injury** case whose narrative says "RESIDENT WAS SENT TO HOSPITAL AND
  RECEIVED TREATMENT FOR BROKEN ARM" (MDR report key `10`),
- at least one **ambiguous/truncated** narrative,
- death cases,
- a negation case ("patient was NOT hospitalized"), and
- short-narrative abstention cases.

Each record stores:

- `source.query` — the openFDA search that found it,
- `source.retrieved_at` — the retrieval timestamp,
- `edge_cases` — curator annotations (not FDA labels),
- `curator_note` — why the record is in the demo.

openFDA data is subject to the openFDA terms of service and is not validated for
clinical decision-making. The `meta.disclaimer` from openFDA applies.

---

## Limitations and next steps

- The evaluation set is small and hand-labelled; it is a demo, not a validation.
- The safety override is a net, not a clinician. The keyword floor can miss
  paraphrased harm and can be fooled by negation scope or false positives, and the
  model-proposed signals are only useful when the model copies real narrative text;
  ungrounded signals are flagged but not acted on.
- PII detection is pattern-based; production needs a reviewed DLP pipeline.
- Only Gemini is implemented; the adapter is thin but not a provider abstraction.
- Recall matching by brand name is intentionally low confidence and can over-match.
- A production version would add authentication, a proper audit store, HPRA/MHRA/
  EUDAMED ingestion, internal complaint/ERP integration, and a validated evaluation
  protocol with clinician review.

The deliverable is this repository, the README, and the demo screenshots. No video
is included.
