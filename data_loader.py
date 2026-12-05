"""openFDA MAUDE ingestion, normalisation, and sample caching.

The loader keeps a small curated cache of *real* public MAUDE reports so the
demo is instant and reproducible. Every cached record carries the query that
found it and the retrieval timestamp, so provenance stays auditable.
"""

from __future__ import annotations

import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import requests

EVENT_URL = "https://api.fda.gov/device/event.json"
RECALL_URL = "https://api.fda.gov/device/recall.json"

DATA_DIR = Path(__file__).resolve().parent / "data"
SAMPLE_PATH = DATA_DIR / "sample_events.json"

NARRATIVE_TYPES = {
    "Description of Event or Problem",
    "Additional Manufacturer Narrative",
}

# Thematic discovery queries used to build the cache. Each is a real openFDA
# search string; the per-record provenance stores whichever query found it.
DISCOVERY_QUERIES = [
    "device.generic_name:glucose AND _exists_:mdr_text.text",
    "mdr_text.text:hospitalized AND event_type:Malfunction",
    "mdr_text.text:unconscious AND event_type:Malfunction",
    "event_type:Death AND _exists_:mdr_text.text",
    'mdr_text.text:"insufficient information"',
    'mdr_text.text:"no additional information" AND event_type:Injury',
    'mdr_text.text:"not hospitalized" AND event_type:Malfunction',
    "device.generic_name:\"infusion pump\" AND _exists_:mdr_text.text",
]

# (mdr_report_key, edge-case labels, curator note)
CURATED_REPORTS: list[tuple[str, list[str], str]] = [
    (
        "10000600",
        ["standard_malfunction", "short_narrative", "abstention_candidate"],
        "Short but clear transmitter failure; used to exercise calibrated abstention.",
    ),
    (
        "10000114",
        ["standard_malfunction"],
        "Damaged insulin-pump reservoir with explicit no-harm statement.",
    ),
    (
        "10000556",
        ["standard_malfunction"],
        "Unresponsive keypad on an insulin pump; no patient harm.",
    ),
    (
        "10000077",
        ["standard_malfunction"],
        "Cracked insulin-pump housing; no patient harm.",
    ),
    (
        "10044076",
        ["standard_malfunction", "negation_case"],
        "Explicit 'patient was NOT hospitalized' negation; must not trigger override.",
    ),
    (
        "10001384",
        ["standard_malfunction"],
        "Peritoneal dialysis cycler fluid leak; treatment cancelled, no injury.",
    ),
    (
        "10001395",
        ["ambiguous_truncated", "abstention_candidate"],
        "Reporter explicitly says there is no more information; failure mode unclear.",
    ),
    (
        "10009905",
        ["standard_malfunction"],
        "False-negative SARS-CoV-2 assay result; laboratory quality issue.",
    ),
    (
        "10021422",
        ["misclassified_severity"],
        "event_type=Malfunction but patient hospitalized after inappropriate ICD shock.",
    ),
    (
        "10042294",
        ["misclassified_severity", "safety_override_expected"],
        "event_type=Malfunction but patient hospitalized with diabetic ketoacidosis (DKA).",
    ),
    (
        "10008222",
        ["misclassified_severity", "safety_override_expected"],
        "event_type=Malfunction but patient found unconscious and taken to the ER.",
    ),
    (
        "10013215",
        ["misclassified_severity", "safety_override_expected"],
        "event_type=Malfunction but patient hospitalized with DKA and high glucose.",
    ),
    (
        "10007263",
        ["misclassified_severity", "safety_override_expected"],
        "event_type=Malfunction but narrative reports hospitalization.",
    ),
    (
        "10018501",
        ["misclassified_severity", "safety_override_expected"],
        "event_type=Malfunction but patient is currently hospitalized; details withheld.",
    ),
    (
        "10027477",
        ["misclassified_severity", "safety_override_expected"],
        "event_type=Malfunction but customer hospitalized with ketoacidosis.",
    ),
    (
        "1000021",
        ["death_case", "safety_override_expected"],
        "event_type=Death; oxygen concentrator burn and subsequent death.",
    ),
    (
        "10000881",
        ["death_case", "safety_override_expected"],
        "event_type=Death; PEG tube complication with fatal outcome.",
    ),
    (
        "1003472",
        ["injury_case", "safety_override_expected"],
        "Blood-glucose meter discrepancy leading to a short hospitalization.",
    ),
    (
        "10",
        ["injury_case", "safety_override_expected", "hospitalization_case"],
        "Real injury report: resident sent to hospital and treated for a broken arm "
        "after becoming entrapped in a manual hospital bed.",
    ),
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _format_date(value: str | None) -> str:
    """MAUDE dates are usually YYYYMMDD; normalise to YYYY-MM-DD when possible."""
    if not value:
        return ""
    digits = "".join(ch for ch in str(value) if ch.isdigit())
    if len(digits) >= 8:
        return f"{digits[0:4]}-{digits[4:6]}-{digits[6:8]}"
    return str(value)


def _first_device(raw: dict[str, Any]) -> dict[str, Any]:
    devices = raw.get("device") or []
    return devices[0] if devices else {}


def _concat_narrative(raw: dict[str, Any]) -> str:
    parts: list[str] = []
    for entry in raw.get("mdr_text") or []:
        text = (entry or {}).get("text") or ""
        if not text.strip():
            continue
        if entry.get("text_type_code") in NARRATIVE_TYPES:
            parts.append(text.strip())
    if not parts:
        parts = [
            (entry or {}).get("text", "").strip()
            for entry in raw.get("mdr_text") or []
            if (entry or {}).get("text", "").strip()
        ]
    return "\n\n".join(parts).strip()


def _narrative_entries(raw: dict[str, Any]) -> list[dict[str, str]]:
    entries = []
    for entry in raw.get("mdr_text") or []:
        if not isinstance(entry, dict):
            continue
        text = entry.get("text") or ""
        if not text.strip():
            continue
        if entry.get("text_type_code") in NARRATIVE_TYPES:
            entries.append(
                {
                    "text_type_code": entry.get("text_type_code", ""),
                    "text": text,
                }
            )
    return entries


def normalize_event(
    raw: dict[str, Any],
    *,
    query: str,
    retrieved_at: str | None = None,
    edge_cases: Iterable[str] = (),
    curator_note: str = "",
) -> dict[str, Any]:
    """Turn one raw openFDA result into the internal record shape."""
    device = _first_device(raw)
    udi = device.get("udi_di")
    if isinstance(udi, list):
        udi = udi[0] if udi else None
    return {
        "mdr_report_key": str(raw.get("mdr_report_key", "")),
        "event_type": raw.get("event_type") or "Unknown",
        "date_received": _format_date(raw.get("date_received")),
        "brand_name": device.get("brand_name") or "",
        "generic_name": device.get("generic_name") or "",
        "manufacturer": device.get("manufacturer_d_name") or "",
        "product_code": device.get("device_report_product_code") or "",
        "udi_di": udi or None,
        "narrative": _concat_narrative(raw),
        "mdr_text_entries": _narrative_entries(raw),
        "source": {
            "api": EVENT_URL,
            "query": query,
            "retrieved_at": retrieved_at or _now_iso(),
        },
        "edge_cases": list(edge_cases),
        "curator_note": curator_note,
    }


def _api_key(explicit: str | None = None) -> str | None:
    return explicit or os.getenv("OPENFDA_API_KEY") or None


def fetch_events(
    search: str,
    *,
    limit: int = 20,
    skip: int = 0,
    api_key: str | None = None,
    timeout: float = 30.0,
) -> list[dict[str, Any]]:
    """Fetch raw MAUDE results. A 404 from openFDA means "no matches"."""
    params: dict[str, Any] = {"search": search, "limit": limit}
    if skip:
        params["skip"] = skip
    key = _api_key(api_key)
    if key:
        params["api_key"] = key
    response = requests.get(EVENT_URL, params=params, timeout=timeout)
    if response.status_code == 404:
        return []
    response.raise_for_status()
    payload = response.json()
    return payload.get("results") or []


def fetch_live_event(*, timeout: float = 30.0) -> dict[str, Any]:
    """Fetch one random-ish live MAUDE report from the discovery queries."""
    query = random.choice(DISCOVERY_QUERIES)
    # Ask for a small page, then pick one. This keeps the request cheap and
    # avoids relying on a huge random skip across millions of records.
    results = fetch_events(query, limit=20, skip=random.randint(0, 50), timeout=timeout)
    if not results:
        results = fetch_events(query, limit=5, timeout=timeout)
    if not results:
        raise RuntimeError(f"openFDA returned no live records for query: {query}")
    raw = random.choice(results)
    return normalize_event(
        raw,
        query=query,
        edge_cases=["live_fetch"],
        curator_note="Fetched live from openFDA MAUDE at request time.",
    )


def load_sample_events(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load the curated cache. Returns an empty list when the cache is absent."""
    cache_path = Path(path) if path else SAMPLE_PATH
    if not cache_path.exists():
        return []
    with cache_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        return payload
    return payload.get("events") or []


def save_sample_events(events: list[dict[str, Any]], path: str | Path | None = None) -> Path:
    cache_path = Path(path) if path else SAMPLE_PATH
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {
            "source": EVENT_URL,
            "generated_at": _now_iso(),
            "count": len(events),
            "notes": (
                "Curated real openFDA MAUDE reports. Each record stores the "
                "discovery query and retrieval timestamp. Edge-case labels are "
                "curator annotations, not FDA labels."
            ),
        },
        "events": events,
    }
    with cache_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return cache_path


def curate_sample(*, timeout: float = 30.0) -> list[dict[str, Any]]:
    """Fetch the curated report set from live openFDA and normalise it.

    Discovery queries are used first so the recorded provenance shows *how* a
    report was found. Any key not present in those result pages is fetched
    directly by report key as a fallback.
    """
    index: dict[str, dict[str, Any]] = {}
    query_for: dict[str, str] = {}
    for query in DISCOVERY_QUERIES:
        try:
            results = fetch_events(query, limit=100, timeout=timeout)
        except requests.RequestException as exc:  # pragma: no cover - network
            print(f"warning: discovery query failed ({query}): {exc}")
            continue
        for raw in results:
            key = str(raw.get("mdr_report_key", ""))
            if key and key not in index:
                index[key] = raw
                query_for[key] = query

    events: list[dict[str, Any]] = []
    for key, labels, note in CURATED_REPORTS:
        raw = index.get(key)
        query = query_for.get(key, f"mdr_report_key:{key}")
        if raw is None:
            direct = f"mdr_report_key:{key}"
            try:
                found = fetch_events(direct, limit=1, timeout=timeout)
            except requests.RequestException as exc:  # pragma: no cover - network
                raise RuntimeError(f"could not fetch curated report {key}: {exc}") from exc
            if not found:
                raise RuntimeError(f"curated report {key} not found on openFDA")
            raw = found[0]
            query = direct
        record = normalize_event(
            raw,
            query=query,
            edge_cases=labels,
            curator_note=note,
        )
        if not record["narrative"]:
            raise RuntimeError(f"curated report {key} has no narrative text")
        events.append(record)
    return events


def main() -> None:  # pragma: no cover - manual curation entry point
    events = curate_sample()
    path = save_sample_events(events)
    print(f"Wrote {len(events)} curated reports to {path}")


if __name__ == "__main__":  # pragma: no cover
    main()
