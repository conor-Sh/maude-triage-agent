"""openFDA Device Recall cross-reference tool.

IMPORTANT: the device recall endpoint (``device/recall.json``) does **not**
expose the Class I/II/III ``classification`` field that exists on the drug
recall endpoint. This module therefore never invents one. It returns the recall
status, reason, and most recent date, plus an explicit match confidence.

Match priority: ``udi_di`` (high) -> ``product_code`` (medium) -> ``brand_name``
(low). Every level is tried until one returns a match; the no-match path is an
explicit, honest result.
"""

from __future__ import annotations

import os
from typing import Any, Literal

import requests

RECALL_URL = "https://api.fda.gov/device/recall.json"

MatchConfidence = Literal["high", "medium", "low"]
MatchBasis = Literal["udi_di", "product_code", "brand_name", "none"]


class RecallLookupError(RuntimeError):
    """Raised when the recall API cannot be queried."""


def _api_key() -> str | None:
    return os.getenv("OPENFDA_API_KEY") or None


def _query_recalls(search: str, *, limit: int = 100, timeout: float = 30.0) -> tuple[list[dict[str, Any]], int]:
    params: dict[str, Any] = {"search": search, "limit": limit}
    key = _api_key()
    if key:
        params["api_key"] = key
    response = requests.get(RECALL_URL, params=params, timeout=timeout)
    if response.status_code == 404:
        return [], 0
    if response.status_code >= 400:
        raise RecallLookupError(f"openFDA recall HTTP {response.status_code}: {response.text[:300]}")
    payload = response.json()
    results = payload.get("results") or []
    total = int((payload.get("meta") or {}).get("results", {}).get("total", len(results)))
    return results, total


def _most_recent(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not results:
        return None

    def sort_key(record: dict[str, Any]) -> str:
        return str(record.get("event_date_posted") or record.get("event_date_initiated") or "")

    return sorted(results, key=sort_key, reverse=True)[0]


def _empty_result(confidence: MatchConfidence = "low", basis: MatchBasis = "none") -> dict[str, Any]:
    return {
        "recall_found": False,
        "recall_count": 0,
        "most_recent_recall_reason": None,
        "recall_status": None,
        "most_recent_recall_date": None,
        "match_confidence": confidence,
        "match_basis": basis,
        "note": (
            "No matching device recall was found. The device recall endpoint has no "
            "Class I/II/III classification field, so none is reported."
        ),
    }


def _result_from(
    results: list[dict[str, Any]],
    total: int,
    *,
    confidence: MatchConfidence,
    basis: MatchBasis,
) -> dict[str, Any]:
    latest = _most_recent(results)
    if latest is None:
        return _empty_result(confidence, basis)
    return {
        "recall_found": True,
        "recall_count": total,
        "most_recent_recall_reason": latest.get("reason_for_recall"),
        "recall_status": latest.get("recall_status"),
        "most_recent_recall_date": latest.get("event_date_posted") or latest.get("event_date_initiated"),
        "match_confidence": confidence,
        "match_basis": basis,
        "note": (
            "Device recall records do not expose a Class I/II/III classification field; "
            "status, reason, and date are reported instead."
        ),
    }


def check_active_recalls(
    product_code: str,
    brand_name: str,
    udi_di: str | None = None,
    *,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Look up device recalls by UDI-DI, then product code, then brand name."""
    try:
        if udi_di:
            results, total = _query_recalls(f'code_info:"{udi_di}"', timeout=timeout)
            if results:
                return _result_from(results, total, confidence="high", basis="udi_di")

        if product_code:
            results, total = _query_recalls(f'product_code:"{product_code}"', timeout=timeout)
            if results:
                return _result_from(results, total, confidence="medium", basis="product_code")

        if brand_name:
            safe_brand = brand_name.replace('"', " ").strip()
            if safe_brand:
                results, total = _query_recalls(f'product_description:"{safe_brand}"', timeout=timeout)
                if results:
                    return _result_from(results, total, confidence="low", basis="brand_name")
    except requests.RequestException as exc:
        raise RecallLookupError(f"Recall lookup failed: {exc}") from exc

    return _empty_result()
