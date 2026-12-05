"""Similar-event clustering for cached MAUDE reports.

Uses a small, dependency-free TF-IDF + cosine-similarity implementation. The
goal is signal aggregation: a QA specialist should see when one report is part
of a pattern rather than an isolated event. Reports sharing a product code are
always treated as related; otherwise narrative similarity is used.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Iterable

STOPWORDS = {
    "the", "and", "was", "were", "that", "this", "with", "for", "from", "are",
    "has", "have", "had", "not", "but", "its", "their", "they", "them", "into",
    "after", "before", "during", "upon", "also", "been", "being", "which",
    "would", "could", "should", "there", "these", "those", "than", "then",
    "when", "where", "what", "who", "how", "all", "any", "may", "can", "will",
    "patient", "reported", "report", "device", "information", "received",
    "customer", "product", "use", "used", "using", "per", "one", "two",
    "approximately", "additional", "available", "unknown", "unable", "not",
}

TOKEN_RE = re.compile(r"[a-z0-9]{3,}")


def _tokens(text: str) -> list[str]:
    return [token for token in TOKEN_RE.findall((text or "").lower()) if token not in STOPWORDS]


def _document(record: dict[str, Any]) -> str:
    return " ".join(
        [
            str(record.get("brand_name") or ""),
            str(record.get("generic_name") or ""),
            str(record.get("product_code") or ""),
            str(record.get("narrative") or ""),
        ]
    )


def _tfidf_vectors(documents: list[str]) -> list[dict[str, float]]:
    tokenised = [_tokens(document) for document in documents]
    doc_count = len(tokenised)
    df: Counter[str] = Counter()
    for tokens in tokenised:
        df.update(set(tokens))

    idf = {term: math.log((1 + doc_count) / (1 + count)) + 1.0 for term, count in df.items()}
    vectors: list[dict[str, float]] = []
    for tokens in tokenised:
        counts = Counter(tokens)
        total = sum(counts.values()) or 1
        vectors.append(
            {
                term: (count / total) * idf.get(term, 1.0)
                for term, count in counts.items()
            }
        )
    return vectors


def _cosine(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    common = set(left) & set(right)
    numerator = sum(left[term] * right[term] for term in common)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)


def find_similar_events(
    record: dict[str, Any],
    events: Iterable[dict[str, Any]],
    *,
    threshold: float = 0.15,
    top_n: int = 8,
) -> list[dict[str, Any]]:
    """Return other reports that look like ``record``.

    A report is similar when it shares a product code, or when narrative
    TF-IDF cosine similarity meets ``threshold``. Results are sorted by score.
    """
    key = str(record.get("mdr_report_key") or "")
    others = [event for event in events if str(event.get("mdr_report_key") or "") != key]
    if not others:
        return []

    documents = [_document(record)] + [_document(event) for event in others]
    vectors = _tfidf_vectors(documents)
    target_vector = vectors[0]

    scored: list[dict[str, Any]] = []
    target_code = str(record.get("product_code") or "")
    for event, vector in zip(others, vectors[1:]):
        score = _cosine(target_vector, vector)
        same_device = bool(target_code) and str(event.get("product_code") or "") == target_code
        if same_device:
            score = max(score, 0.5)
        if same_device or score >= threshold:
            scored.append(
                {
                    "mdr_report_key": event.get("mdr_report_key"),
                    "brand_name": event.get("brand_name"),
                    "event_type": event.get("event_type"),
                    "product_code": event.get("product_code"),
                    "similarity": round(score, 3),
                    "same_device": same_device,
                    "reason": "same product code" if same_device else "similar narrative",
                }
            )

    scored.sort(key=lambda item: item["similarity"], reverse=True)
    return scored[:top_n]


def cluster_count(record: dict[str, Any], events: Iterable[dict[str, Any]]) -> int:
    return len(find_similar_events(record, events))
