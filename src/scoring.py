"""Scoring logic shared by the eval script and the CPU tests.

Two separate scores, never merged (same rule as llm-eval-harness):
  - format compliance: is the reply exactly the required JSON shape?
  - keyword accuracy:  fraction of expected keywords present in the answer.

Keyword accuracy is a proxy, not the truth — it is labelled that way in
every report this project produces.
"""

import json


def parse_answer(raw: str):
    """Return (answer_text, format_ok).

    format_ok is True only if `raw` is exactly one JSON object with the
    keys "answer" and "source", and source == "Blue Peak KB".
    If parsing fails, answer_text falls back to the raw text so keyword
    scoring can still run (a right answer in the wrong format should get
    keyword credit but fail format — that distinction is the lesson).
    """
    text = (raw or "").strip()
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text, False
    if not isinstance(obj, dict):
        return text, False
    if set(obj.keys()) != {"answer", "source"}:
        return str(obj.get("answer", text)), False
    if obj.get("source") != "Blue Peak KB":
        return str(obj.get("answer", text)), False
    if not isinstance(obj.get("answer"), str) or not obj["answer"].strip():
        return text, False
    return obj["answer"], True


def _normalise(text: str) -> str:
    """Lowercase and fold trivial formatting differences.

    v1 diagnosis: strict substring matching punished answers that were
    right but formatted differently ("7 am" vs "7am", "200 degrees" vs
    "200°F"). Normalising spacing around am/pm and degree marks keeps the
    proxy honest without making it lenient about actual facts.
    """
    t = (text or "").lower().replace("°", " ").replace(",", "")
    for suffix in ("am", "pm"):
        t = t.replace(f" {suffix}", suffix)
    return " ".join(t.split())


def keyword_score(answer_text: str, expected_keywords) -> float:
    """Fraction of expected keywords found in the answer (case-insensitive).

    A keyword may be a list of acceptable alternatives, e.g.
    ["three", "3"] or ["$18", "18 dollars"]; any one alternative counts.
    This fixes v1 false misses on equivalent surface forms while still
    requiring every fact element to be present.
    """
    if not expected_keywords:
        return 1.0
    haystack = _normalise(answer_text)
    hits = 0
    for kw in expected_keywords:
        alternatives = kw if isinstance(kw, (list, tuple)) else [kw]
        if any(_normalise(alt) in haystack for alt in alternatives):
            hits += 1
    return hits / len(expected_keywords)


def score_reply(raw: str, expected_keywords) -> dict:
    answer_text, format_ok = parse_answer(raw)
    ks = keyword_score(answer_text, expected_keywords)
    return {
        "format_ok": format_ok,
        "keyword_score": ks,
        "fully_correct": ks == 1.0,
        "answer_text": answer_text,
    }


def summarise(scored_rows) -> dict:
    """Aggregate a list of score_reply dicts into headline metrics."""
    n = len(scored_rows)
    if n == 0:
        return {"n": 0, "format_compliance": 0.0,
                "keyword_match_accuracy": 0.0, "mean_keyword_score": 0.0}
    return {
        "n": n,
        "format_compliance": sum(r["format_ok"] for r in scored_rows) / n,
        # "keyword-match accuracy" = share of answers with ALL keywords.
        "keyword_match_accuracy": sum(r["fully_correct"] for r in scored_rows) / n,
        "mean_keyword_score": sum(r["keyword_score"] for r in scored_rows) / n,
    }
