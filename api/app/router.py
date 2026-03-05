from __future__ import annotations

import re
from typing import Literal
from functools import lru_cache

from app.ollama_client import embed_text

Intent = Literal["regulations_only", "web_news_only", "mixed"]
Mode = Literal["rag", "web", "combined"]

REG_TERMS = [
    "regulation",
    "rule",
    "section ",
    "article ",
    "fia",
    "technical",
    "sporting",
    "financial",
    "operational",
    "legal",
    "legality",
]
WEB_TERMS = [
    "latest",
    "today",
    "yesterday",
    "this week",
    "news",
    "update",
    "rumor",
    "announcement",
    "reaction",
    "reacted",
    "comment",
    "comments",
    "opinion",
    "press release",
    "confirmed",
    "favourite",
    "favourites",
    "favorites",
    "odds",
    "prediction",
    "constructors",
    "championship",
    "advice",
    "said",
    "quote",
    "told",
    "interview",
    "publicly",
    "public",
    "team says",
    "teams are saying",
]
FACT_WEB_TERMS = [
    "reserve driver",
    "team principal",
    "driver lineup",
    "who is",
    "who's",
    "which driver",
]
STATUS_WEB_TERMS = [
    "penalty",
    "penalties",
    "grid penalty",
    "suspension",
    "ban",
    "disqualified",
    "dq",
    "licence points",
    "license points",
]
LEGAL_MARKERS = ["is it legal", "is this legal", "legality", "rule", "article", "section "]
COMPARE_MARKERS = ["compare", "compared", "versus", "vs", "how do", "how does", "relative to"]

INTENT_PROTOTYPES = {
    "regulations_only": (
        "FIA article section technical sporting financial operational compliance legality rulebook 2026 regulation"
    ),
    "web_news_only": (
        "latest f1 news reaction interview quote statement driver team principal reserve driver rumor update today"
    ),
    "mixed": (
        "combine rulebook regulation interpretation with latest web news and steward decisions"
    ),
}


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@lru_cache(maxsize=8)
def _prototype_embeddings() -> dict[str, list[float]]:
    return {k: embed_text(v) for k, v in INTENT_PROTOTYPES.items()}


def _embedding_route(question: str) -> tuple[Intent, Mode, str] | None:
    try:
        qv = embed_text(question)
        pv = _prototype_embeddings()
    except Exception:
        return None

    scored = {k: _cosine(qv, v) for k, v in pv.items()}
    ranked = sorted(scored.items(), key=lambda kv: kv[1], reverse=True)
    best_label, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else -1.0
    margin = best_score - second_score

    # Conservative thresholds to avoid over-routing.
    if best_score < 0.36:
        return ("mixed", "combined", f"embedding confidence low ({best_score:.2f}); use combined")
    if margin < 0.03:
        return ("mixed", "combined", f"embedding intent ambiguous ({best_score:.2f}/{second_score:.2f}); use combined")
    if best_label == "regulations_only":
        return ("regulations_only", "rag", f"embedding routed to regulations ({best_score:.2f})")
    if best_label == "web_news_only":
        return ("web_news_only", "web", f"embedding routed to web/news ({best_score:.2f})")
    return ("mixed", "combined", f"embedding routed to mixed ({best_score:.2f})")


def classify_intent(question: str) -> tuple[Intent, Mode, str]:
    q = question.lower()
    has_reg = any(t in q for t in REG_TERMS)
    has_web = any(t in q for t in WEB_TERMS)
    has_fact_web = any(t in q for t in FACT_WEB_TERMS)
    has_status_web = any(t in q for t in STATUS_WEB_TERMS)
    has_compare = any(t in q for t in COMPARE_MARKERS)
    years = {int(y) for y in re.findall(r"\b(20\d{2})\b", q)}
    asks_non_2026_reg = has_reg and bool(years) and all(y != 2026 for y in years)

    # Hard rules first (high precision).
    if asks_non_2026_reg:
        return (
            "mixed",
            "combined",
            "regulation question references non-2026 year; use web context plus 2026 scope guard",
        )
    if has_fact_web and not has_reg:
        return ("web_news_only", "web", "query is a team/driver fact; web source is primary")
    if has_status_web and not has_reg:
        return ("web_news_only", "web", "driver/team status query should use web evidence")
    if has_reg and (has_web or has_compare):
        return ("mixed", "combined", "query asks to compare/regulation with public web context")
    if has_web and not has_reg and not any(k in q for k in LEGAL_MARKERS):
        return ("web_news_only", "web", "timely/news intent should prioritize web evidence")
    if has_reg and not has_web:
        return ("regulations_only", "rag", "query is regulation/rule focused")
    if has_web and not has_reg:
        return ("web_news_only", "web", "query asks for timely news/updates")

    # Hybrid: if hard rules are inconclusive, use embedding intent scoring.
    routed = _embedding_route(question)
    if routed:
        return routed

    # Last fallback.
    if not has_reg:
        return ("web_news_only", "web", "fallback: non-regulation question defaults to web")
    return ("mixed", "combined", "query mixes regulations and current context")
