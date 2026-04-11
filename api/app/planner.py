from __future__ import annotations

import json

from app.ollama_client import generate

VALID_MODES = {"auto", "rag_regulations", "web_current_info", "hybrid"}


def _fallback_mode(question: str) -> tuple[str, str]:
    q = (question or "").lower()
    regulation_terms = [
        "article ",
        "section ",
        "regulation",
        "regulations",
        "rulebook",
        "fia 2026",
        "technical regulation",
        "sporting regulation",
        "financial regulation",
    ]
    hybrid_terms = [
        "compare",
        "compared",
        "publicly",
        "teams are saying",
        "what teams are saying",
        "versus",
        "vs",
        "alongside",
    ]
    if any(term in q for term in hybrid_terms) and any(term in q for term in regulation_terms):
        return "hybrid", "Fallback planner detected a mixed question involving both regulations and public/current context."
    if any(term in q for term in regulation_terms):
        return "rag_regulations", "Fallback planner detected a regulation-focused question."
    return "web_current_info", "Fallback planner detected a current-information question."


def choose_mode(question: str, requested_mode: str = "auto") -> dict:
    requested = (requested_mode or "auto").strip().lower()
    if requested not in VALID_MODES:
        requested = "auto"
    if requested != "auto":
        return {
            "selected_mode": requested,
            "reason": f"User explicitly selected {requested}.",
            "user_mode": requested,
        }

    prompt = (
        "You route user questions for an F1 assistant.\n"
        "Choose exactly one mode:\n"
        "- rag_regulations: FIA 2026 rules, article references, legality, sporting/technical/financial regulations\n"
        "- web_current_info: current F1 facts, news, quotes, schedules, results, lineup info, public statements\n"
        "- hybrid: the question clearly needs both regulation evidence and current/public information\n\n"
        f"Question: {question}\n\n"
        'Return JSON only like {"selected_mode":"...","reason":"..."}'
    )
    try:
        raw = generate(
            prompt,
            system="You are a routing planner. Return strict JSON only and choose one of the three allowed modes.",
            temperature=0.0,
            num_predict=120,
        ).strip()
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            data = json.loads(raw[start : end + 1])
            mode = str(data.get("selected_mode", "")).strip().lower()
            if mode in VALID_MODES and mode != "auto":
                return {
                    "selected_mode": mode,
                    "reason": str(data.get("reason", "Model planner chose this mode.")).strip(),
                    "user_mode": "auto",
                }
    except Exception:
        pass

    mode, reason = _fallback_mode(question)
    return {"selected_mode": mode, "reason": reason, "user_mode": "auto"}
