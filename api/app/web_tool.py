from __future__ import annotations

import json
import os
import re
from datetime import datetime
from urllib.parse import urlparse

from tavily import TavilyClient

from app.ollama_client import OLLAMA_NUM_PREDICT_COMPLEX, generate, generate_stream

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
PREFERRED_DOMAINS = [
    "formula1.com",
    "fia.com",
    "f1.com",
]
CURRENT_YEAR = datetime.now().year


def _domain(url: str) -> str:
    try:
        return (urlparse(url).netloc or "").lower()
    except Exception:
        return ""


def _is_preferred(url: str) -> bool:
    host = _domain(url)
    return any(host == d or host.endswith(f".{d}") for d in PREFERRED_DOMAINS)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def _is_f1_relevant(question: str, item: dict) -> bool:
    blob = " ".join([
        (item.get("title") or "").lower(),
        (item.get("content") or "").lower(),
        (item.get("url") or "").lower(),
    ])
    if any(term in blob for term in ["formula 1", "f1", "grand prix", "fia", "verstappen", "hamilton", "leclerc", "ferrari", "mercedes", "red bull", "mclaren"]):
        return True
    overlap = sum(1 for token in _tokens(question) if len(token) >= 4 and token in blob)
    return overlap >= 2


def _query_variants(question: str) -> list[str]:
    q = question.strip()
    variants: list[str] = []
    if "formula 1" in q.lower() or "f1" in q.lower():
        variants.extend([q, f"{q} official", f"{q} {CURRENT_YEAR}", f"{q} official {CURRENT_YEAR}"])
    else:
        variants.extend([
            f"{q} Formula 1",
            f"{q} official Formula 1",
            f"{q} Formula 1 {CURRENT_YEAR}",
            f"{q} official Formula 1 {CURRENT_YEAR}",
        ])
    dedup: list[str] = []
    for variant in variants:
        if variant not in dedup:
            dedup.append(variant)
    return dedup[:4]


def _is_time_sensitive(question: str) -> bool:
    q = (question or "").lower()
    markers = [
        "today",
        "now",
        "current",
        "currently",
        "latest",
        "recent",
        "right now",
        "this year",
        "this season",
        "next",
        "upcoming",
        "who won",
        "who is",
        "when is",
        "what is the next",
    ]
    if any(marker in q for marker in markers):
        return True
    years = [int(y) for y in re.findall(r"\b(20\d{2})\b", q)]
    return not years


def _merge_results(items: list[dict]) -> list[dict]:
    by_url: dict[str, dict] = {}
    for item in items:
        url = (item.get("url") or "").strip()
        if not url:
            continue
        old = by_url.get(url)
        if old is None or float(item.get("score", 0.0)) > float(old.get("score", 0.0)):
            by_url[url] = item
    return list(by_url.values())


def _is_result_query(question: str) -> bool:
    q = (question or "").lower()
    return any(marker in q for marker in ["who won", "winner", "result", "podium", "finished"])


def _is_incident_query(question: str) -> bool:
    q = (question or "").lower()
    return any(marker in q for marker in ["penalty", "penal", "why did", "why was", "steward", "stewards", "investigation", "summons", "disqualified", "dq", "grid drop", "time penalty", "reprimand"])



def _looks_like_preview_page(item: dict) -> bool:
    blob = " ".join([(item.get("title") or "").lower(), (item.get("content") or "").lower(), (item.get("url") or "").lower()])
    return any(marker in blob for marker in ["need to know", "ahead of", "preview", "schedule", "timetable", "fp1", "fp2", "fp3", "free practice", "what time", "how to watch"])



def _looks_like_incident_page(item: dict) -> bool:
    blob = " ".join([(item.get("title") or "").lower(), (item.get("content") or "").lower(), (item.get("url") or "").lower()])
    return any(marker in blob for marker in ["penalty", "stewards", "steward", "decision document", "investigation", "summons", "disqualified", "grid drop", "time penalty", "reprimand"])


def _looks_like_result_page(item: dict) -> bool:
    blob = " ".join([(item.get("title") or "").lower(), (item.get("content") or "").lower(), (item.get("url") or "").lower()])
    return any(marker in blob for marker in ["won the", "wins the", "victory", "classified results", "race result", "qualifying results", "podium"])



def _sort_results(question: str, items: list[dict]) -> list[dict]:
    q_tokens = [token for token in _tokens(question) if len(token) >= 4]
    question_blob = (question or "").lower()
    time_sensitive = _is_time_sensitive(question)
    result_query = _is_result_query(question)

    def score(item: dict) -> tuple[float, float]:
        blob = " ".join([(item.get("title") or "").lower(), (item.get("content") or "").lower(), (item.get("url") or "").lower()])
        overlap = sum(1 for token in q_tokens if token in blob)
        trust = 0.35 if _is_preferred(item.get("url", "")) else 0.0
        recency = 0.0
        page_type = 0.0
        if str(CURRENT_YEAR) in blob:
            recency += 0.28 if time_sensitive else 0.18
        elif str(CURRENT_YEAR - 1) in blob and str(CURRENT_YEAR) not in question_blob:
            recency += -0.08 if time_sensitive else 0.04
        elif any(str(year) in blob for year in range(max(2000, CURRENT_YEAR - 5), CURRENT_YEAR)):
            recency -= 0.22 if time_sensitive else 0.12
        if result_query:
            if _looks_like_result_page(item):
                page_type += 0.35
            if _looks_like_preview_page(item):
                page_type -= 0.35
        return overlap * 0.12 + trust + recency + page_type, float(item.get("score", 0.0))

    return sorted(items, key=score, reverse=True)


def _source_preview(item: dict) -> dict:
    return {
        "url": item.get("url", ""),
        "title": item.get("title", ""),
        "content": (item.get("content", "") or "")[:220],
        "score": item.get("score", 0.0),
    }



def _explicit_year(question: str) -> int | None:
    match = re.search(r"\b(20\d{2})\b", question or "")
    return int(match.group(1)) if match else None



def _validated_results(question: str, items: list[dict]) -> tuple[list[dict], str | None]:
    result_query = _is_result_query(question)
    incident_query = _is_incident_query(question)
    explicit_year = _explicit_year(question)
    target_year = explicit_year or (CURRENT_YEAR if _is_time_sensitive(question) else None)

    validated = [item for item in items if _is_preferred(item.get("url", "")) and _is_f1_relevant(question, item)]
    if target_year is not None and (result_query or incident_query):
        year_str = str(target_year)
        validated = [
            item for item in validated
            if year_str in " ".join([
                (item.get("title") or "").lower(),
                (item.get("content") or "").lower(),
                (item.get("url") or "").lower(),
            ])
        ]
    if result_query and target_year is not None:
        if not validated:
            return [], f"I couldn't verify an official {target_year} result for that event from the retrieved sources yet."
        result_like = [item for item in validated if _looks_like_result_page(item)]
        if result_like:
            return result_like, None
        return [], f"I couldn't verify an official {target_year} result for that event from the retrieved sources yet."
    if incident_query:
        if not validated:
            year_text = f" {target_year}" if target_year is not None else ""
            return [], f"I couldn't verify an official{year_text} steward or penalty explanation for that incident from the retrieved sources yet."
        incident_like = [item for item in validated if _looks_like_incident_page(item)]
        if incident_like:
            return incident_like, None
        year_text = f" {target_year}" if target_year is not None else ""
        return [], f"I couldn't verify an official{year_text} steward or penalty explanation for that incident from the retrieved sources yet."

    return validated, None



def _build_payload(question: str, max_results: int = 5) -> dict:
    if not TAVILY_API_KEY:
        return {
            "answer": "TAVILY_API_KEY is not configured.",
            "sources_preview": [],
            "results": [],
        }

    client = TavilyClient(api_key=TAVILY_API_KEY)
    gathered: list[dict] = []
    queries_used: list[str] = []
    time_sensitive = _is_time_sensitive(question)
    for query in _query_variants(question):
        queries_used.append(query)
        try:
            payload = client.search(
                query=query,
                search_depth="basic",
                max_results=max_results,
                include_answer=False,
                include_raw_content=False,
                include_domains=PREFERRED_DOMAINS,
                use_cache=not time_sensitive,
            )
        except Exception:
            continue
        gathered = _merge_results(gathered + (payload.get("results", []) or []))

    items = [item for item in gathered if _is_f1_relevant(question, item)]
    items = _sort_results(question, items)[:max_results]
    validated, validation_error = _validated_results(question, items)
    if validation_error:
        return {
            "answer": validation_error,
            "sources_preview": [_source_preview(item) for item in items[:3]],
            "results": items,
            "search_meta": {"queries_used": queries_used, "validated": False},
        }
    items = validated[:max_results]
    if not items:
        return {
            "answer": "I couldn't find reliable current web evidence for that question right now.",
            "sources_preview": [],
            "results": [],
            "search_meta": {"queries_used": queries_used, "validated": False},
        }

    evidence = []
    for item in items[:4]:
        evidence.append(f"- {item.get('title','Source')}: {(item.get('content','') or '')[:320]} ({item.get('url','')})")

    prompt = (
        f"Question: {question}\n\n"
        f"Current year: {CURRENT_YEAR}\n\n"
        f"Evidence:\n{chr(10).join(evidence)}\n\n"
        "Answer naturally using only the evidence above. "
        "Prefer evidence from the current year unless the user clearly asked about a historical season. "
        "Do not invent a penalty reason, steward rationale, or race result that is not explicitly supported by the evidence. "
        "If the evidence is incomplete or conflicting, say that briefly."
    )
    return {
        "prompt": prompt,
        "system": "You answer F1 current-information questions using only the supplied web evidence.",
        "num_predict": max(180, min(320, OLLAMA_NUM_PREDICT_COMPLEX + 40)),
        "results": items,
        "sources_preview": [_source_preview(item) for item in items[:3]],
        "search_meta": {"queries_used": queries_used, "validated": True},
    }


def _style_instruction(explanation_mode: str) -> str:
    if explanation_mode == "deep_technical":
        return "Use deep technical mode: explain mechanisms, procedures, and technical cause-and-effect clearly."
    return "Use casual fan mode: keep it natural, accessible, and easy to follow without losing accuracy."


def web_answer(question: str, max_results: int = 5, explanation_mode: str = "casual_fan") -> dict:
    payload = _build_payload(question, max_results=max_results)
    if payload.get("answer"):
        return payload
    try:
        answer = generate(
            payload["prompt"],
            system=f"{payload['system']} {_style_instruction(explanation_mode)}",
            temperature=0.0,
            num_predict=payload["num_predict"],
        ).strip()
    except Exception:
        answer = ""
    return {
        "answer": answer or "I couldn't answer that reliably from the retrieved web evidence.",
        "sources_preview": payload.get("sources_preview", []),
        "results": payload.get("results", []),
        "search_meta": payload.get("search_meta", {}),
    }


def web_stream(question: str, max_results: int = 5, explanation_mode: str = "casual_fan"):
    payload = _build_payload(question, max_results=max_results)
    if payload.get("answer"):
        yield json.dumps({"type": "answer", "delta": payload["answer"]}) + "\n"
        yield json.dumps({"type": "done", "sources_preview": payload.get("sources_preview", [])}) + "\n"
        return
    try:
        for delta in generate_stream(
            payload["prompt"],
            system=f"{payload['system']} {_style_instruction(explanation_mode)}",
            temperature=0.0,
            num_predict=payload["num_predict"],
        ):
            yield json.dumps({"type": "answer", "delta": delta}) + "\n"
    except Exception:
        yield json.dumps({"type": "answer", "delta": "I couldn't answer that reliably from the retrieved web evidence."}) + "\n"
    yield json.dumps({"type": "done", "sources_preview": payload.get("sources_preview", [])}) + "\n"
