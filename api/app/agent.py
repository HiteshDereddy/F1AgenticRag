from __future__ import annotations

import json
import os
import pathlib
import re
from typing import Any, Iterable

from app.ollama_client import OLLAMA_NUM_PREDICT, OLLAMA_NUM_PREDICT_COMPLEX, embed_text, generate, generate_stream
from app.pdf_utils import chunk_regulation_text, pdf_to_text
from app.weaviate_client import list_article_chunks, search_similar

RAG_SCOPE_GUARD_MSG = "I only have FIA 2026 regulations in the indexed PDFs."
RAG_NO_EVIDENCE_MSG = "I couldn't find a clear answer in the indexed FIA 2026 PDFs for that phrasing."
RAG_CONTEXT_CHAR_LIMIT = 900
REGULATIONS_DIR = pathlib.Path(os.getenv("REGULATIONS_DIR", "/data/regulations"))

ARTICLE_REF_RE = re.compile(r"\b([A-F])\s*(\d+\.\d+(?:\.\d+)?)\b", re.I)
NON_2026_YEAR_RE = re.compile(r"\b(20\d{2})\b")
SECTION_HINT_RE = re.compile(r"\bsection\s+([A-F])\b", re.I)


def _distance_of(match: dict) -> float:
    add = match.get("_additional") or {}
    if not isinstance(add, dict):
        return 1.0
    try:
        return float(add.get("distance", 1.0))
    except Exception:
        return 1.0


def _clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def _clean_reg_summary_text(text: str) -> str:
    cleaned = _clean_whitespace(text)
    cleaned = re.sub(r"^(answer|summary|rulebook summary)\s*:\s*", "", cleaned, flags=re.I)
    return cleaned.strip(" .")


def _compact_source(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "source": row.get("source", ""),
        "section": row.get("section", ""),
        "section_letter": row.get("sectionLetter", ""),
        "article_ref": row.get("articleRef", ""),
        "title": row.get("title", ""),
        "chunk_index": row.get("chunkIndex", 0),
        "part_index": row.get("partIndex", 0),
        "text": (row.get("text", "") or "")[:220],
    }


def _question_years(question: str) -> set[int]:
    return {int(y) for y in NON_2026_YEAR_RE.findall(question or "")}


def _has_non_2026_regulation_year(question: str) -> bool:
    years = _question_years(question)
    return bool(years) and years != {2026}


def _extract_article_ref(question: str) -> str | None:
    match = ARTICLE_REF_RE.search(question or "")
    if not match:
        return None
    return f"{match.group(1).upper()}{match.group(2)}"


def _extract_section_hint(question: str) -> str | None:
    match = SECTION_HINT_RE.search(question or "")
    if match:
        return match.group(1).upper()
    article_ref = _extract_article_ref(question)
    return article_ref[0] if article_ref else None


def _join_article_chunks(rows: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for row in sorted(rows, key=lambda item: (int(item.get("chunkIndex", 0)), int(item.get("partIndex", 0)))):
        text = (row.get("text") or "").strip()
        if text:
            parts.append(text)
    return "\n\n".join(parts).strip()


def _truncate(text: str, limit: int = 2200) -> str:
    text = _clean_whitespace(text)
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + " ..."


def _style_instruction(explanation_mode: str) -> str:
    if explanation_mode == "deep_technical":
        return "Use a technical explanation style. Be precise about mechanisms, constraints, and engineering consequences, but stay readable."
    return "Use a casual fan explanation style. Keep it natural, clear, and lighter on jargon while staying accurate."


def _answer_mode(question: str) -> str:
    q = (question or "").lower()
    if any(term in q for term in ["practical", "in practice", "what does this mean", "how does this affect"]):
        return "practical"
    return "article" if _extract_article_ref(question) else "general"


def _article_rows(article_ref: str) -> list[dict[str, Any]]:
    return list_article_chunks(article_ref, limit=80)


def _section_pdf_candidates(section_letter: str) -> list[pathlib.Path]:
    if not REGULATIONS_DIR.exists():
        return []
    candidates: list[pathlib.Path] = []
    for pdf in sorted(REGULATIONS_DIR.iterdir()):
        if pdf.suffix.lower() != ".pdf":
            continue
        name = pdf.name.lower()
        if f"[{section_letter.lower()}]" in name or f"section {section_letter.lower()}" in name:
            candidates.append(pdf)
    return candidates


def _article_rows_from_pdfs(article_ref: str) -> list[dict[str, Any]]:
    section_letter = article_ref[0].upper()
    for pdf in _section_pdf_candidates(section_letter):
        try:
            chunks = chunk_regulation_text(pdf_to_text(str(pdf)), source_name=pdf.name)
        except Exception:
            continue
        rows = [
            {
                "text": chunk["text"],
                "source": pdf.name,
                "section": chunk["section"],
                "sectionLetter": chunk["section_letter"],
                "articleRef": chunk["article_ref"],
                "title": chunk["title"],
                "documentType": chunk["document_type"],
                "chunkIndex": chunk["chunk_index"],
                "partIndex": chunk["part_index"],
            }
            for chunk in chunks
            if (chunk.get("article_ref") or "").upper() == article_ref.upper()
        ]
        if rows:
            anchored = [row for row in rows if (row.get("text") or "").lstrip().upper().startswith(article_ref.upper())]
            return anchored or rows
    return []


def _article_answer(article_ref: str, question: str | None = None) -> dict[str, Any] | None:
    rows = _article_rows(article_ref)
    if not rows:
        rows = _article_rows_from_pdfs(article_ref)
    if not rows:
        return None
    payload = _build_article_payload(rows, question or article_ref, "casual_fan")
    if not payload:
        return None
    answer = _generate_payload_answer(payload)
    return {
        "answer": answer,
        "sources": payload["sources"],
        "sources_preview": [_compact_source(row) for row in payload["sources"][:3]],
    }


def _rerank_matches(question: str, matches: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    q_tokens = {token for token in re.findall(r"[a-z0-9]+", (question or "").lower()) if len(token) >= 4}

    def score(row: dict[str, Any]) -> tuple[float, float, int]:
        text = (row.get("text") or "").lower()
        title = (row.get("title") or "").lower()
        article_ref = (row.get("articleRef") or "").lower()
        overlap = sum(1 for token in q_tokens if token in text or token in title or token == article_ref)
        return (overlap * 0.12 - _distance_of(row), -abs(len(text) - 550) / 1000.0, -int(row.get("chunkIndex", 0)))

    return sorted(matches, key=score, reverse=True)[:limit]


def _expand_to_parent_articles(matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    expanded: list[dict[str, Any]] = []
    seen_articles: set[str] = set()

    for row in matches:
        article_ref = (row.get("articleRef") or "").upper()
        if article_ref and article_ref not in seen_articles:
            article_rows = _article_rows(article_ref)
            if article_rows:
                expanded.append(
                    {
                        **article_rows[0],
                        "text": _join_article_chunks(article_rows),
                        "_additional": row.get("_additional", {}),
                    }
                )
                seen_articles.add(article_ref)
                continue
        expanded.append(row)
    return expanded


def _format_context(matches: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for index, row in enumerate(matches, start=1):
        text = (row.get("text") or "").strip()
        if len(text) > RAG_CONTEXT_CHAR_LIMIT:
            text = text[:RAG_CONTEXT_CHAR_LIMIT].rstrip() + " ..."
        lines.append(
            f"[R{index}] article={row.get('articleRef','')} section={row.get('section','')} title={row.get('title','')}\n{text}"
        )
    return "\n\n".join(lines)


def _build_article_payload(rows: list[dict[str, Any]], question: str, explanation_mode: str) -> dict[str, Any] | None:
    article_text = _join_article_chunks(rows)
    if not article_text:
        return None
    article_ref = (rows[0].get("articleRef") or "").strip()
    title = (rows[0].get("title") or "").strip()
    mode = _answer_mode(question)

    if mode == "practical":
        instruction = "Explain in plain English what this article means in practice for an F1 team."
        budget = max(220, min(360, OLLAMA_NUM_PREDICT_COMPLEX + 80))
    else:
        instruction = "Explain what this article says in clear natural language."
        budget = max(200, min(320, OLLAMA_NUM_PREDICT_COMPLEX + 40))

    prompt = (
        f"Question: {question}\n\n"
        f"Article reference: {article_ref}\n"
        f"Article title: {title}\n\n"
        f"Article text:\n{_truncate(article_text, 2600)}\n\n"
        f"{instruction} Use only the article text and do not invent details."
    )
    return {
        "prompt": prompt,
        "system": f"You explain FIA regulations clearly and only from the supplied evidence. {_style_instruction(explanation_mode)}",
        "num_predict": budget,
        "sources": rows,
    }


def _build_general_payload(question: str, top_k: int, explanation_mode: str) -> dict[str, Any]:
    section_hint = _extract_section_hint(question)
    query_vector = embed_text(question)
    matches = search_similar(query_vector, limit=max(12, top_k * 4), section_hint=section_hint)
    matches = _rerank_matches(question, matches, limit=top_k)
    if not matches:
        return {"answer": RAG_NO_EVIDENCE_MSG, "sources": [], "sources_preview": []}

    parent_matches = _expand_to_parent_articles(matches)
    mode = _answer_mode(question)
    if mode == "practical":
        instruction = "Answer in practical terms for an F1 team using only the regulation evidence."
        budget = max(220, min(360, OLLAMA_NUM_PREDICT_COMPLEX + 80))
    else:
        instruction = "Answer clearly from the regulation evidence and stay grounded in what the rules say."
        budget = max(190, min(320, OLLAMA_NUM_PREDICT_COMPLEX + 40))

    prompt = (
        f"Question: {question}\n\n"
        f"Evidence:\n{_format_context(parent_matches)}\n\n"
        "Write a natural answer that stays faithful to the evidence. "
        "If the evidence is not enough, say that briefly."
    )
    return {
        "prompt": prompt,
        "system": f"You are an FIA regulations assistant. {instruction} {_style_instruction(explanation_mode)}",
        "num_predict": budget,
        "sources": parent_matches,
        "sources_preview": [_compact_source(row) for row in parent_matches[:3]],
    }


def _build_rag_payload(question: str, top_k: int = 4, explanation_mode: str = "casual_fan") -> dict[str, Any]:
    if _has_non_2026_regulation_year(question):
        return {"answer": RAG_SCOPE_GUARD_MSG, "sources": [], "sources_preview": []}

    article_ref = _extract_article_ref(question)
    if article_ref:
        rows = _article_rows(article_ref)
        if rows:
            payload = _build_article_payload(rows, question, explanation_mode)
            if payload:
                payload["sources_preview"] = [_compact_source(row) for row in rows[:3]]
                return payload

    return _build_general_payload(question, top_k=top_k, explanation_mode=explanation_mode)


def _generate_payload_answer(payload: dict[str, Any]) -> str:
    if payload.get("answer"):
        return payload["answer"]
    try:
        answer = generate(
            payload["prompt"],
            system=payload["system"],
            temperature=0.0,
            num_predict=payload["num_predict"],
        ).strip()
    except Exception:
        answer = ""
    return _clean_reg_summary_text(answer) if answer else RAG_NO_EVIDENCE_MSG


def rag_answer(question: str, top_k: int = 4, explanation_mode: str = "casual_fan") -> dict[str, Any]:
    payload = _build_rag_payload(question, top_k=top_k, explanation_mode=explanation_mode)
    answer = _generate_payload_answer(payload)
    return {
        "answer": answer,
        "sources": payload.get("sources", []),
        "sources_preview": payload.get("sources_preview", []),
    }


def rag_stream(question: str, top_k: int = 4, explanation_mode: str = "casual_fan") -> Iterable[str]:
    payload = _build_rag_payload(question, top_k=top_k, explanation_mode=explanation_mode)
    if payload.get("answer"):
        yield json.dumps({"type": "answer", "delta": payload["answer"]}) + "\n"
        yield json.dumps({"type": "done", "sources_preview": payload.get("sources_preview", [])}) + "\n"
        return

    final_answer_parts: list[str] = []
    try:
        for delta in generate_stream(
            payload["prompt"],
            system=payload["system"],
            temperature=0.0,
            num_predict=payload["num_predict"],
        ):
            final_answer_parts.append(delta)
            yield json.dumps({"type": "answer", "delta": delta}) + "\n"
    except Exception:
        fallback = RAG_NO_EVIDENCE_MSG
        yield json.dumps({"type": "answer", "delta": fallback}) + "\n"
        yield json.dumps({"type": "done", "sources_preview": payload.get("sources_preview", [])}) + "\n"
        return

    final_answer = _clean_reg_summary_text("".join(final_answer_parts))
    if not final_answer:
        yield json.dumps({"type": "answer", "delta": RAG_NO_EVIDENCE_MSG}) + "\n"
    yield json.dumps({"type": "done", "sources_preview": payload.get("sources_preview", [])}) + "\n"


def web_answer(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return {
        "answer": "This build is currently RAG-only.",
        "results": [],
        "sources_preview": [],
        "fan_context_preview": [],
    }


def combined_answer(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return {
        "answer": "This build is currently RAG-only.",
        "rag": {"answer": "", "sources": [], "sources_preview": []},
        "web": {"answer": "", "results": [], "sources_preview": []},
        "sources_preview": {"rag": [], "web": []},
        "mode_used": "rag",
    }
