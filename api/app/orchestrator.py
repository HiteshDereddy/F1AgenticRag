from __future__ import annotations

import json
from typing import Iterable

from app.agent import rag_answer, rag_stream
from app.ollama_client import generate, generate_stream
from app.planner import choose_mode
from app.web_tool import web_answer, web_stream


def _style_instruction(explanation_mode: str) -> str:
    if explanation_mode == "deep_technical":
        return "Explain in deep technical mode: be precise about mechanisms, constraints, and cause-and-effect, but stay readable."
    return "Explain in casual fan mode: keep it natural, clear, and jargon-light while staying accurate."


def _combine_answers(question: str, rag: dict, web: dict, explanation_mode: str) -> str:
    prompt = (
        f"Question: {question}\n\n"
        f"Regulation answer: {(rag.get('answer') or '').strip()}\n\n"
        f"Web answer: {(web.get('answer') or '').strip()}\n\n"
        "Write one grounded answer that uses both, staying natural and concise."
    )
    try:
        answer = generate(
            prompt,
            system=f"You combine regulation evidence and current/public F1 evidence into one grounded answer. {_style_instruction(explanation_mode)}",
            temperature=0.0,
            num_predict=220,
        ).strip()
    except Exception:
        answer = ""
    return answer or f"Regulation view: {rag.get('answer','')}\n\nCurrent/public view: {web.get('answer','')}"


def ask(question: str, *, mode: str = "auto", top_k: int = 4, explanation_mode: str = "casual_fan") -> dict:
    plan = choose_mode(question, requested_mode=mode)
    selected = plan["selected_mode"]

    if selected == "rag_regulations":
        rag = rag_answer(question, top_k=top_k, explanation_mode=explanation_mode)
        return {
            "answer": rag.get("answer", ""),
            "mode_used": selected,
            "reasoning_summary": plan["reason"],
            "sources_preview": rag.get("sources_preview", []),
        }

    if selected == "web_current_info":
        web = web_answer(question, explanation_mode=explanation_mode)
        return {
            "answer": web.get("answer", ""),
            "mode_used": selected,
            "reasoning_summary": plan["reason"],
            "sources_preview": web.get("sources_preview", []),
        }

    rag = rag_answer(question, top_k=top_k, explanation_mode=explanation_mode)
    web = web_answer(question, explanation_mode=explanation_mode)
    answer = _combine_answers(question, rag, web, explanation_mode)
    return {
        "answer": answer,
        "mode_used": "hybrid",
        "reasoning_summary": plan["reason"],
        "sources_preview": {
            "rag": rag.get("sources_preview", []),
            "web": web.get("sources_preview", []),
        },
    }


def ask_stream(question: str, *, mode: str = "auto", top_k: int = 4, explanation_mode: str = "casual_fan") -> Iterable[str]:
    plan = choose_mode(question, requested_mode=mode)
    selected = plan["selected_mode"]
    yield json.dumps({"type": "meta", "mode_used": selected, "reasoning_summary": plan["reason"], "explanation_mode": explanation_mode}) + "\n"

    if selected == "rag_regulations":
        for line in rag_stream(question, top_k=top_k, explanation_mode=explanation_mode):
            yield line
        return

    if selected == "web_current_info":
        for line in web_stream(question, explanation_mode=explanation_mode):
            yield line
        return

    rag = rag_answer(question, top_k=top_k, explanation_mode=explanation_mode)
    web = web_answer(question, explanation_mode=explanation_mode)
    prompt = (
        f"Question: {question}\n\n"
        f"Regulation answer: {(rag.get('answer') or '').strip()}\n\n"
        f"Web answer: {(web.get('answer') or '').strip()}\n\n"
        "Write one grounded answer that uses both, staying natural and concise."
    )
    try:
        for delta in generate_stream(
            prompt,
            system=f"You combine regulation evidence and current/public F1 evidence into one grounded answer. {_style_instruction(explanation_mode)}",
            temperature=0.0,
            num_predict=220,
        ):
            yield json.dumps({"type": "answer", "delta": delta}) + "\n"
    except Exception:
        fallback = f"Regulation view: {rag.get('answer','')}\n\nCurrent/public view: {web.get('answer','')}"
        yield json.dumps({"type": "answer", "delta": fallback}) + "\n"
    yield json.dumps({"type": "done", "sources_preview": {"rag": rag.get("sources_preview", []), "web": web.get("sources_preview", [])}}) + "\n"
