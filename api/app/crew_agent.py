from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Callable
import re

from app.agent import rag_answer, web_answer, combined_answer
from app.router import classify_intent
from app.tool_descriptions import TOOL_DESCRIPTIONS_TEXT


class CrewUnavailableError(RuntimeError):
    pass


def _has_non_2026_year(text: str) -> bool:
    years = {int(y) for y in re.findall(r"\b(20\d{2})\b", text)}
    if not years:
        return False
    return all(y != 2026 for y in years)


def _compress_answer(text: str, max_words: int = 90, max_sentences: int = 3) -> str:
    original = (text or "").strip()
    cleaned = re.sub(r"\s+", " ", original)
    if not cleaned:
        return "Not enough grounded evidence yet."
    # Strip common wrappers/templates from upstream outputs.
    cleaned = re.sub(r"(?i)^here'?s the answer:\s*", "", cleaned).strip()
    cleaned = re.sub(r"(?i)^quick take:\s*", "", cleaned).strip()
    cleaned = re.sub(r"(?i)^verdict:\s*", "", cleaned).strip()
    # Remove markdown bullets and collapse to prose.
    cleaned = re.sub(r"\s*•\s*", " ", cleaned)
    cleaned = re.sub(r"\s*-\s+", " ", cleaned)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    if not sentences:
        sentences = [cleaned]
    out = " ".join(sentences[:max_sentences]).strip()
    words = out.split()
    if len(words) > max_words:
        out = " ".join(words[:max_words]).rstrip(" ,;:") + "."
    return out


def _wants_detailed_answer(question: str) -> bool:
    q = (question or "").lower()
    markers = [
        "compare",
        "how do",
        "how does",
        "explain",
        "analysis",
        "analyze",
        "impact",
        "why",
        "pros and cons",
        "outlook",
        "midfield or",
    ]
    return any(m in q for m in markers)


def _shape_answer(question: str, answer: str) -> str:
    text = (answer or "").strip()
    if not text:
        return "Not enough grounded evidence yet."
    structured_labels = [
        "Rulebook summary:",
        "Public/team reaction:",
        "Agreement vs tension:",
        "Bottom line:",
    ]
    if _wants_detailed_answer(question) and any(lbl in text for lbl in structured_labels):
        # Preserve explicit section structure for comparison-style answers.
        return text
    # Avoid repeated boilerplate if upstream already starts with it.
    # Keep richer responses for analysis-style questions.
    if _wants_detailed_answer(question):
        return _compress_answer(text, max_words=220, max_sentences=9)
    return _compress_answer(text, max_words=80, max_sentences=2)


def _load_crewai() -> tuple[object, object, object, object, Callable]:
    try:
        from crewai import Agent, Crew, Process, Task
        from crewai.tools import tool
    except Exception as exc:
        raise CrewUnavailableError(
            "CrewAI is not installed or incompatible. Install/update with: pip install crewai"
        ) from exc
    return Agent, Crew, Process, Task, tool


def _crewai_llm() -> str:
    chat_model = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2:3b")
    # CrewAI uses LiteLLM provider strings, e.g. "ollama/<model>".
    llm = os.getenv("CREWAI_LLM", f"ollama/{chat_model}")
    if llm.startswith("ollama/"):
        os.environ.setdefault("OLLAMA_API_BASE", os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434"))
    return llm


def crew_answer(
    question: str,
    include_sources: bool = False,
    include_debug: bool = False,
    mode: str = "auto",
    strict_domains: bool = False,
    include_fan_context: bool = False,
) -> dict:
    Agent, Crew, Process, Task, tool = _load_crewai()
    llm = _crewai_llm()

    requested_mode = mode.lower()

    if requested_mode == "rag":
        routed = "rag"
        raw_data = rag_answer(question, top_k=6)
    elif requested_mode == "web":
        routed = "web"
        raw_data = web_answer(
            question,
            max_results=5,
            strict_domains=strict_domains,
            include_fan_context=include_fan_context,
        )
    elif requested_mode == "combined":
        routed = "combined"
        raw_data = combined_answer(
            question,
            mode="combined",
            strict_domains=strict_domains,
            include_fan_context=include_fan_context,
        )
    else:
        _, auto_mode, _ = classify_intent(question)
        if auto_mode == "rag":
            routed = "rag"
            raw_data = rag_answer(question, top_k=6)
        elif auto_mode == "web":
            routed = "web"
            raw_data = web_answer(
                question,
                max_results=5,
                strict_domains=strict_domains,
                include_fan_context=include_fan_context,
            )
        else:
            routed = "combined"
            raw_data = combined_answer(
                question,
                mode="combined",
                strict_domains=strict_domains,
                include_fan_context=include_fan_context,
            )

    raw_answer = raw_data.get("answer", "")
    no_web_evidence = (
        routed in {"web", "combined"}
        and isinstance(raw_data, dict)
        and isinstance(raw_data.get("web", raw_data), dict)
        and len((raw_data.get("web", raw_data)).get("results", [])) == 0
    )

    if routed == "combined":
        response = {
            "answer": _shape_answer(question, raw_answer),
            "engine": "crewai",
            "llm": llm,
            "routed": routed,
            "mode_requested": requested_mode,
            "strict_domains": strict_domains,
            "fan_context_preview": raw_data.get("fan_context_preview", []),
            "fallback": "combined_passthrough",
        }
        if include_sources:
            response["sources_preview"] = raw_data.get("sources_preview", {})
        if include_debug:
            response["debug"] = {"raw_data": raw_data}
        return response

    # For web route, keep direct factual formatting from web_answer.
    if routed == "web":
        response = {
            "answer": raw_answer,
            "engine": "crewai",
            "llm": llm,
            "routed": routed,
            "mode_requested": requested_mode,
            "strict_domains": strict_domains,
            "fan_context_preview": raw_data.get("fan_context_preview", []),
            "fallback": "web_passthrough",
        }
        if include_sources:
            response["sources_preview"] = raw_data.get("sources_preview", [])
        if include_debug:
            response["debug"] = {"raw_data": raw_data}
        return response

    # For rag route, preserve grounded regulatory answer and citations as-is.
    if routed == "rag":
        response = {
            "answer": raw_answer,
            "engine": "crewai",
            "llm": llm,
            "routed": routed,
            "mode_requested": requested_mode,
            "strict_domains": strict_domains,
            "fallback": "rag_passthrough",
        }
        if include_sources:
            response["sources_preview"] = raw_data.get("sources_preview", [])
        if include_debug:
            response["debug"] = {"raw_data": raw_data}
        return response

    # In strict mode with no allowed-domain web evidence, avoid LLM rewrite drift.
    if strict_domains and no_web_evidence:
        response = {
            "answer": _shape_answer(question, raw_answer),
            "engine": "crewai",
            "llm": llm,
            "routed": routed,
            "mode_requested": requested_mode,
            "strict_domains": strict_domains,
            "fallback": "rewrite_skipped_no_web_evidence",
        }
        if include_sources:
            response["sources_preview"] = raw_data.get("sources_preview", {})
        if include_debug:
            response["debug"] = {"raw_data": raw_data}
        return response

    writer = Agent(
        role="F1 Answer Writer",
        goal="Return concise, structured answers with clear source hints.",
        backstory="You produce short, high-signal responses for engineering users.",
        llm=llm,
        verbose=False,
        allow_delegation=False,
        max_iter=1,
    )

    write_task = Task(
        description=(
            f"{TOOL_DESCRIPTIONS_TEXT}\n\n"
            "Question: {question}\n"
            "Routed mode: {routed}\n"
            "Raw answer: {raw_answer}\n\n"
            "Rewrite in this format:\n"
            "- One direct answer sentence\n"
            "- 2 to 4 short bullets\n"
            "- Final line with citations/source hints\n"
            "Keep under 140 words.\n"
            "Do not add unsupported facts."
        ),
        expected_output="Concise final answer with source hints.",
        agent=writer,
    )

    crew = Crew(
        agents=[writer],
        tasks=[write_task],
        process=Process.sequential,
        verbose=False,
    )

    timeout_s = int(os.getenv("CREWAI_TIMEOUT_SECONDS", "35"))
    timed_out = False
    answer = raw_answer
    ex = ThreadPoolExecutor(max_workers=1)
    fut = None
    try:
        fut = ex.submit(
            crew.kickoff,
            inputs={"question": question, "routed": routed, "raw_answer": raw_answer},
        )
        result = fut.result(timeout=timeout_s)
        answer = str(result).strip()
    except FuturesTimeoutError:
        timed_out = True
        if fut is not None:
            fut.cancel()
    except Exception:
        timed_out = True
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

    response = {
        "answer": _shape_answer(question, answer),
        "engine": "crewai",
        "llm": llm,
        "routed": routed,
        "mode_requested": requested_mode,
        "strict_domains": strict_domains,
        "fan_context_preview": raw_data.get("fan_context_preview", []),
    }
    if timed_out:
        response["fallback"] = "crewai_timeout"
    if include_sources:
        response["sources_preview"] = raw_data.get("sources_preview", {})
    if include_debug:
        response["debug"] = {"raw_data": raw_data}
    return response
