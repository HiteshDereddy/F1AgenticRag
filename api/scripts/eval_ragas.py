from __future__ import annotations

import json
import os
from pathlib import Path

import requests
from datasets import Dataset
from langchain_ollama import ChatOllama
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.run_config import RunConfig

SCRIPT_DIR = Path(__file__).resolve().parent
API_DIR = SCRIPT_DIR.parent
DATASET_PATH = API_DIR / "evals" / "ragas_regulation_set.jsonl"
OUTPUT_DIR = API_DIR / "evals" / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
API_BASE_URL = os.getenv("RAG_EVAL_API_URL", "http://localhost:4000")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
RAGAS_EVAL_MODEL = os.getenv("RAGAS_EVAL_MODEL", "qwen3:4b-instruct")
RAGAS_TIMEOUT = int(os.getenv("RAGAS_TIMEOUT", "600"))
RAGAS_MAX_WORKERS = int(os.getenv("RAGAS_MAX_WORKERS", "1"))
RAGAS_METRICS = [m.strip().lower() for m in os.getenv("RAGAS_METRICS", "factual_correctness").split(",") if m.strip()]


def _load_examples() -> list[dict]:
    rows: list[dict] = []
    for line in DATASET_PATH.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def _contexts_from_response(payload: dict) -> list[str]:
    contexts: list[str] = []
    for row in payload.get("sources") or []:
        text = (row.get("text") or "").strip()
        if text:
            contexts.append(text)
    if contexts:
        return contexts
    for row in payload.get("sources_preview") or []:
        text = (row.get("text") or row.get("content") or "").strip()
        if text:
            contexts.append(text)
    return contexts


def _ask_rag(question: str, explanation_mode: str) -> dict:
    response = requests.post(
        f"{API_BASE_URL}/rag/ask",
        headers={"Content-Type": "application/json"},
        json={
            "question": question,
            "includeSources": True,
            "explanationMode": explanation_mode,
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()


def _build_eval_rows() -> list[dict]:
    rows: list[dict] = []
    for example in _load_examples():
        response = _ask_rag(
            example["question"],
            example.get("explanation_mode", "deep_technical"),
        )
        rows.append(
            {
                "user_input": example["question"],
                "response": response.get("answer", ""),
                "retrieved_contexts": _contexts_from_response(response),
                "reference": example["reference"],
            }
        )
    return rows


def _metric_map() -> dict[str, object]:
    try:
        from ragas.metrics import Faithfulness, FactualCorrectness, LLMContextRecall

        return {
            "faithfulness": Faithfulness(),
            "factual_correctness": FactualCorrectness(),
            "context_recall": LLMContextRecall(),
        }
    except Exception:
        from ragas.metrics import answer_correctness, context_recall, faithfulness

        return {
            "faithfulness": faithfulness,
            "factual_correctness": answer_correctness,
            "context_recall": context_recall,
        }


def _metrics() -> list[object]:
    metric_map = _metric_map()
    selected = [metric_map[name] for name in RAGAS_METRICS if name in metric_map]
    if selected:
        return selected
    return [metric_map["factual_correctness"]]


def main() -> None:
    rows = _build_eval_rows()
    dataset = Dataset.from_list(rows)

    llm = LangchainLLMWrapper(
        ChatOllama(
            model=RAGAS_EVAL_MODEL,
            base_url=OLLAMA_HOST,
            temperature=0.0,
        )
    )

    run_config = RunConfig(timeout=RAGAS_TIMEOUT, max_workers=RAGAS_MAX_WORKERS)
    result = evaluate(dataset=dataset, metrics=_metrics(), llm=llm, run_config=run_config)
    summary = result.to_pandas()

    csv_path = OUTPUT_DIR / "ragas_eval.csv"
    json_path = OUTPUT_DIR / "ragas_eval_summary.json"
    summary.to_csv(csv_path, index=False)
    json_path.write_text(summary.mean(numeric_only=True).to_json(indent=2))

    print("Saved:")
    print(csv_path)
    print(json_path)
    print("\nMetrics:", ", ".join(RAGAS_METRICS) or "factual_correctness")
    print("Timeout:", RAGAS_TIMEOUT, "seconds | Workers:", RAGAS_MAX_WORKERS)
    print("\nAverages:")
    print(summary.mean(numeric_only=True))


if __name__ == "__main__":
    main()
