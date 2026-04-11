from __future__ import annotations

from threading import Lock
from typing import Any

from app.weaviate_client import list_article_chunks, list_section_chunks

_ingest_lock = Lock()
_ingest_state: dict[str, Any] = {
    "running": False,
    "current_file": "",
    "processed_files": 0,
    "total_files": 0,
    "processed_chunks": 0,
    "total_chunks": 0,
    "last_result": None,
    "last_error": "",
}


def begin_ingest(total_files: int) -> None:
    with _ingest_lock:
        _ingest_state.update(
            {
                "running": True,
                "current_file": "",
                "processed_files": 0,
                "total_files": total_files,
                "processed_chunks": 0,
                "total_chunks": 0,
                "last_error": "",
            }
        )


def update_ingest_file(file_name: str, *, processed_files: int, total_chunks: int) -> None:
    with _ingest_lock:
        _ingest_state["current_file"] = file_name
        _ingest_state["processed_files"] = processed_files
        _ingest_state["total_chunks"] = total_chunks


def update_ingest_chunks(processed_chunks: int) -> None:
    with _ingest_lock:
        _ingest_state["processed_chunks"] = processed_chunks


def finish_ingest(result: dict[str, Any] | None = None, error: str = "") -> None:
    with _ingest_lock:
        _ingest_state["running"] = False
        _ingest_state["current_file"] = ""
        _ingest_state["last_result"] = result
        _ingest_state["last_error"] = error


def ingest_status() -> dict[str, Any]:
    with _ingest_lock:
        return dict(_ingest_state)


def ingest_running() -> bool:
    with _ingest_lock:
        return bool(_ingest_state.get("running"))


def article_diagnostics(article_ref: str) -> dict[str, Any]:
    rows = list_article_chunks(article_ref.upper(), limit=20)
    return {
        "article_ref": article_ref.upper(),
        "indexed_rows": len(rows),
        "preview": [
            {
                "source": row.get("source", ""),
                "section": row.get("section", ""),
                "title": row.get("title", ""),
                "text": (row.get("text", "") or "")[:200],
            }
            for row in rows[:3]
        ],
    }


def index_diagnostics() -> dict[str, Any]:
    sections = {}
    for letter in ["A", "B", "C", "D", "E", "F"]:
        sections[letter] = len(list_section_chunks(letter, limit=5000))
    return {"sections": sections}
