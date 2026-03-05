import os
import re
import weaviate

WEAVIATE_URL = os.getenv("WEAVIATE_URL", "http://weaviate:8080")
CLASS_NAME = "RegulationsChunk"

client = weaviate.Client(WEAVIATE_URL)


def _source_has_section(source: str, section_hint: str) -> bool:
    return re.search(rf"\bSection\s+{re.escape(section_hint.upper())}\b", source or "", re.IGNORECASE) is not None


def ensure_schema(rebuild: bool = False) -> None:
    schema = client.schema.get()
    classes = schema.get("classes", [])
    has_class = any(c.get("class") == CLASS_NAME for c in classes)

    if has_class and rebuild:
        client.schema.delete_class(CLASS_NAME)
        has_class = False

    if not has_class:
        client.schema.create_class(
            {
                "class": CLASS_NAME,
                "vectorizer": "none",
                "properties": [
                    {"name": "text", "dataType": ["text"]},
                    {"name": "source", "dataType": ["text"]},
                    {"name": "section", "dataType": ["text"]},
                    {"name": "chunkIndex", "dataType": ["int"]},
                ],
            }
        )


def upsert_chunk(text: str, source: str, section: str, chunk_index: int, vector: list[float]) -> None:
    client.data_object.create(
        data_object={
            "text": text,
            "source": source,
            "section": section,
            "chunkIndex": chunk_index,
        },
        class_name=CLASS_NAME,
        vector=vector,
    )


def search_similar(vector: list[float], limit: int = 6, section_hint: str | None = None) -> list[dict]:
    query = client.query.get(
        CLASS_NAME,
        ["text", "source", "section", "chunkIndex", "_additional { distance }"],
    ).with_near_vector({"vector": vector})
    try:
        fetch_limit = limit * 6 if section_hint else limit
        resp = query.with_limit(fetch_limit).do() or {}
    except Exception:
        return []
    if not isinstance(resp, dict):
        return []
    rows = ((resp.get("data") or {}).get("Get") or {}).get(CLASS_NAME) or []
    if section_hint:
        rows = [r for r in rows if _source_has_section(r.get("source", ""), section_hint)]
    return rows[:limit]


def list_section_chunks(section_hint: str, limit: int = 2000) -> list[dict]:
    query = client.query.get(
        CLASS_NAME,
        ["text", "source", "section", "chunkIndex", "_additional { distance }"],
    )
    try:
        resp = query.with_limit(max(limit * 3, 2000)).do() or {}
    except Exception:
        return []
    if not isinstance(resp, dict):
        return []
    rows = ((resp.get("data") or {}).get("Get") or {}).get(CLASS_NAME) or []
    rows = [r for r in rows if _source_has_section(r.get("source", ""), section_hint)]
    return rows[:limit]


def list_all_chunks(limit_per_section: int = 2000) -> list[dict]:
    rows: list[dict] = []
    for sec in ["A", "B", "C", "D", "E", "F"]:
        rows.extend(list_section_chunks(sec, limit=limit_per_section))
    return rows
