import os
import re
import time
import weaviate

WEAVIATE_URL = os.getenv("WEAVIATE_URL", "http://weaviate:8080")
CLASS_NAME = "RegulationsChunk"

client = weaviate.Client(WEAVIATE_URL)


def _source_has_section(source: str, section_hint: str) -> bool:
    return re.search(rf"\bSection\s+{re.escape(section_hint.upper())}\b", source or "", re.IGNORECASE) is not None


def _class_exists() -> bool:
    try:
        schema = client.schema.get() or {}
    except Exception:
        return False
    classes = schema.get("classes", [])
    return any(c.get("class") == CLASS_NAME for c in classes)


def ensure_schema(rebuild: bool = False) -> None:
    has_class = _class_exists()

    if has_class and rebuild:
        client.schema.delete_class(CLASS_NAME)
        for _ in range(20):
            if not _class_exists():
                has_class = False
                break
            time.sleep(0.25)
        else:
            has_class = _class_exists()

    if not has_class:
        schema_body = {
            "class": CLASS_NAME,
            "vectorizer": "none",
            "properties": [
                {"name": "text", "dataType": ["text"]},
                {"name": "source", "dataType": ["text"]},
                {"name": "section", "dataType": ["text"]},
                {"name": "sectionLetter", "dataType": ["text"]},
                {"name": "articleRef", "dataType": ["text"]},
                {"name": "title", "dataType": ["text"]},
                {"name": "documentType", "dataType": ["text"]},
                {"name": "chunkIndex", "dataType": ["int"]},
                {"name": "partIndex", "dataType": ["int"]},
            ],
        }
        try:
            client.schema.create_class(schema_body)
        except Exception as exc:
            if "already exists" not in str(exc).lower() or not _class_exists():
                raise


def upsert_chunk(
    text: str,
    source: str,
    section: str,
    chunk_index: int,
    vector: list[float],
    *,
    section_letter: str = "",
    article_ref: str = "",
    title: str = "",
    document_type: str = "",
    part_index: int = 0,
) -> None:
    client.data_object.create(
        data_object={
            "text": text,
            "source": source,
            "section": section,
            "sectionLetter": section_letter,
            "articleRef": article_ref,
            "title": title,
            "documentType": document_type,
            "chunkIndex": chunk_index,
            "partIndex": part_index,
        },
        class_name=CLASS_NAME,
        vector=vector,
    )


def search_similar(vector: list[float], limit: int = 6, section_hint: str | None = None) -> list[dict]:
    query = client.query.get(
        CLASS_NAME,
        ["text", "source", "section", "sectionLetter", "articleRef", "title", "documentType", "chunkIndex", "partIndex", "_additional { distance }"],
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
        rows = [
            r
            for r in rows
            if (r.get("sectionLetter", "") or "").upper() == section_hint.upper()
            or _source_has_section(r.get("source", ""), section_hint)
        ]
    return rows[:limit]


def list_section_chunks(section_hint: str, limit: int = 2000) -> list[dict]:
    query = client.query.get(
        CLASS_NAME,
        ["text", "source", "section", "sectionLetter", "articleRef", "title", "documentType", "chunkIndex", "partIndex", "_additional { distance }"],
    ).with_where(
        {
            "path": ["sectionLetter"],
            "operator": "Equal",
            "valueText": section_hint.upper(),
        }
    )
    try:
        resp = query.with_limit(limit).do() or {}
    except Exception:
        return []
    if not isinstance(resp, dict):
        return []
    rows = ((resp.get("data") or {}).get("Get") or {}).get(CLASS_NAME) or []
    return rows[:limit]


def list_all_chunks(limit_per_section: int = 2000) -> list[dict]:
    rows: list[dict] = []
    for sec in ["A", "B", "C", "D", "E", "F"]:
        rows.extend(list_section_chunks(sec, limit=limit_per_section))
    return rows


def list_article_chunks(article_ref: str, limit: int = 100) -> list[dict]:
    query = client.query.get(
        CLASS_NAME,
        ["text", "source", "section", "sectionLetter", "articleRef", "title", "documentType", "chunkIndex", "partIndex", "_additional { distance }"],
    ).with_where(
        {
            "path": ["articleRef"],
            "operator": "Equal",
            "valueText": article_ref,
        }
    )
    try:
        resp = query.with_limit(limit).do() or {}
    except Exception:
        return []
    if not isinstance(resp, dict):
        return []
    rows = ((resp.get("data") or {}).get("Get") or {}).get(CLASS_NAME) or []
    return sorted(rows, key=lambda row: (int(row.get("chunkIndex", 0)), int(row.get("partIndex", 0))))
