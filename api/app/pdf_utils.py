from __future__ import annotations

import re
from typing import Any

from pypdf import PdfReader

ARTICLE_REF_RE = re.compile(r"\b([A-F]\d+\.\s*\d+(?:\.\s*\d+)?)\b")
SECTION_HEADER_RE = re.compile(r"^\s*SECTION\s+([A-F])\b[:\s-]*(.*)$", re.IGNORECASE)
NOISE_PATTERNS = [
    re.compile(r"^\s*formula\s+1\s+.*regulations\s*$", re.IGNORECASE),
    re.compile(r"^\s*fia\s+formula\s+one\s+world\s+championship\s*$", re.IGNORECASE),
    re.compile(r"^\s*issue\s+\d+\s*$", re.IGNORECASE),
    re.compile(r"^\s*page\s+\d+\s+of\s+\d+\s*$", re.IGNORECASE),
    re.compile(r"^\s*\d+\s*$"),
]


def pdf_to_text(path: str) -> str:
    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)
    return "\n\n".join(pages)


def _normalize_line(line: str) -> str:
    line = line.replace("\u00a0", " ")
    line = re.sub(r"\s+", " ", line).strip()
    return line


def _normalize_article_refs(text: str) -> str:
    previous = None
    current = text
    while current != previous:
        previous = current
        current = re.sub(r"\b([A-F]\d+)\.\s+(\d+)", r"\1.\2", current)
        current = re.sub(r"(\.\d+)\.\s+(\d+)", r"\1.\2", current)
    return current


def _is_noise_line(line: str) -> bool:
    text = _normalize_line(line)
    if not text:
        return True
    return any(pattern.match(text) for pattern in NOISE_PATTERNS)


def clean_regulation_text(text: str) -> str:
    raw_lines = text.splitlines()
    cleaned_lines: list[str] = []
    for raw in raw_lines:
        line = _normalize_line(raw)
        if _is_noise_line(line):
            continue
        cleaned_lines.append(line)
    cleaned = "\n".join(cleaned_lines)
    cleaned = _normalize_article_refs(cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def _extract_section_letter(source_name: str, text: str) -> str:
    match = re.search(r"\[([A-F])\]", source_name or "")
    if match:
        return match.group(1).upper()
    for line in text.splitlines()[:40]:
        m = SECTION_HEADER_RE.match(line)
        if m:
            return m.group(1).upper()
    return ""


def _extract_section_title(text: str, fallback_letter: str = "") -> str:
    for line in text.splitlines()[:60]:
        m = SECTION_HEADER_RE.match(line)
        if m:
            tail = (m.group(2) or "").strip(" :-")
            return tail or f"Section {m.group(1).upper()}"
    return f"Section {fallback_letter}" if fallback_letter else ""


def _iter_article_blocks(cleaned_text: str) -> list[dict[str, Any]]:
    matches = list(ARTICLE_REF_RE.finditer(cleaned_text))
    if not matches:
        return []

    blocks: list[dict[str, Any]] = []
    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(cleaned_text)
        article_ref = match.group(1)
        article_ref = re.sub(r"\s+", "", article_ref)
        block_text = cleaned_text[start:end].strip()
        if not block_text:
            continue
        first_line = block_text.splitlines()[0].strip()
        title = first_line
        if first_line.lower().startswith(article_ref.lower()):
            title = first_line[len(article_ref) :].strip(" .:-")
        blocks.append(
            {
                "article_ref": article_ref,
                "title": title,
                "text": block_text,
            }
        )
    return blocks


def _subchunk_block(
    block_text: str,
    *,
    chunk_size: int = 900,
    overlap: int = 140,
) -> list[str]:
    if len(block_text) <= chunk_size:
        return [block_text.strip()]

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", block_text) if p.strip()]
    if not paragraphs:
        paragraphs = [block_text.strip()]

    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current.strip())
        if len(para) <= chunk_size:
            current = para
            continue
        start = 0
        while start < len(para):
            end = min(start + chunk_size, len(para))
            piece = para[start:end].strip()
            if piece:
                chunks.append(piece)
            if end >= len(para):
                break
            start = max(0, end - overlap)
        current = ""
    if current:
        chunks.append(current.strip())
    return chunks


def chunk_regulation_text(
    text: str,
    *,
    source_name: str = "",
    chunk_size: int = 900,
    overlap: int = 140,
) -> list[dict[str, Any]]:
    cleaned = clean_regulation_text(text)
    if not cleaned:
        return []

    section_letter = _extract_section_letter(source_name, cleaned)
    section_title = _extract_section_title(cleaned, fallback_letter=section_letter)
    document_type = "regulation_pdf"
    article_blocks = _iter_article_blocks(cleaned)

    structured_chunks: list[dict[str, Any]] = []
    if article_blocks:
        chunk_index = 0
        for block in article_blocks:
            subchunks = _subchunk_block(block["text"], chunk_size=chunk_size, overlap=overlap)
            for part_index, chunk in enumerate(subchunks):
                structured_chunks.append(
                    {
                        "text": chunk,
                        "section": section_title,
                        "section_letter": section_letter,
                        "article_ref": block["article_ref"],
                        "title": block["title"],
                        "document_type": document_type,
                        "chunk_index": chunk_index,
                        "part_index": part_index,
                    }
                )
                chunk_index += 1
        return structured_chunks

    fallback_chunks = _subchunk_block(cleaned, chunk_size=chunk_size, overlap=overlap)
    return [
        {
            "text": chunk,
            "section": section_title,
            "section_letter": section_letter,
            "article_ref": "",
            "title": "",
            "document_type": document_type,
            "chunk_index": idx,
            "part_index": 0,
        }
        for idx, chunk in enumerate(fallback_chunks)
    ]


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 140) -> list[str]:
    return [chunk["text"] for chunk in chunk_regulation_text(text, chunk_size=chunk_size, overlap=overlap)]
