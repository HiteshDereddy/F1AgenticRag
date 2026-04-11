import json
import pathlib
import sys

sys.path.append("api")

from app.pdf_utils import ARTICLE_REF_RE, clean_regulation_text, chunk_regulation_text, pdf_to_text


def audit_pdf(pdf_path: pathlib.Path) -> dict:
    raw_text = pdf_to_text(str(pdf_path))
    cleaned = clean_regulation_text(raw_text)

    raw_refs: list[str] = []
    seen_raw: set[str] = set()
    for match in ARTICLE_REF_RE.finditer(cleaned):
        ref = match.group(1).upper()
        if ref not in seen_raw:
            seen_raw.add(ref)
            raw_refs.append(ref)

    chunks = chunk_regulation_text(cleaned, source_name=pdf_path.name)
    chunk_refs: list[str] = []
    seen_chunk: set[str] = set()
    for chunk in chunks:
        ref = (chunk.get("article_ref") or "").upper()
        if ref and ref not in seen_chunk:
            seen_chunk.add(ref)
            chunk_refs.append(ref)

    missing = [ref for ref in raw_refs if ref not in seen_chunk]
    extra = [ref for ref in chunk_refs if ref not in seen_raw]

    return {
        "file": pdf_path.name,
        "raw_unique_refs": len(raw_refs),
        "chunk_unique_refs": len(chunk_refs),
        "missing_count": len(missing),
        "extra_count": len(extra),
        "missing_refs": missing[:50],
        "extra_refs": extra[:50],
        "ok": not missing and not extra,
    }


def main() -> int:
    base = pathlib.Path("regulations")
    pdfs = sorted([path for path in base.iterdir() if path.suffix.lower() == ".pdf"])
    report = [audit_pdf(pdf) for pdf in pdfs]
    print(json.dumps(report, indent=2))
    return 0 if all(item["ok"] for item in report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
