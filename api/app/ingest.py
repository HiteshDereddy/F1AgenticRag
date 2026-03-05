import os
import pathlib

from dotenv import load_dotenv

from app.ollama_client import embed_text
from app.pdf_utils import pdf_to_text, chunk_text
from app.weaviate_client import ensure_schema, upsert_chunk

load_dotenv()

REG_DIR = os.getenv("REGULATIONS_DIR", "/data/regulations")


def ingest_all(rebuild: bool = False) -> dict:
    ensure_schema(rebuild=rebuild)
    base = pathlib.Path(REG_DIR)
    pdfs = [p for p in base.iterdir() if p.suffix.lower() == ".pdf"]

    total = 0
    per_file = {}
    for pdf in pdfs:
        text = pdf_to_text(str(pdf))
        chunks = chunk_text(text)
        for idx, chunk in enumerate(chunks):
            vector = embed_text(chunk)
            section = ""
            if "[" in pdf.name and "]" in pdf.name:
                section = pdf.name.split("[")[1].split("]")[0]
            upsert_chunk(
                text=chunk,
                source=pdf.name,
                section=section,
                chunk_index=idx,
                vector=vector,
            )
            total += 1
        per_file[pdf.name] = len(chunks)
    return {"total_chunks": total, "per_file": per_file}
