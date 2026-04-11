import os
import pathlib

from dotenv import load_dotenv

from app.diagnostics import begin_ingest, finish_ingest, update_ingest_chunks, update_ingest_file
from app.ollama_client import embed_texts
from app.pdf_utils import chunk_regulation_text, pdf_to_text
from app.weaviate_client import ensure_schema, upsert_chunk

load_dotenv()

REG_DIR = os.getenv("REGULATIONS_DIR", "/data/regulations")
EMBED_BATCH_SIZE = int(os.getenv("INGEST_EMBED_BATCH_SIZE", "24"))


def ingest_all(rebuild: bool = False) -> dict:
    ensure_schema(rebuild=rebuild)
    base = pathlib.Path(REG_DIR)
    pdfs = [p for p in base.iterdir() if p.suffix.lower() == ".pdf"]
    begin_ingest(total_files=len(pdfs))

    total = 0
    per_file = {}
    try:
        for file_index, pdf in enumerate(pdfs, start=1):
            text = pdf_to_text(str(pdf))
            chunks = chunk_regulation_text(text, source_name=pdf.name)
            update_ingest_file(pdf.name, processed_files=file_index - 1, total_chunks=total + len(chunks))

            for start in range(0, len(chunks), EMBED_BATCH_SIZE):
                batch = chunks[start : start + EMBED_BATCH_SIZE]
                vectors = embed_texts([chunk["text"] for chunk in batch])
                if len(vectors) != len(batch):
                    raise RuntimeError(f"Embedding batch mismatch while ingesting {pdf.name}")

                for chunk, vector in zip(batch, vectors):
                    upsert_chunk(
                        text=chunk["text"],
                        source=pdf.name,
                        section=chunk["section"],
                        chunk_index=chunk["chunk_index"],
                        vector=vector,
                        section_letter=chunk["section_letter"],
                        article_ref=chunk["article_ref"],
                        title=chunk["title"],
                        document_type=chunk["document_type"],
                        part_index=chunk["part_index"],
                    )
                    total += 1
                    update_ingest_chunks(total)

            per_file[pdf.name] = len(chunks)
            update_ingest_file(pdf.name, processed_files=file_index, total_chunks=total)
        result = {"total_chunks": total, "per_file": per_file}
        finish_ingest(result=result)
        return result
    except Exception as exc:
        finish_ingest(error=str(exc))
        raise
