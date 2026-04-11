import json
from pathlib import Path
from threading import Thread

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.agent import rag_answer, rag_stream
from app.conversation_flow import contextualize_question, ensure_conversation_id, remember_turn
from app.diagnostics import article_diagnostics, index_diagnostics, ingest_running, ingest_status
from app.ingest import ingest_all
from app.orchestrator import ask, ask_stream

app = FastAPI(title="F1 Regulation RAG API")
UI_DIR = Path("/app/ui")
app.mount("/ui/assets", StaticFiles(directory=str(UI_DIR)), name="ui-assets")


class QuestionRequest(BaseModel):
    question: str
    topK: int | None = None
    includeSources: bool = True
    mode: str | None = "auto"
    explanationMode: str | None = "casual_fan"
    conversationId: str | None = None


class IngestRequest(BaseModel):
    rebuild: bool = False


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/ui")
@app.get("/ui/")
def ui():
    return FileResponse(str(UI_DIR / "index.html"))


@app.post("/ingest/regulations")
def ingest(req: IngestRequest):
    try:
        if ingest_running():
            return {"ok": True, "started": False, "message": "Ingest already running.", "data": ingest_status()}

        def _run_ingest() -> None:
            ingest_all(rebuild=req.rebuild)

        Thread(target=_run_ingest, daemon=True).start()
        return {"ok": True, "started": True, "message": "Ingest started in background.", "data": ingest_status()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/rag/ask")
def rag(req: QuestionRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question is required")
    try:
        data = rag_answer(req.question.strip(), top_k=req.topK or 4, explanation_mode=req.explanationMode or "casual_fan")
        if req.includeSources:
            return data
        return {"answer": data.get("answer"), "sources_preview": data.get("sources_preview", [])}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/rag/ask/stream")
def rag_stream_route(req: QuestionRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question is required")
    try:
        return StreamingResponse(
            rag_stream(req.question.strip(), top_k=req.topK or 4, explanation_mode=req.explanationMode or "casual_fan"),
            media_type="application/x-ndjson",
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/ask")
def ask_route(req: QuestionRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question is required")
    try:
        conversation_id = ensure_conversation_id(req.conversationId)
        resolved_question = contextualize_question(req.question.strip(), conversation_id)
        data = ask(resolved_question, mode=req.mode or "auto", top_k=req.topK or 4, explanation_mode=req.explanationMode or "casual_fan")
        remember_turn(conversation_id, req.question.strip(), data.get("answer", ""))
        data["conversation_id"] = conversation_id
        data["resolved_question"] = resolved_question
        if req.includeSources:
            return data
        return {"answer": data.get("answer"), "mode_used": data.get("mode_used"), "reasoning_summary": data.get("reasoning_summary"), "conversation_id": conversation_id}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/ask/stream")
def ask_stream_route(req: QuestionRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question is required")
    try:
        conversation_id = ensure_conversation_id(req.conversationId)
        resolved_question = contextualize_question(req.question.strip(), conversation_id)

        def _stream():
            answer_parts: list[str] = []
            yield json.dumps({"type": "conversation", "conversation_id": conversation_id, "resolved_question": resolved_question}) + "\n"
            for line in ask_stream(resolved_question, mode=req.mode or "auto", top_k=req.topK or 4, explanation_mode=req.explanationMode or "casual_fan"):
                try:
                    payload = json.loads(line)
                except Exception:
                    payload = None
                if isinstance(payload, dict) and payload.get("type") == "answer":
                    answer_parts.append(payload.get("delta", ""))
                yield line
            remember_turn(conversation_id, req.question.strip(), "".join(answer_parts).strip())

        return StreamingResponse(_stream(), media_type="application/x-ndjson")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/diagnostics/index")
def diagnostics_index():
    return {"ok": True, "data": index_diagnostics()}


@app.get("/diagnostics/article/{article_ref}")
def diagnostics_article(article_ref: str):
    return {"ok": True, "data": article_diagnostics(article_ref)}


@app.get("/diagnostics/ingest")
def diagnostics_ingest():
    return {"ok": True, "data": ingest_status()}
