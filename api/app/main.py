from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Literal

from app.agent import rag_answer, web_answer, combined_answer
from app.crew_agent import crew_answer, CrewUnavailableError
from app.ingest import ingest_all
from app.router import classify_intent
from app.weaviate_client import ensure_schema

app = FastAPI(title="F1 Agentic RAG API")
UI_DIR = Path("/app/ui")
app.mount("/ui/assets", StaticFiles(directory=str(UI_DIR)), name="ui-assets")


class QuestionRequest(BaseModel):
    question: str
    topK: int | None = None
    maxResults: int | None = None
    includeSources: bool = False
    mode: Literal["auto", "rag", "web", "combined"] = "auto"
    strictDomains: bool = False
    includeFanContext: bool = False
    debug: bool = False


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
        ensure_schema(rebuild=req.rebuild)
        data = ingest_all(rebuild=req.rebuild)
        return {"ok": True, "data": data}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/rag/ask")
def rag(req: QuestionRequest):
    if not req.question:
        raise HTTPException(status_code=400, detail="question is required")
    try:
        data = rag_answer(req.question, top_k=req.topK or 6)
        if req.includeSources:
            return data
        return {
            "answer": data.get("answer"),
            "sources_preview": data.get("sources_preview", []),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/web/ask")
def web(req: QuestionRequest):
    if not req.question:
        raise HTTPException(status_code=400, detail="question is required")
    try:
        data = web_answer(
            req.question,
            max_results=req.maxResults or 5,
            strict_domains=req.strictDomains,
            include_fan_context=req.includeFanContext,
        )
        if req.includeSources:
            return data
        return {
            "answer": data.get("answer"),
            "sources_preview": data.get("sources_preview", []),
            "fan_context_preview": data.get("fan_context_preview", []),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/agent/ask")
def agent(req: QuestionRequest):
    if not req.question:
        raise HTTPException(status_code=400, detail="question is required")
    try:
        if req.mode == "auto":
            intent, mode, reason = classify_intent(req.question)
        else:
            intent, reason = "manual", "mode set explicitly by caller"
            mode = req.mode
        data = combined_answer(
            req.question,
            mode=mode,
            strict_domains=req.strictDomains,
            include_fan_context=req.includeFanContext,
        )
        if req.includeSources:
            data["routing"] = {"intent": intent, "mode_selected": mode, "reason": reason}
            return data
        return {
            "answer": data.get("answer"),
            "sources_preview": data.get("sources_preview", {}),
            "fan_context_preview": data.get("fan_context_preview", []),
            "routing": {"intent": intent, "mode_selected": mode, "reason": reason},
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/crew/ask")
def crew(req: QuestionRequest):
    if not req.question:
        raise HTTPException(status_code=400, detail="question is required")
    try:
        if req.mode == "auto":
            intent, mode, reason = classify_intent(req.question)
        else:
            intent, reason = "manual", "mode set explicitly by caller"
            mode = req.mode
        data = crew_answer(
            req.question,
            include_sources=req.includeSources,
            include_debug=req.debug,
            mode=mode,
            strict_domains=req.strictDomains,
            include_fan_context=req.includeFanContext,
        )
        base = {
            "answer": data.get("answer"),
            "routing": {"intent": intent, "mode_selected": mode, "reason": reason},
        }
        if req.includeSources:
            base["sources_preview"] = data.get("sources_preview", {})
        if req.debug:
            base["debug"] = data.get("debug", {})
        return base
    except CrewUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
