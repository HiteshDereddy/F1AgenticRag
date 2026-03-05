# F1 Agentic RAG (FIA 2026 Regulations + F1 Web News)

This project builds an industry-style local stack (Python-first):
- **Weaviate** for vector storage
- **FastAPI** for RAG + agent endpoints
- **Ollama** (host) for LLM + embeddings
- **Tavily** for live web search
- **CrewAI** for agentic routing/composition

## Prereqs
- Docker Desktop
- Ollama running on your host machine
- Models:
  - `llama3.2:3b-instruct-q5`
  - `nomic-embed-text`

## Setup
1. Copy env file:
```bash
cp .env.example .env
```
2. Put your Tavily key in `.env`.
3. Start services:
```bash
docker compose up --build
```

## Ingest FIA Regulations
```bash
curl -X POST http://localhost:4000/ingest/regulations \
  -H "Content-Type: application/json" \
  -d '{"rebuild": true}'
```

## RAG Query
```bash
curl -X POST http://localhost:4000/rag/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What are the 2026 F1 power unit cost cap limits?"}'
```

## Web News Query
```bash
curl -X POST http://localhost:4000/web/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"Latest F1 news about 2026 regulations"}'
```

## Web Query (strict allowed domains)
```bash
curl -X POST http://localhost:4000/web/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"Latest Red Bull reserve driver update","strictDomains":true}'
```

## Combined Agent Query
```bash
curl -X POST http://localhost:4000/agent/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"Explain 2026 aero rules and any recent updates"}'
```

## Agent mode control
```bash
curl -X POST http://localhost:4000/agent/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What does Section C cover?","mode":"rag"}'
```
Modes: `auto`, `rag`, `web`, `combined`.
In `auto`, responses include `routing`:
- `intent`: `regulations_only` | `web_news_only` | `mixed`
- `mode_selected`: final mode used
- `reason`: short routing rationale

## CrewAI Agent Query
```bash
curl -X POST http://localhost:4000/crew/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What changed for 2026 engines and any latest F1 updates?"}'
```

## CrewAI mode control
```bash
curl -X POST http://localhost:4000/crew/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"Who is Red Bull reserve driver?","mode":"web","strictDomains":true}'
```

## Optional CrewAI model override
If needed, set in `.env`:
```env
CREWAI_LLM=ollama/llama3.2:3b-instruct-q6_K
```

## Preferred web sources
To prioritize official/news sources for web answers, set:
```env
WEB_SOURCE_DOMAINS=formula1.com,fia.com,bigdataf1.com
```
`/web/ask`, `/agent/ask`, and `/crew/ask` then prefer these domains via Tavily.

## Notes
- Regulations PDFs live in `regulations/` and are mounted read‑only into the API container.
- If ingestion fails, check Ollama is reachable at `OLLAMA_HOST`.

## Quick Eval (Regression Smoke Test)
Run a fixed 4-case check (combined compare, web status, rag article, non-2026 guard):
```bash
python3 api/scripts/eval_smoke.py
```
It exits non-zero if any check fails.
