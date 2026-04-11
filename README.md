# F1 Command

A grounded Formula 1 assistant built around two ideas:
- answer **FIA 2026 regulation** questions from indexed rulebook PDFs
- answer **current F1 questions** from validated official web sources

This project is designed to feel like a product, not just a demo. It combines article-aware RAG, official-source web retrieval, streaming answers, and explanation modes for different audiences.

## What It Does
- Explains FIA 2026 regulations from indexed PDFs
- Handles exact article lookups like `C5.4.3`
- Answers current F1 questions from official web sources
- Supports two explanation styles:
  - `Casual Fan`
  - `Deep Technical`
- Streams both the answer and the visible “thinking” line in the UI
- Refuses to guess race results, penalties, or steward reasons when official evidence is weak

## Why This Project Is Interesting
Most sports bots sound good until they hallucinate.
This project is built around the opposite goal:
- retrieve first
- validate evidence
- only then answer

That makes it a stronger example of grounded AI engineering than a generic chatbot wrapper.

## Architecture
The app has three main layers.

### 1. Regulation RAG
Used for FIA 2026 rulebook questions.

Key ideas:
- regulation PDFs are cleaned and chunked by article structure
- article refs like `C5.4.3` are preserved
- exact article queries get a deterministic retrieval path
- broader regulation questions use vector retrieval over article-aware chunks

Main files:
- `/Users/hitesh/Downloads/F1 agentic/api/app/pdf_utils.py`
- `/Users/hitesh/Downloads/F1 agentic/api/app/ingest.py`
- `/Users/hitesh/Downloads/F1 agentic/api/app/weaviate_client.py`
- `/Users/hitesh/Downloads/F1 agentic/api/app/agent.py`

### 2. Official Web Retrieval
Used for current F1 questions.

Key ideas:
- official domains only
- Tavily retrieves candidates
- results are validated before generation
- the model is not allowed to guess race results or steward logic from weak sources

Main file:
- `/Users/hitesh/Downloads/F1 agentic/api/app/web_tool.py`

### 3. Thin Orchestration Layer
Used to choose whether a question should go to:
- regulation RAG
- web retrieval
- hybrid mode

Main files:
- `/Users/hitesh/Downloads/F1 agentic/api/app/planner.py`
- `/Users/hitesh/Downloads/F1 agentic/api/app/orchestrator.py`
- `/Users/hitesh/Downloads/F1 agentic/api/app/main.py`

## Stack
- `FastAPI` for the backend API
- `Weaviate` for vector storage
- `Ollama` for generation and embeddings
- `Qwen 3 4B Instruct` for answering/planning
- `nomic-embed-text` for embeddings
- `Tavily` for live search over official sources
- plain `HTML/CSS/JS` frontend with streaming UI

## Explanation Modes
The UI supports two answer styles.

### Casual Fan
Best for:
- clear, natural explanations
- people who want the “why it matters” version
- lighter technical load

Example:
- `Why do the cars sound different now?`

### Deep Technical
Best for:
- engineering-style explanations
- procedure/mechanism details
- regulation-heavy topics

Example:
- `Explain the 50/50 power split`

## Reliability Features
These are the strongest engineering parts of the project.

- Article-aware chunking instead of naive fixed-size chunking
- Exact article lookup for regulation references
- Official-domain-only web retrieval
- `search -> validate -> answer` pipeline for current-info questions
- Safe fallback when evidence is weak
- Streaming answer UI with visible reasoning state
- Background ingest for better UX
- Diagnostics for index coverage and ingest status

## Running It
### Prerequisites
- Docker Desktop
- Ollama running locally
- models pulled locally:
  - `qwen3:4b-instruct`
  - `nomic-embed-text`
- Tavily API key in `.env`

### Start the app
```bash
cp .env.example .env
docker compose up --build -d
```

### Open the UI
[http://localhost:4000/ui](http://localhost:4000/ui)

## Ingest Regulations
```bash
curl -s -X POST http://localhost:4000/ingest/regulations \
  -H "Content-Type: application/json" \
  -d '{"rebuild":true}'
```

The ingest now runs in the background.

## Example Questions
### Regulation questions
- `Explain Article C5.4.3`
- `Explain Article C3.3.1 in practical terms`
- `What do the 2026 sporting regulations say about curfew rules?`

### Current-info questions
- `Why do the cars sound different now?`
- `Why did Max get a penalty?`
- `Who won the Japanese Grand Prix?`

### Hybrid questions
- `How do the 2026 power unit rules compare with what teams are saying publicly?`

## API Endpoints
### Main ask route
```bash
curl -s -X POST http://localhost:4000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"Why do the cars sound different now?","mode":"auto","explanationMode":"casual_fan","includeSources":true}'
```

### Regulation-only route
```bash
curl -s -X POST http://localhost:4000/rag/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"Explain Article C5.4.3","includeSources":true}'
```

### Diagnostics
- `GET /diagnostics/index`
- `GET /diagnostics/article/{article_ref}`
- `GET /diagnostics/ingest`

## Good Resume Framing
If you describe this project on a resume or portfolio, focus on:
- grounded AI instead of generic chatbot behavior
- validation before generation
- exact article retrieval and document-structure-aware chunking
- streaming UX and explanation modes
- safety against hallucinated sports facts

## RAGAS Eval
A lightweight RAGAS eval setup is included for the regulation RAG path.

Files:
- `/Users/hitesh/Downloads/F1 agentic/api/evals/ragas_regulation_set.jsonl`
- `/Users/hitesh/Downloads/F1 agentic/api/scripts/eval_ragas.py`
- `/Users/hitesh/Downloads/F1 agentic/api/requirements-eval.txt`

Why it is separate:
- keeps the production app dependencies smaller
- lets you evaluate without destabilizing the main runtime

Typical flow:
```bash
pip install -r api/requirements-eval.txt
python3 api/scripts/eval_ragas.py
```

It writes:
- `/Users/hitesh/Downloads/F1 agentic/api/evals/results/ragas_eval.csv`
- `/Users/hitesh/Downloads/F1 agentic/api/evals/results/ragas_eval_summary.json`

## Suggested Demo Flow
1. `Explain Article C5.4.3`
2. switch from `Casual Fan` to `Deep Technical`
3. `Why do the cars sound different now?`
4. `Why did Max get a penalty?`
5. show source cards and the visible thinking/streaming behavior

## Current Status
This is a strong wrap-up point for the project:
- regulation RAG is solid enough to demo
- current-info retrieval is source-validated
- UI feels like a real product
- the codebase is much cleaner than the earlier experimental multi-agent version
