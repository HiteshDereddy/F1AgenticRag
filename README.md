# F1 Agentic RAG

F1 Agentic RAG is a grounded Formula 1 assistant that combines two retrieval systems:
- a regulation-focused RAG pipeline over the FIA 2026 Formula 1 rulebooks
- a live web retrieval pipeline for current F1 questions using official sources

The goal of the project is not to build a generic chatbot. The goal is to build an assistant that can answer Formula 1 questions with traceable evidence, avoid common sports-bot hallucinations, and adapt its explanations to different audiences.

## Problem
Formula 1 questions usually fall into two very different categories:
- static questions about regulations, articles, and technical rules
- dynamic questions about current events, race weekends, penalties, drivers, and teams

A single naive chat model handles both badly:
- regulation answers become vague because the model is guessing instead of retrieving article text
- current-info answers drift into misinformation because the model blends stale or weak sources

This project solves that by separating the two jobs:
- regulations are answered from indexed FIA PDFs
- current questions are answered from validated official web evidence

## Disclaimer
This is an unofficial educational project. It is not affiliated with, endorsed by, or sponsored by Formula 1, the FIA, or Formula One Licensing B.V.

The names `F1`, `Formula 1`, and `FIA` are used descriptively to explain the domain and the source material used by the application. Official logos, branding assets, and trade dress are not included in this repository.

## Features
- Article-aware RAG over FIA 2026 regulation PDFs
- Exact regulation reference handling such as `C5.4.3`
- Official-source live retrieval for current F1 questions
- Validation gate before generation for results, penalties, and other high-risk sports facts
- Multi-turn conversation continuity with LangChain-backed history
- Two explanation styles:
  - `Casual Fan`
  - `Deep Technical`
- Streaming chat UI with visible reasoning status
- Background regulation ingest
- Lightweight diagnostics and RAGAS evaluation setup

## System Design
The application has four main parts.

### 1. Regulation RAG
The regulation pipeline is built for FIA 2026 PDFs.

Key ideas:
- regulation PDFs are cleaned before chunking
- chunking is article-aware rather than fixed-size only
- article references like `C5.4.3` are preserved deterministically
- exact article questions use a direct path instead of relying only on semantic retrieval
- broader regulation questions use vector retrieval over structured article chunks

Main files:
- `/Users/hitesh/Downloads/F1 agentic/api/app/pdf_utils.py`
- `/Users/hitesh/Downloads/F1 agentic/api/app/ingest.py`
- `/Users/hitesh/Downloads/F1 agentic/api/app/weaviate_client.py`
- `/Users/hitesh/Downloads/F1 agentic/api/app/agent.py`

### 2. Official Web Retrieval
The web pipeline handles current F1 questions.

Key ideas:
- only official domains are preferred
- web retrieval is treated as an evidence source, not as the answer itself
- sources are validated before generation
- if the evidence is weak, the system abstains instead of guessing

This is especially important for queries like:
- race winners
- penalties
- steward decisions
- current season facts

Main file:
- `/Users/hitesh/Downloads/F1 agentic/api/app/web_tool.py`

### 3. Thin Orchestration Layer
A small planner chooses which capability to use:
- `rag_regulations`
- `web_current_info`
- `hybrid`

This keeps the project simple enough to reason about while still supporting mixed questions.

Main files:
- `/Users/hitesh/Downloads/F1 agentic/api/app/planner.py`
- `/Users/hitesh/Downloads/F1 agentic/api/app/orchestrator.py`
- `/Users/hitesh/Downloads/F1 agentic/api/app/main.py`

### 4. Conversation Memory
The assistant supports follow-up questions through message history and contextualization.

Key ideas:
- conversation IDs are maintained per chat thread
- short or ambiguous follow-ups are rewritten into standalone questions when needed
- this improves continuity without replacing the grounded retrieval layer

Main file:
- `/Users/hitesh/Downloads/F1 agentic/api/app/conversation_flow.py`

## Tech Stack
- `FastAPI` for the backend API
- `Weaviate` for vector storage
- `Ollama` for local generation and embeddings
- `qwen3:4b-instruct` for generation
- `nomic-embed-text` for embeddings
- `Tavily` for web retrieval
- `LangChain Core` for conversation history flow
- plain `HTML`, `CSS`, and `JavaScript` for the UI

## Repository Structure
```text
.
├── README.md
├── docker-compose.yml
├── regulations/
├── api/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── requirements-eval.txt
│   ├── app/
│   │   ├── agent.py
│   │   ├── conversation_flow.py
│   │   ├── diagnostics.py
│   │   ├── ingest.py
│   │   ├── main.py
│   │   ├── ollama_client.py
│   │   ├── orchestrator.py
│   │   ├── pdf_utils.py
│   │   ├── planner.py
│   │   ├── weaviate_client.py
│   │   └── web_tool.py
│   ├── evals/
│   │   └── ragas_regulation_set.jsonl
│   ├── scripts/
│   │   ├── audit_chunking.py
│   │   └── eval_ragas.py
│   └── ui/
│       ├── app.js
│       ├── index.html
│       └── styles.css
```

## Setup
### Prerequisites
- Docker Desktop
- Ollama running locally
- the following Ollama models pulled locally:
  - `qwen3:4b-instruct`
  - `nomic-embed-text`
- a Tavily API key

### 1. Configure environment
Copy the environment template and fill in your Tavily key.

```bash
cd '/Users/hitesh/Downloads/F1 agentic'
cp .env.example .env
```

Relevant variables in `/Users/hitesh/Downloads/F1 agentic/.env`:
- `OLLAMA_HOST`
- `OLLAMA_CHAT_MODEL`
- `OLLAMA_EMBED_MODEL`
- `TAVILY_API_KEY`

### 2. Download the regulation PDFs yourself
The repository does not need to redistribute FIA regulation PDFs. Download the relevant regulation documents yourself from the official FIA regulations page and place them in `/Users/hitesh/Downloads/F1 agentic/regulations`.

Official source:
- [FIA Regulations Portal](https://www.fia.com/regulation/category/110)

The app expects the PDFs to be present in the local `regulations/` folder before ingest.

### 3. Start the stack
```bash
docker compose up --build -d
```

This starts:
- Weaviate on port `8080`
- the API on port `4000`

### 4. Ingest the regulations
```bash
curl -s -X POST http://localhost:4000/ingest/regulations \
  -H "Content-Type: application/json" \
  -d '{"rebuild":true}'
```

The ingest runs in the background.

### 5. Open the UI
- [http://localhost:4000/ui](http://localhost:4000/ui)

## How To Use
### Regulation questions
Examples:
- `Explain Article C5.4.3`
- `Explain Article C3.3.1 in practical terms`
- `What do the 2026 sporting regulations say about curfew rules?`

### Current-info questions
Examples:
- `Why do the cars sound different now?`
- `Why did Max get a penalty?`
- `Who won the Japanese Grand Prix?`

### Hybrid questions
Examples:
- `How do the 2026 power unit rules compare with what teams are saying publicly?`

### Explanation modes
The UI supports two explanation modes:
- `Casual Fan`: simpler, less jargon-heavy explanations
- `Deep Technical`: mechanism-heavy, engineering-style explanations

## API
### Unified route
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

### Streaming route
```bash
curl -N -X POST http://localhost:4000/ask/stream \
  -H "Content-Type: application/json" \
  -d '{"question":"Why do the cars sound different now?","mode":"auto","explanationMode":"casual_fan","includeSources":true}'
```

### Diagnostics
- `GET /diagnostics/index`
- `GET /diagnostics/article/{article_ref}`
- `GET /diagnostics/ingest`

## Reproducibility
This section explains how to reproduce the main behavior of the project.

### Reproduce regulation retrieval
1. Start the stack.
2. Rebuild the regulation index.
3. Ask an exact article question such as:
   - `Explain Article C5.4.3`
4. Verify that the answer includes evidence from the FIA 2026 PDFs.

### Reproduce current-info retrieval
1. Keep the stack running.
2. Ask a current F1 question such as:
   - `Why do the cars sound different now?`
3. Verify that the answer uses official web evidence.
4. Try a risky sports-fact query such as:
   - `Why did Max get a penalty?`
5. If official evidence is weak, the system should abstain rather than invent a reason.

### Reproduce multi-turn continuity
1. Ask a first question through `/ask` or the UI.
2. Ask a follow-up in the same conversation.
3. Verify that the returned `conversation_id` is preserved and the assistant carries context forward.

## Evaluation
A lightweight RAGAS setup is included for the regulation RAG path.

Files:
- `/Users/hitesh/Downloads/F1 agentic/api/evals/ragas_regulation_set.jsonl`
- `/Users/hitesh/Downloads/F1 agentic/api/scripts/eval_ragas.py`
- `/Users/hitesh/Downloads/F1 agentic/api/requirements-eval.txt`

### Create a clean eval environment
```bash
cd '/Users/hitesh/Downloads/F1 agentic/api'
python3 -m venv .venv-eval
source .venv-eval/bin/activate
pip install -r requirements-eval.txt
```

### Run the evaluation
Make sure the main API is already running on `http://localhost:4000`, then run:

```bash
python3 scripts/eval_ragas.py
```

The script:
1. loads the small regulation evaluation set
2. calls the running `/rag/ask` API
3. collects answers and retrieved contexts
4. scores them with RAGAS

Outputs:
- `/Users/hitesh/Downloads/F1 agentic/api/evals/results/ragas_eval.csv`
- `/Users/hitesh/Downloads/F1 agentic/api/evals/results/ragas_eval_summary.json`

## Design Decisions
### Why separate regulation and web retrieval?
Because the failure modes are different.
- regulation questions benefit from deterministic document retrieval
- current-info questions need freshness and source validation

### Why validate web sources before generation?
Because F1 users care a lot about factual accuracy. A fluent but unsupported answer about a winner or penalty is worse than saying the evidence is insufficient.

### Why keep the planner thin?
Because a small, debuggable routing layer is easier to trust than a complicated multi-agent graph for a project of this size.

## Limitations
- current-info quality depends on official web coverage and search quality
- local Ollama inference makes evaluation and generation slower than hosted APIs
- the RAGAS evaluation set is intentionally small and should be expanded for broader benchmarking
- regulation ingest quality still depends on PDF extraction quality

## Demo Flow
A good demo sequence is:
1. `Explain Article C5.4.3`
2. switch between `Casual Fan` and `Deep Technical`
3. `Why do the cars sound different now?`
4. `Why did Max get a penalty?`
5. ask a follow-up question in the same conversation

## License
Add your preferred license here if you plan to publish the project openly.
