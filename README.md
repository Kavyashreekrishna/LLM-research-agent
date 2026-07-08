# LLM Research Assistant

A tool-using research agent built on **LangChain 1.x / LangGraph** and **Claude**. It answers questions
by reasoning over an ingested PDF knowledge base, calling a calculator tool for arithmetic, and
(optionally) searching the web — while keeping a sliding-window conversation memory per session.

This goes beyond prompt engineering: it demonstrates agentic tool orchestration, retrieval grounding,
and stateful multi-turn conversation, served as a production-style FastAPI application.

## Why this exists

Most "GenAI" demos are a single prompt-response call. A research assistant needs to **decide** whether
a question requires searching documents, doing math, or just answering from context — and to **remember**
what was already discussed. This repo implements that decision loop explicitly and tests it offline.

## Architecture

```mermaid
flowchart TD
    U[User] -->|question| API[FastAPI /chat]
    API --> MEM[Session Memory Store]
    MEM -->|chat history| AGENT[LangGraph Tool-Calling Agent]
    AGENT -->|reasons: which tool?| LLM[Claude via ChatAnthropic]
    LLM -->|tool_calls| AGENT
    AGENT -->|pdf_knowledge_search| PDF[Chroma Vector Store]
    AGENT -->|calculator| CALC[Safe Arithmetic Tool]
    AGENT -->|web_search optional| WEB[Tavily / stub]
    PDF -->|top-k chunks + source/page| AGENT
    AGENT -->|final answer + citations| API
    API -->|answer| U

    subgraph Ingestion [Offline Ingestion Pipeline]
        DOCS[PDFs in data/pdfs] --> SPLIT[Recursive Text Splitter]
        SPLIT --> EMB[MiniLM Embeddings]
        EMB --> PDF
    end
```

**Flow:** a question hits `/chat` → prior turns are pulled from that session's memory → the LangGraph
agent (Claude) decides whether to call `pdf_knowledge_search`, `calculator`, or answer directly → tool
results are fed back to Claude → the final grounded answer (with source + page citations) returns to
the user, and the turn is appended to memory.

## Features

- **Agentic tool use**: LangChain 1.x `create_agent` tool-calling loop, not a single scripted chain
- **RAG-grounded answers**: Chroma vector store over MiniLM embeddings, source + page cited per passage
- **Safe calculator tool**: AST-based expression evaluator (no `eval()`)
- **Optional web search**: pluggable Tavily tool, disabled by default, falls back to a stub
- **Per-session memory**: bounded sliding-window buffer, isolated by `session_id`
- **Clean architecture**: `ingest → tools → agent → api` layers, dependency injection throughout
- **Offline test suite**: 16 passing tests using a scripted fake chat model — no API calls or model
  downloads required to run CI
- **Lint-clean**: `ruff check` passes with zero warnings
- **Containerized**: Dockerfile + docker-compose with a health check
- **CI**: GitHub Actions runs lint, tests with coverage, and a Docker build on every push

## Project layout

```
app/
  config.py       Settings via env vars (dependency-injection entry point)
  ingest.py       PDF loading, chunking, embedding, Chroma persistence (lazy heavy imports)
  memory.py       ConversationMemory + SessionMemoryStore
  agent.py        Agent graph construction (build_llm, build_agent_executor, ResearchAgent)
  tools/
    pdf_search.py     Retrieval tool over the vector store
    calculator.py     Safe arithmetic tool
    web_search.py     Optional web search tool (Tavily) with stub fallback
  main.py         CLI: `ingest` and `chat` subcommands
  api.py          FastAPI app: POST /chat, POST /sessions/{id}/reset, GET /health
tests/            16 offline, mocked tests (agent, tools, memory, ingest)
.github/workflows/ci.yml
Dockerfile
docker-compose.yml
```

## Quickstart

```bash
git clone <this-repo>
cd llm-research-agent
cp .env.example .env      # add your ANTHROPIC_API_KEY
pip install -r requirements-dev.txt

# Drop PDFs into data/pdfs/, then ingest them
python -m app.main ingest

# Chat from the CLI
python -m app.main chat

# Or run the API
uvicorn app.api:app --reload
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"session_id": "demo", "message": "What does the report say about flood risk?"}'
```

Or with Docker:

```bash
docker compose up --build
```

## Testing

```bash
pytest -q --cov=app
ruff check app tests
```

Tests run fully offline: a `ScriptedToolCallingChatModel` test double (see `tests/fakes.py`) replays
canned `AIMessage` sequences — including tool-call turns — so the agent loop, memory threading, and
tool wiring are all exercised without hitting the Anthropic API or downloading embedding models.

## Design notes

- **Lazy imports in `ingest.py`**: `chromadb` and `sentence-transformers` are only imported inside the
  functions that need them, keeping `import app.ingest` cheap for modules that just need type hints or
  for fast test collection.
- **Dependency injection**: `Settings`, the LLM, the vector store, and tools are all constructed via
  factory functions and passed in explicitly, rather than imported as globals — this is what makes the
  agent testable with a fake model.
- **LangGraph under the hood**: `create_agent` (LangChain 1.x) compiles to a LangGraph state graph,
  giving a proper tool-calling loop with iteration limits, rather than a hand-rolled ReAct parser.

## License

MIT — see [LICENSE](LICENSE).
