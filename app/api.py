"""FastAPI wrapper exposing the research agent over HTTP with per-session memory."""
from __future__ import annotations

from fastapi import Depends, FastAPI
from pydantic import BaseModel

from app.agent import ResearchAgent, build_agent_executor, build_llm
from app.config import Settings, get_settings
from app.ingest import get_embeddings, load_vectorstore
from app.memory import SessionMemoryStore
from app.tools.calculator import make_calculator_tool
from app.tools.pdf_search import make_pdf_search_tool
from app.tools.web_search import make_web_search_tool

app = FastAPI(title="LLM Research Assistant", version="1.0.0")
_session_store = SessionMemoryStore()


class ChatRequest(BaseModel):
    session_id: str = "default"
    message: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    tool_calls: list[str]


def get_agent_for_session(session_id: str, settings: Settings) -> ResearchAgent:
    embeddings = get_embeddings(settings)
    vectorstore = load_vectorstore(settings, embeddings)
    tools = [
        make_pdf_search_tool(vectorstore),
        make_calculator_tool(),
        make_web_search_tool(enabled=settings.enable_web_search),
    ]
    llm = build_llm(settings)
    executor = build_agent_executor(llm, tools, settings)
    memory = _session_store.get(session_id)
    return ResearchAgent(executor, memory)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, settings: Settings = Depends(get_settings)) -> ChatResponse:  # noqa: B008
    agent = get_agent_for_session(request.session_id, settings)
    response = agent.ask(request.message)
    return ChatResponse(session_id=request.session_id, answer=response.output, tool_calls=response.tool_calls)


@app.post("/sessions/{session_id}/reset")
def reset_session(session_id: str) -> dict:
    _session_store.reset(session_id)
    return {"session_id": session_id, "reset": True}
