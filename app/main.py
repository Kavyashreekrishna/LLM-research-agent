"""Composition root: wires config -> ingestion -> tools -> agent, exposes a CLI and API."""
from __future__ import annotations

import argparse
import logging
import sys

from app.agent import ResearchAgent, build_agent_executor, build_llm
from app.config import Settings, get_settings
from app.ingest import get_embeddings, ingest, load_vectorstore
from app.memory import ConversationMemory
from app.tools.calculator import make_calculator_tool
from app.tools.pdf_search import make_pdf_search_tool
from app.tools.web_search import make_web_search_tool

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def build_research_agent(settings: Settings, vectorstore=None) -> ResearchAgent:
    """Factory that assembles a fully-wired ResearchAgent (dependency injection point)."""
    if vectorstore is None:
        embeddings = get_embeddings(settings)
        vectorstore = load_vectorstore(settings, embeddings)

    tools = [
        make_pdf_search_tool(vectorstore),
        make_calculator_tool(),
        make_web_search_tool(enabled=settings.enable_web_search),
    ]
    llm = build_llm(settings)
    executor = build_agent_executor(llm, tools, settings)
    memory = ConversationMemory(window=settings.memory_window)
    return ResearchAgent(executor, memory)


def run_ingest(settings: Settings) -> None:
    ingest(settings)
    logger.info("Ingestion complete. Vector store persisted at %s", settings.vectorstore_dir)


def run_repl(settings: Settings) -> None:
    agent = build_research_agent(settings)
    print("Research Assistant ready. Type 'exit' to quit.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        response = agent.ask(question)
        print(f"\nAssistant: {response.output}")
        if response.tool_calls:
            print(f"(tools used: {', '.join(response.tool_calls)})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LLM Research Assistant Agent")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="Ingest PDFs from PDF_DIR into the vector store")
    sub.add_parser("chat", help="Start an interactive chat session")
    args = parser.parse_args(argv)

    settings = get_settings()
    if args.command == "ingest":
        run_ingest(settings)
    elif args.command == "chat":
        run_repl(settings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
