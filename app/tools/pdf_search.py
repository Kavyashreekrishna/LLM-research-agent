"""Tool that lets the agent semantically search ingested PDF knowledge base."""
from __future__ import annotations

from langchain_core.tools import StructuredTool
from langchain_core.vectorstores import VectorStore
from pydantic import BaseModel, Field


class PDFSearchInput(BaseModel):
    query: str = Field(description="A natural-language question or topic to search for in the PDF knowledge base.")


def make_pdf_search_tool(vectorstore: VectorStore, k: int = 4) -> StructuredTool:
    """Build a LangChain tool backed by a vector store retriever.

    Kept as a factory (rather than a global) so tests can inject a fake
    vector store instead of hitting a real Chroma index.
    """

    def _search(query: str) -> str:
        docs = vectorstore.similarity_search(query, k=k)
        if not docs:
            return "No relevant passages found in the document knowledge base."
        formatted = []
        for i, doc in enumerate(docs, start=1):
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "?")
            formatted.append(f"[{i}] (source={source}, page={page})\n{doc.page_content}")
        return "\n\n".join(formatted)

    return StructuredTool.from_function(
        func=_search,
        name="pdf_knowledge_search",
        description=(
            "Search the ingested PDF documents for passages relevant to a query. "
            "Use this whenever the user asks a question that could be answered "
            "from the uploaded research documents. Returns the top matching "
            "passages with their source and page number."
        ),
        args_schema=PDFSearchInput,
    )
