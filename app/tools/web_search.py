"""Optional web-search tool. Disabled by default; requires TAVILY_API_KEY when enabled."""
from __future__ import annotations

import os

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field


class WebSearchInput(BaseModel):
    query: str = Field(description="A search query to look up on the public web.")


def _search_stub(query: str) -> str:
    return (
        "Web search is disabled in this environment. "
        f"Set ENABLE_WEB_SEARCH=true and TAVILY_API_KEY to search for: '{query}'."
    )


def make_web_search_tool(enabled: bool = False) -> StructuredTool:
    """Build a web search tool. Falls back to a stub when disabled or misconfigured."""
    if enabled and os.getenv("TAVILY_API_KEY"):
        from langchain_community.tools.tavily_search import TavilySearchResults

        tavily = TavilySearchResults(max_results=5)

        def _search(query: str) -> str:
            return str(tavily.invoke({"query": query}))

        func = _search
    else:
        func = _search_stub

    return StructuredTool.from_function(
        func=func,
        name="web_search",
        description="Search the public web for information not found in the local PDF knowledge base.",
        args_schema=WebSearchInput,
    )
