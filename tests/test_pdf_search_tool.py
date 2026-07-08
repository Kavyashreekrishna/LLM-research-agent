from langchain_core.documents import Document

from app.tools.pdf_search import make_pdf_search_tool


class FakeVectorStore:
    """Minimal stand-in for a Chroma vector store, for offline testing."""

    def __init__(self, docs):
        self._docs = docs

    def similarity_search(self, query, k=4):
        return self._docs[:k]


def test_pdf_search_returns_formatted_passages():
    docs = [
        Document(page_content="Flooding increased 12% in coastal regions.", metadata={"source": "climate.pdf", "page": 3}),
        Document(page_content="Satellite CV models detect inundation.", metadata={"source": "climate.pdf", "page": 7}),
    ]
    tool = make_pdf_search_tool(FakeVectorStore(docs), k=2)
    result = tool.invoke({"query": "flooding trends"})
    assert "climate.pdf" in result
    assert "Flooding increased 12%" in result
    assert "[1]" in result and "[2]" in result


def test_pdf_search_handles_no_results():
    tool = make_pdf_search_tool(FakeVectorStore([]), k=4)
    result = tool.invoke({"query": "anything"})
    assert "No relevant passages found" in result


def test_pdf_search_tool_metadata():
    tool = make_pdf_search_tool(FakeVectorStore([]))
    assert tool.name == "pdf_knowledge_search"
    assert "PDF" in tool.description
