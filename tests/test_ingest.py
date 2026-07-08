from langchain_core.documents import Document

from app.config import Settings
from app.ingest import split_documents


def test_split_documents_chunks_long_text():
    settings = Settings(chunk_size=50, chunk_overlap=10)
    long_text = "Research on flood risk. " * 20
    docs = [Document(page_content=long_text, metadata={"source": "a.pdf"})]
    chunks = split_documents(docs, settings)
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 60 for c in chunks)  # chunk_size + slack


def test_split_documents_preserves_metadata():
    settings = Settings(chunk_size=1000, chunk_overlap=0)
    docs = [Document(page_content="short text", metadata={"source": "b.pdf", "page": 1})]
    chunks = split_documents(docs, settings)
    assert chunks[0].metadata["source"] == "b.pdf"
    assert chunks[0].metadata["page"] == 1
