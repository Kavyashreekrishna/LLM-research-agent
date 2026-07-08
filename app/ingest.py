"""PDF ingestion: load, chunk, and embed documents into a persistent Chroma store.

Heavy third-party deps (chromadb, sentence-transformers, pypdf loaders) are
imported lazily inside functions rather than at module scope. This keeps
`import app.ingest` cheap for unit tests and for other modules that only
need the type signatures, and defers the actual dependency cost to the
moment ingestion is really performed.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from app.config import Settings

if TYPE_CHECKING:  # pragma: no cover - import only used for type hints
    from langchain_core.documents import Document
    from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)


def load_pdfs(pdf_dir: str) -> list[Document]:
    """Load every PDF found under pdf_dir into LangChain Document objects."""
    from langchain_community.document_loaders import PyPDFLoader

    documents: list = []
    pdf_paths = sorted(Path(pdf_dir).glob("*.pdf"))
    if not pdf_paths:
        logger.warning("No PDFs found in %s", pdf_dir)
    for path in pdf_paths:
        loader = PyPDFLoader(str(path))
        documents.extend(loader.load())
    return documents


def split_documents(documents: list[Document], settings: Settings) -> list[Document]:
    """Chunk documents using a recursive character splitter."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    return splitter.split_documents(documents)


def get_embeddings(settings: Settings) -> HuggingFaceEmbeddings:
    """Return the sentence-transformers embedding model (MiniLM by default)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=settings.embedding_model)


def build_vectorstore(
    documents: list[Document],
    settings: Settings,
    embeddings: HuggingFaceEmbeddings | None = None,
) -> Any:
    """Embed chunks and persist them to a Chroma vector store."""
    from langchain_community.vectorstores import Chroma

    embeddings = embeddings or get_embeddings(settings)
    return Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=settings.vectorstore_dir,
    )


def load_vectorstore(
    settings: Settings,
    embeddings: HuggingFaceEmbeddings | None = None,
) -> Any:
    """Load an existing persisted Chroma store."""
    from langchain_community.vectorstores import Chroma

    embeddings = embeddings or get_embeddings(settings)
    return Chroma(
        persist_directory=settings.vectorstore_dir,
        embedding_function=embeddings,
    )


def ingest(settings: Settings) -> Any:
    """End-to-end ingestion pipeline: load PDFs -> split -> embed -> persist."""
    raw_docs = load_pdfs(settings.pdf_dir)
    chunks = split_documents(raw_docs, settings)
    logger.info("Ingesting %d chunks from %d source documents", len(chunks), len(raw_docs))
    return build_vectorstore(chunks, settings)
