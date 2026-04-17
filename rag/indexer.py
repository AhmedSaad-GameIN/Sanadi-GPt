import logging
from pathlib import Path

import chromadb
from llama_index.core import (
    Settings,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.vector_stores.chroma import ChromaVectorStore

from ingestion.raw_store import save_raw

from config import (
    CHAT_MODEL,
    CHROMA_COLLECTION,
    CHROMA_PATH,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBED_MODEL,
    OPENAI_API_KEY,
    TOP_K,
)

logger = logging.getLogger(__name__)


class RAGIndexer:
    """Manages document ingestion and querying via LlamaIndex + ChromaDB."""

    def __init__(self) -> None:
        # Configure LlamaIndex global settings
        Settings.llm = OpenAI(model=CHAT_MODEL, api_key=OPENAI_API_KEY)
        Settings.embed_model = OpenAIEmbedding(
            model=EMBED_MODEL, api_key=OPENAI_API_KEY
        )
        Settings.node_parser = SentenceSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
        )

        # Persistent ChromaDB
        Path(CHROMA_PATH).mkdir(parents=True, exist_ok=True)
        self._chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        self._collection = self._chroma_client.get_or_create_collection(
            CHROMA_COLLECTION
        )

        self._vector_store = ChromaVectorStore(chroma_collection=self._collection)
        self._storage_ctx = StorageContext.from_defaults(
            vector_store=self._vector_store
        )

        # Load existing index (or empty one if collection is new)
        self.index = VectorStoreIndex.from_vector_store(
            self._vector_store,
            storage_context=self._storage_ctx,
        )
        logger.info(
            "RAGIndexer ready — collection '%s', %d existing chunks",
            CHROMA_COLLECTION,
            self._collection.count(),
        )

    # ── Ingestion ─────────────────────────────────────────────────────────

    def add_documents(self, documents: list[Document], source: str = "") -> int:
        """
        Save raw text to SQLite, then chunk + embed into ChromaDB.
        Returns the number of documents added.
        """
        if not documents:
            return 0

        for doc in documents:
            if source:
                doc.metadata.setdefault("source", source)

            # Persist raw text to file before chunking
            save_raw(
                source=doc.metadata.get("source", source),
                raw_text=doc.get_content(),
                title=doc.metadata.get("title", ""),
                doc_type=doc.metadata.get("type", "file"),
            )

            self.index.insert(doc)

        count = len(documents)
        logger.info("Inserted %d document(s) from '%s'", count, source or "unknown")
        return count

    def is_source_indexed(self, source: str) -> bool:
        """Check whether a source is already in the collection."""
        results = self._collection.get(
            where={"source": source}, limit=1, include=[]
        )
        return len(results["ids"]) > 0

    # ── Querying ──────────────────────────────────────────────────────────

    def query(self, question: str, top_k: int = TOP_K) -> dict:
        """
        Run a RAG query and return the answer, source URLs, and the retrieved chunks.
        """
        engine = self.index.as_query_engine(
            similarity_top_k=top_k,
            response_mode="compact",
        )
        response = engine.query(question)

        sources = list(
            {
                node.metadata.get("source", "unknown")
                for node in response.source_nodes
            }
        )
        chunks = [
            {
                "text": node.get_content(),
                "source": node.metadata.get("source", "unknown"),
                "score": round(node.score, 4) if node.score is not None else None,
            }
            for node in response.source_nodes
        ]
        return {"answer": str(response), "sources": sources, "chunks": chunks}

    # ── Management ────────────────────────────────────────────────────────

    def list_sources(self) -> list[str]:
        """Return a deduplicated list of all ingested sources."""
        results = self._collection.get(include=["metadatas"])
        sources: set[str] = set()
        for meta in results["metadatas"]:
            if meta and "source" in meta:
                sources.add(meta["source"])
        return sorted(sources)

    def delete_source(self, source: str) -> int:
        """Delete every chunk that belongs to *source*. Returns count removed."""
        results = self._collection.get(
            where={"source": source}, include=[]
        )
        ids = results["ids"]
        if ids:
            self._collection.delete(ids=ids)
            logger.info("Deleted %d chunk(s) for source '%s'", len(ids), source)
        return len(ids)

    def chunk_count(self) -> int:
        return self._collection.count()
