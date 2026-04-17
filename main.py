"""
Sanadi GPT — RAG API
FastAPI server that answers questions over PDFs and websites.

Endpoints
---------
POST /query            Ask a question over all indexed content
POST /ingest/url       Scrape a website and add it to the knowledge base
POST /ingest/file      Upload a file (PDF, TXT, DOCX, …) via the API
GET  /sources          List every indexed source
DELETE /sources        Remove a source and all its chunks
GET  /documents        List all raw documents saved before chunking
GET  /documents/{id}   View the full raw text of a document
GET  /health           Liveness check
"""

import asyncio
import difflib
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File, Query
from pydantic import BaseModel, Field

from config import DOCUMENTS_DIR, TOP_K
from ingestion.raw_store import list_raw, get_raw, total_count, find_by_source
from ingestion.watcher import start_watcher
from ingestion.web_scraper import scrape_url
from rag.indexer import RAGIndexer

# ── Logging ────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── App state ──────────────────────────────────────────────────────────────

_indexer: RAGIndexer | None = None
_watcher = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _indexer, _watcher

    # 1. Ensure documents folder exists
    Path(DOCUMENTS_DIR).mkdir(parents=True, exist_ok=True)

    # 2. Ensure raw_data folder exists (file-based store, no init needed)
    from config import RAW_DATA_DIR
    Path(RAW_DATA_DIR).mkdir(parents=True, exist_ok=True)

    # 3. Initialise RAG indexer (connects to ChromaDB)
    _indexer = RAGIndexer()

    # 3. Ingest any files already in the documents folder (skip if already indexed)
    existing_files = [
        p for p in Path(DOCUMENTS_DIR).iterdir()
        if p.is_file() and p.suffix.lower() in {".pdf", ".txt", ".md", ".docx", ".html", ".csv"}
    ]
    if existing_files:
        from llama_index.core import SimpleDirectoryReader
        new_files = [f for f in existing_files if not _indexer.is_source_indexed(str(f))]
        if new_files:
            logger.info("Ingesting %d pre-existing file(s)…", len(new_files))
            reader = SimpleDirectoryReader(input_files=[str(f) for f in new_files])
            docs = reader.load_data()
            for doc in docs:
                # Preserve per-file source metadata
                if "file_path" in doc.metadata:
                    doc.metadata["source"] = doc.metadata["file_path"]
            _indexer.add_documents(docs)
        else:
            logger.info("All %d existing file(s) already indexed — skipping.", len(existing_files))

    # 4. Start folder watcher
    loop = asyncio.get_event_loop()
    _watcher = start_watcher(DOCUMENTS_DIR, _indexer, loop)

    logger.info("Sanadi GPT is ready  ✓")
    yield

    # 5. Graceful shutdown
    if _watcher:
        _watcher.stop()
        _watcher.join()


# ── FastAPI app ────────────────────────────────────────────────────────────

app = FastAPI(
    title="Sanadi GPT — RAG API",
    description=(
        "Ask questions over PDFs and websites. "
        "Powered by GPT-4o-mini + LlamaIndex + ChromaDB."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── Pydantic models ────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["What are the Vision 2030 goals?"])
    top_k: int = Field(TOP_K, ge=1, le=20, description="Number of chunks to retrieve")


class RetrievedChunk(BaseModel):
    text: str
    source: str
    score: float | None


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    chunks: list[RetrievedChunk]


class IngestURLRequest(BaseModel):
    url: str = Field(..., examples=["https://www.vision2030.gov.sa/en"])
    max_pages: int = Field(1, ge=1, le=20, description="How many pages to crawl from the same domain")


class IngestResponse(BaseModel):
    message: str
    documents_added: int


class SourcesResponse(BaseModel):
    sources: list[str]
    total: int


# ── Endpoints ──────────────────────────────────────────────────────────────

@app.post("/query", response_model=QueryResponse, summary="Ask a question")
async def query_endpoint(req: QueryRequest):
    """
    Retrieve relevant chunks from ChromaDB and generate an answer with GPT-4o-mini.
    """
    result = _indexer.query(req.question, top_k=req.top_k)
    return QueryResponse(**result)


@app.post("/ingest/url", response_model=IngestResponse, summary="Ingest a website")
async def ingest_url(req: IngestURLRequest):
    """
    Scrape a URL (handles JavaScript-rendered pages via Playwright),
    chunk the content, embed it, and store it in ChromaDB.
    """
    if _indexer.is_source_indexed(req.url):
        raise HTTPException(
            status_code=409,
            detail=f"'{req.url}' is already indexed. DELETE it first to re-ingest.",
        )

    documents = await scrape_url(req.url, max_pages=req.max_pages)
    if not documents:
        raise HTTPException(
            status_code=422,
            detail="No usable content could be extracted from the URL.",
        )

    added = _indexer.add_documents(documents, source=req.url)
    return IngestResponse(
        message=f"Successfully ingested '{req.url}'",
        documents_added=added,
    )


@app.post("/ingest/file", response_model=IngestResponse, summary="Upload a file")
async def ingest_file(file: UploadFile = File(...)):
    """
    Upload a PDF, TXT, DOCX, or Markdown file.
    The file is saved to the documents folder (which triggers the watcher too)
    and ingested immediately.
    """
    dest = Path(DOCUMENTS_DIR) / file.filename
    content = await file.read()
    dest.write_bytes(content)

    if _indexer.is_source_indexed(str(dest)):
        return IngestResponse(
            message=f"'{file.filename}' was already indexed (file replaced on disk).",
            documents_added=0,
        )

    from llama_index.core import SimpleDirectoryReader
    reader = SimpleDirectoryReader(input_files=[str(dest)])
    documents = reader.load_data()
    added = _indexer.add_documents(documents, source=str(dest))

    return IngestResponse(
        message=f"'{file.filename}' uploaded and ingested",
        documents_added=added,
    )


@app.get("/sources", response_model=SourcesResponse, summary="List all indexed sources")
async def list_sources():
    sources = _indexer.list_sources()
    return SourcesResponse(sources=sources, total=len(sources))


@app.delete("/sources", summary="Remove a source from the index")
async def delete_source(source: str = Query(..., description="Exact source string to remove")):
    """
    Delete all chunks belonging to the given source (file path or URL).
    """
    removed = _indexer.delete_source(source)
    if removed == 0:
        raise HTTPException(status_code=404, detail=f"Source not found: '{source}'")
    return {"message": f"Removed {removed} chunk(s) from '{source}'"}


@app.get("/documents", summary="List raw documents saved before chunking")
async def list_documents(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    """
    Returns every document saved to raw_data/ before chunking.
    Raw text is excluded here — use GET /documents/{filename} to read the full text.
    """
    docs = list_raw(limit=limit, offset=offset)
    return {"documents": docs, "total": total_count()}


@app.get("/documents/{filename}", summary="Get full raw text of a document")
async def get_document(filename: str):
    """
    Returns the complete raw text as saved in raw_data/{filename}.
    """
    doc = get_raw(filename)
    if not doc:
        raise HTTPException(status_code=404, detail=f"File '{filename}' not found")
    return doc


@app.post("/compare/url", summary="Compare a live URL against its saved raw file")
async def compare_url(req: IngestURLRequest):
    """
    Scrapes the URL fresh and diffs the result against the saved raw_data file.
    Returns:
      - old_chars / new_chars
      - added / removed line counts
      - full unified diff
    """
    filename = find_by_source(req.url)
    if not filename:
        raise HTTPException(
            status_code=404,
            detail=f"No saved raw file found for '{req.url}'. Ingest it first.",
        )

    saved = get_raw(filename)
    old_text = saved["raw_text"]

    fresh_docs = await scrape_url(req.url, max_pages=1)
    if not fresh_docs:
        raise HTTPException(status_code=422, detail="Could not scrape the URL right now.")

    new_text = fresh_docs[0].text

    old_lines = old_text.splitlines()
    new_lines = new_text.splitlines()

    diff = list(difflib.unified_diff(
        old_lines, new_lines,
        fromfile=f"saved  ({saved['created_at']})",
        tofile="fresh  (now)",
        lineterm="",
    ))

    added   = sum(1 for l in diff if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in diff if l.startswith("-") and not l.startswith("---"))

    return {
        "url": req.url,
        "saved_at": saved["created_at"],
        "old_chars": len(old_text),
        "new_chars": len(new_text),
        "added_lines": added,
        "removed_lines": removed,
        "changed": added > 0 or removed > 0,
        "diff": "\n".join(diff),
    }


@app.get("/health", summary="Health check")
async def health():
    return {
        "status": "ok",
        "model": "gpt-4o-mini",
        "indexed_chunks": _indexer.chunk_count() if _indexer else 0,
        "raw_documents": total_count(),
    }
