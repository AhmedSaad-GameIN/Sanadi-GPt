"""
Folder watcher — automatically ingests new files dropped into `documents/`.

Uses watchdog to watch the filesystem and schedules async ingestion
back onto the running asyncio event loop so it stays thread-safe.
"""

import asyncio
import logging
from pathlib import Path

from watchdog.events import FileCreatedEvent, FileDeletedEvent, FileSystemEventHandler
from watchdog.observers import Observer

logger = logging.getLogger(__name__)

# File types that LlamaIndex's SimpleDirectoryReader can parse
SUPPORTED = {".pdf", ".txt", ".md", ".docx", ".html", ".csv"}


class _DocumentHandler(FileSystemEventHandler):
    def __init__(self, indexer, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__()
        self._indexer = indexer
        self._loop = loop

    # ── watchdog callbacks (called from a background thread) ─────────────

    def on_created(self, event: FileCreatedEvent) -> None:
        if event.is_directory:
            return
        path = Path(event.src_path)
        if path.suffix.lower() in SUPPORTED:
            logger.info("New file detected: %s", path.name)
            asyncio.run_coroutine_threadsafe(
                self._ingest(path), self._loop
            )

    def on_deleted(self, event: FileDeletedEvent) -> None:
        if event.is_directory:
            return
        path = Path(event.src_path)
        if path.suffix.lower() in SUPPORTED:
            logger.info("File removed: %s — removing from index", path.name)
            removed = self._indexer.delete_source(str(path))
            logger.info("Removed %d chunk(s) for %s", removed, path.name)

    # ── async ingestion ───────────────────────────────────────────────────

    async def _ingest(self, path: Path) -> None:
        # Small delay in case the file is still being written
        await asyncio.sleep(0.5)
        try:
            from llama_index.core import SimpleDirectoryReader

            reader = SimpleDirectoryReader(input_files=[str(path)])
            documents = reader.load_data()
            if not documents:
                logger.warning("No content extracted from %s", path.name)
                return

            added = self._indexer.add_documents(documents, source=str(path))
            logger.info("Auto-ingested %s → %d chunk(s)", path.name, added)
        except Exception as exc:
            logger.error("Failed to ingest %s: %s", path.name, exc)


def start_watcher(documents_dir: str, indexer, loop: asyncio.AbstractEventLoop) -> Observer:
    """
    Start a watchdog Observer on *documents_dir*.
    Returns the Observer so the caller can stop it on shutdown.
    """
    handler = _DocumentHandler(indexer, loop)
    observer = Observer()
    observer.schedule(handler, documents_dir, recursive=False)
    observer.start()
    logger.info("Watching '%s' for new documents", documents_dir)
    return observer
