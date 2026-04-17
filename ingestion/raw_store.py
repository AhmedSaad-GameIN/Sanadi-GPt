"""
File-based raw document store.

Every document is saved as a JSON file inside RAW_DATA_DIR before it is
chunked and embedded.  The filename is derived from the source so it is
human-readable at a glance.

File layout
-----------
raw_data/
    web_vision2030_gov_sa_en_20260416_142404.json
    pdf_report_name_20260416_150000.json
    ...

Each JSON file contains:
    source, title, type, char_count, created_at, raw_text
"""

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

from config import RAW_DATA_DIR

logger = logging.getLogger(__name__)


def _make_filename(source: str, doc_type: str) -> str:
    """Build a readable, filesystem-safe filename from source + timestamp."""
    safe = re.sub(r"[^\w\-]", "_", source)
    safe = re.sub(r"_+", "_", safe).strip("_")[:80]
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{doc_type}_{safe}_{ts}.json"


def save_raw(
    source: str,
    raw_text: str,
    title: str = "",
    doc_type: str = "file",
) -> str:
    """
    Save raw text to a JSON file.
    Returns the filename.
    Skips saving and returns the existing filename if source is already stored.
    """
    Path(RAW_DATA_DIR).mkdir(parents=True, exist_ok=True)

    existing = find_by_source(source)
    if existing:
        logger.debug("Raw file already exists for '%s', skipping.", source)
        return existing

    filename = _make_filename(source, doc_type)
    filepath = Path(RAW_DATA_DIR) / filename

    payload = {
        "source": source,
        "title": title,
        "type": doc_type,
        "char_count": len(raw_text),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "raw_text": raw_text,
    }
    filepath.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Raw file saved: %s  (%d chars)", filename, len(raw_text))
    return filename


def find_by_source(source: str) -> str | None:
    """Return the filename if a file for *source* already exists."""
    for f in Path(RAW_DATA_DIR).glob("*.json"):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            if data.get("source") == source:
                return f.name
        except Exception:
            pass
    return None


def list_raw(limit: int = 100, offset: int = 0) -> list[dict]:
    """List all saved files newest-first (raw_text excluded)."""
    raw_dir = Path(RAW_DATA_DIR)
    if not raw_dir.exists():
        return []

    files = sorted(raw_dir.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
    result = []
    for f in files[offset : offset + limit]:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            data.pop("raw_text", None)
            data["filename"] = f.name
            result.append(data)
        except Exception:
            pass
    return result


def get_raw(filename: str) -> dict | None:
    """Return the full content (including raw_text) for a given filename."""
    filepath = Path(RAW_DATA_DIR) / filename
    if not filepath.exists():
        return None
    try:
        return json.loads(filepath.read_text(encoding="utf-8"))
    except Exception:
        return None


def delete_raw(source: str) -> bool:
    """Delete the file for *source*. Returns True if a file was removed."""
    for f in Path(RAW_DATA_DIR).glob("*.json"):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            if data.get("source") == source:
                f.unlink()
                logger.info("Deleted raw file: %s", f.name)
                return True
        except Exception:
            pass
    return False


def total_count() -> int:
    raw_dir = Path(RAW_DATA_DIR)
    return len(list(raw_dir.glob("*.json"))) if raw_dir.exists() else 0
