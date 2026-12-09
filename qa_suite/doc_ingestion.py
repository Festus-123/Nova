"""
Document text extraction for PRDs, Markdown specs, DOCX, PDF, and Google Docs URLs.
"""

import io
import re
from pathlib import Path
from typing import Tuple
from urllib.parse import urlparse

import httpx

_GOOGLE_DOC_RE = re.compile(r"https?://docs\.google\.com/document/d/([a-zA-Z0-9_-]+)")


def normalize_doc_url(url: str) -> str:
    clean = url.strip()
    match = _GOOGLE_DOC_RE.match(clean)
    if match:
        doc_id = match.group(1)
        return f"https://docs.google.com/document/d/{doc_id}/export?format=txt"
    return clean


def extract_text_from_bytes(filename: str, content: bytes) -> str:
    """Extracts readable text from PDF, DOCX, Markdown, or plain text bytes."""
    ext = Path(filename).suffix.lower()

    if ext in {".md", ".markdown", ".txt", ".csv", ".json", ".yaml", ".yml", ".html"}:
        return content.decode("utf-8", errors="replace")

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content))
        parts = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                parts.append(f"--- Page {idx} ---\n{text}")
        return "\n\n".join(parts)

    if ext == ".docx":
        from docx import Document

        doc = Document(io.BytesIO(content))
        lines = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
                if cells:
                    lines.append(" | ".join(cells))
        return "\n".join(lines)

    # Best-effort fallback for unknown text-like uploads
    return content.decode("utf-8", errors="replace")


async def fetch_text_from_url(url: str, timeout: float = 20.0) -> Tuple[str, str]:
    """Fetches text content from a URL (converting Google Docs links to txt export)."""
    fetch_url = normalize_doc_url(url)
    async with httpx.AsyncClient(follow_redirects=True, timeout=timeout) as client:
        resp = await client.get(fetch_url)
    if resp.status_code >= 400:
        raise RuntimeError(f"Failed to fetch document URL ({resp.status_code})")

    parsed = urlparse(url)
    title = Path(parsed.path).name or parsed.netloc or "remote-doc"
    return title, resp.text
