"""
AgentX - File Processing Engine

Extracts text from uploaded PDF and DOCX files.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import os
import tempfile
from typing import Tuple

import fitz  # PyMuPDF
from docx import Document
from fastapi import UploadFile


class UnsupportedFileTypeError(ValueError):
    """Raised when upload format is unsupported."""


async def extract_text_from_upload(file: UploadFile) -> Tuple[str, str]:
    """Return extracted text and detected extension label."""
    filename = file.filename or "uploaded_file"
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""

    if ext == "pdf":
        temp_path = await _stream_upload_to_temp(file)
        try:
            text = await asyncio.to_thread(_extract_pdf_text_from_path, temp_path)
            return text, "pdf"
        finally:
            with contextlib.suppress(OSError):
                os.remove(temp_path)

    data = await file.read()
    if not data:
        raise ValueError("Uploaded file is empty")

    if ext in {"docx", "doc"}:
        return await asyncio.to_thread(_extract_docx_text, data), "docx"
    if ext in {"txt", "md"}:
        return data.decode("utf-8", errors="ignore"), "text"

    raise UnsupportedFileTypeError("Only .pdf, .docx, .doc, .txt, and .md are supported")


def _extract_pdf_text_from_path(path: str) -> str:
    text_parts: list[str] = []
    with fitz.open(path) as doc:
        for page in doc:
            text_parts.append(page.get_text("text"))
    return "\n".join(part.strip() for part in text_parts if part.strip())


async def _stream_upload_to_temp(file: UploadFile, chunk_size: int = 1_048_576) -> str:
    """Persist UploadFile to a temp file without loading it all in memory."""
    await file.seek(0)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    total = 0

    try:
        with tmp:
            while True:
                chunk = await file.read(chunk_size)
                if not chunk:
                    break
                total += len(chunk)
                tmp.write(chunk)

        if total == 0:
            with contextlib.suppress(OSError):
                os.remove(tmp.name)
            raise ValueError("Uploaded file is empty")

        await file.seek(0)
        return tmp.name
    except Exception:
        with contextlib.suppress(OSError):
            os.remove(tmp.name)
        raise


def _extract_docx_text(data: bytes) -> str:
    bio = io.BytesIO(data)
    doc = Document(bio)
    lines = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
    return "\n".join(lines)
