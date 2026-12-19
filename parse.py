"""Uploaded-file text extraction for RubricGuard.

Public contract (agreed with the team):

    extract_text(file) -> str

``file`` is a Streamlit ``UploadedFile``-like object: it has a ``name``
(or ``filename``) attribute and ``read()`` / ``seek()`` methods. A plain
``io.BytesIO`` with a ``name`` attribute also works.

The function returns non-empty text, or raises ``ValueError`` with a message
that is safe and understandable to show directly to a student.
"""

from __future__ import annotations

import io
from pathlib import PurePath

SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".md", ".py")
MIN_PDF_CHARS = 200  # below this, a PDF is probably scanned / image-only
MAX_FILE_BYTES = 200 * 1024 * 1024  # 200 MB per file (matches the Streamlit uploader)

def extract_text(file) -> str:
    """Return the text of an uploaded PDF, TXT, MD or PY file.

    Raises:
        ValueError: with a user-readable message if the file type is
            unsupported, the file is empty, cannot be decoded/read, or is a
            scanned (image-only) PDF.
    """
    filename = _get_filename(file)
    extension = PurePath(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(SUPPORTED_EXTENSIONS)
        shown = extension or "no extension"
        raise ValueError(
            f"Unsupported file type ({shown}). Please upload one of: "
            f"{supported} - or paste the text instead."
        )

    data = _read_bytes(file)

    if not data or not data.strip():
        raise ValueError(f"The file '{filename}' is empty. Please upload a file with content.")
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(
            f"The file '{filename}' is too large (limit is "
            f"{MAX_FILE_BYTES // (1024 * 1024)} MB). Please upload a smaller file or paste the text."
        )

    if extension == ".pdf":
        if not data.lstrip().startswith(b"%PDF-"):
            raise ValueError(
                f"'{filename}' could not be read as a PDF. "
                "The file does not have a valid PDF signature. "
                "Please upload a genuine PDF."
            )
        text = _extract_pdf_text(data, filename)
    else:
        text = _decode_text(data, filename)

    if not text.strip():
        raise ValueError(
            f"No readable text was found in '{filename}'. "
            "Please paste the text instead."
        )
    return text
# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _get_filename(file) -> str:
    name = getattr(file, "name", None) or getattr(file, "filename", None)
    if not name or not isinstance(name, str):
        raise ValueError("Could not determine the file name, so the file type is unknown. Please try uploading again.")
    return name

def _read_bytes(file) -> bytes:
    try:
        if hasattr(file, "seek"):
            file.seek(0)
        data = file.read()
        if hasattr(file, "seek"):
            file.seek(0)  # leave the file reusable for the caller
    except Exception:
        raise ValueError("The file could not be read. Please try uploading it again.") from None
    if isinstance(data, str):
        data = data.encode("utf-8")
    return data

def _decode_text(data: bytes, filename: str) -> str:
    try:
        # utf-8-sig silently removes a leading byte-order mark if present
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError(
            f"'{filename}' could not be read as UTF-8 text. Please save it as UTF-8 "
            "or paste the text instead."
        ) from None
    return text.replace("\r\n", "\n").replace("\r", "\n")

def _extract_pdf_text(data: bytes, filename: str) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:  # pragma: no cover - dependency problem, not a user problem
        raise ValueError("PDF support is not available on this server. Please paste the text instead.") from None

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                if not reader.decrypt(""):
                    raise ValueError(
                        f"'{filename}' is password-protected. Please remove the password or paste the text."
                    )
            except ValueError:
                raise
            except Exception:
                raise ValueError(
                    f"'{filename}' is password-protected. Please remove the password or paste the text."
                ) from None
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except ValueError:
        raise
    except Exception:
        raise ValueError(
            f"'{filename}' could not be read as a PDF. It may be corrupted. "
            "Please try another file or paste the text instead."
        ) from None

    text = "\n\n".join(p for p in pages if p)

    if len(text.strip()) < MIN_PDF_CHARS:
        raise ValueError(
            f"Very little text was found in '{filename}'. It may be a scanned or image-only "
            "PDF, which this app cannot read. Please paste the text instead."
        )
    return text
