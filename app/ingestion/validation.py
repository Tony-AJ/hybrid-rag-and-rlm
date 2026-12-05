"""Upload validation (Stage 8 step 1): name, extension, content type and size.

The media type is decided from the bytes, not from what the client claims: the
extension must be allowed and the content must match it (a PDF starts with
`%PDF-`, a DOCX is a zip holding `word/document.xml`, text has no NUL bytes).
"""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import PurePosixPath, PureWindowsPath

EXTENSIONS = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
}


class UploadRejected(ValueError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def safe_name(filename: str) -> str:
    """Bare file name: no directories, no control characters, at most 200 characters."""
    name = PureWindowsPath(PurePosixPath(filename or "").name).name
    name = re.sub(r"[\x00-\x1f<>:\"/\\|?*]", "_", name).strip(" .")
    if not name:
        raise UploadRejected("the file has no name")
    return name[-200:]


def detect_media_type(filename: str, data: bytes, max_bytes: int) -> str:
    if not data:
        raise UploadRejected("the file is empty")
    if len(data) > max_bytes:
        raise UploadRejected(f"the file is larger than {max_bytes // (1024 * 1024)} MB", status=413)
    suffix = PurePosixPath(filename.lower()).suffix
    if suffix not in EXTENSIONS:
        raise UploadRejected(
            f"unsupported file type {suffix or '(none)'}; allowed: {', '.join(sorted(EXTENSIONS))}", status=415
        )
    media_type = EXTENSIONS[suffix]
    if media_type == "application/pdf" and not data.lstrip()[:5] == b"%PDF-":
        raise UploadRejected("the file is named .pdf but is not a PDF", status=415)
    if media_type.endswith("wordprocessingml.document"):
        try:
            names = zipfile.ZipFile(io.BytesIO(data)).namelist()
        except zipfile.BadZipFile as exc:
            raise UploadRejected("the file is named .docx but is not a DOCX (zip) file", status=415) from exc
        if "word/document.xml" not in names:
            raise UploadRejected("the zip file has no word/document.xml; not a DOCX", status=415)
    if media_type.startswith("text/"):
        head = data[:8192]
        if b"\x00" in head and not head.startswith((b"\xff\xfe", b"\xfe\xff")):
            raise UploadRejected("the file is named as text but contains binary data", status=415)
    return media_type
