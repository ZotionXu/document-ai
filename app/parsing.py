"""Turn an uploaded file into plain text, one entry per page."""
from dataclasses import dataclass
from io import BytesIO

from pypdf import PdfReader

SUPPORTED = {".pdf", ".txt", ".md"}


class UnsupportedFile(ValueError):
    pass


@dataclass
class Page:
    number: int  # 1-based, so citations match what a person sees
    text: str


def extract_pages(filename: str, data: bytes) -> list[Page]:
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in SUPPORTED:
        raise UnsupportedFile(f"Only {', '.join(sorted(SUPPORTED))} files are supported")
    if ext == ".pdf":
        reader = PdfReader(BytesIO(data))
        pages = [Page(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    else:
        # Text files have no pages; treat the whole file as page 1.
        pages = [Page(1, data.decode("utf-8", errors="replace"))]
    pages = [p for p in pages if p.text.strip()]
    if not pages:
        # Usually a scanned PDF (only images). That would need OCR.
        raise UnsupportedFile("No text found in this file (a scanned PDF needs OCR)")
    return pages
