"""Turn an uploaded file (or pasted text) into a list of page texts."""
import io
from pathlib import Path


class ExtractError(ValueError):
    pass


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return data.decode("utf-8", errors="replace")


def extract_pages(data: bytes, filename: str) -> tuple[list[str], list[str]]:
    """Return (pages, warnings)."""
    ext = Path(filename).suffix.lower()
    warnings: list[str] = []

    if ext == ".pdf":
        import fitz  # PyMuPDF
        try:
            doc = fitz.open(stream=data, filetype="pdf")
        except Exception:
            raise ExtractError("That PDF could not be opened. It may be damaged or password-protected.")
        pages = [p.get_text().strip() for p in doc]
        total = sum(len(p) for p in pages)
        if total < 40 * max(1, len(pages)):
            warnings.append("This PDF has very little selectable text. If it is a scan, "
                            "OCR it first or paste the text instead.")
        return pages, warnings

    if ext == ".docx":
        try:
            import docx
        except ImportError:
            raise ExtractError("DOCX support needs python-docx (pip install python-docx).")
        d = docx.Document(io.BytesIO(data))
        lines = [p.text for p in d.paragraphs]
        for table in d.tables:
            for row in table.rows:
                lines.append(" | ".join(c.text.strip() for c in row.cells))
        return ["\n".join(lines).strip()], warnings

    if ext in (".txt", ".md", ".text", ""):
        return [_decode(data).strip()], warnings

    raise ExtractError(f"Unsupported file type '{ext}'. Use PDF, DOCX, TXT or paste the text.")
