"""Document and image format converters -> PDF or PNG pages."""
from __future__ import annotations

import csv
import html
import io
import json
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image, ImageOps, ImageSequence

from .limits import (
    MAX_DOCUMENT_PAGES,
    MAX_DOCUMENT_PIXELS,
    MAX_IMAGE_PIXELS,
    DocumentLimitError,
)

try:
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
    HAS_HEIF = True
except ImportError:
    HAS_HEIF = False

# Non-image container/video/scientific extensions registered by Pillow plugins that should not be treated as photos/scans
_PIL_NON_IMAGE_EXT = {
    ".pdf", ".ps", ".eps", ".mpeg", ".mpg", ".flc", ".fli",
    ".h5", ".hdf", ".fits", ".fit", ".grib", ".bufr",
}


def _discover_pil_image_exts() -> set[str]:
    Image.init()
    return {ext.lower() for ext in Image.registered_extensions() if ext.lower() not in _PIL_NON_IMAGE_EXT}


IMG_EXT: set[str] = _discover_pil_image_exts() | {".heic", ".heif"}
MUPDF_EXT: set[str] = {".pdf", ".xps", ".oxps", ".epub", ".mobi", ".fb2", ".cbz", ".svg"}
HTML_EXT: set[str] = {".html", ".htm", ".xhtml"}
TEXT_EXT: set[str] = {".txt", ".md", ".markdown", ".log", ".ini", ".cfg", ".conf", ".yaml", ".yml", ".env"}
DATA_EXT: set[str] = {".csv", ".tsv", ".json", ".xml"}
EMAIL_EXT: set[str] = {".eml"}
OFFICE_EXT: set[str] = {".docx", ".doc", ".pptx", ".odt", ".rtf"}

SUPPORTED_EXTENSIONS: list[str] = sorted(
    IMG_EXT | MUPDF_EXT | HTML_EXT | TEXT_EXT | DATA_EXT | EMAIL_EXT | OFFICE_EXT
)

MAX_IMAGE_FRAMES = 25

_BASE_CSS = """
body { font-family: sans-serif; font-size: 10.5pt; line-height: 1.45; color: #111827; }
h1, h2, h3 { color: #0f172a; margin: 0.6em 0 0.3em; }
h1 { font-size: 15pt; border-bottom: 1px solid #cbd5e1; padding-bottom: 4pt; }
h2 { font-size: 12.5pt; }
pre { font-family: monospace; font-size: 9pt; white-space: pre-wrap; word-break: break-word; background: #f8fafc; padding: 8pt; border: 1px solid #e2e8f0; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0; font-size: 9pt; }
th, td { border: 1px solid #cbd5e1; padding: 4pt 6pt; text-align: left; vertical-align: top; }
th { background: #f1f5f9; font-weight: bold; }
.meta { background: #f8fafc; padding: 8pt; border: 1px solid #e2e8f0; margin-bottom: 10pt; font-size: 9.5pt; }
"""


def html_to_pdf(html_content: str, out_pdf: Path) -> Path:
    """Render an HTML string to a multi-page PDF via PyMuPDF Story."""
    wrapped = (
        f"<!doctype html><html><head><meta charset='utf-8'><style>{_BASE_CSS}</style></head>"
        f"<body>{html_content}</body></html>"
        if "<html" not in html_content.lower()
        else html_content
    )
    story = pymupdf.Story(html=wrapped)
    mediabox = pymupdf.paper_rect("a4")
    where = mediabox + (36, 36, -36, -36)
    writer = pymupdf.DocumentWriter(str(out_pdf))
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev, None)
        writer.end_page()
    writer.close()
    return out_pdf


def _read_text(src: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return src.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return src.read_text(encoding="utf-8", errors="replace")


def _text_to_html(src: Path) -> str:
    raw = _read_text(src)
    ext = src.suffix.lower()
    if ext == ".json":
        try:
            raw = json.dumps(json.loads(raw), indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            pass
    return f"<h1>{html.escape(src.name)}</h1><pre>{html.escape(raw)}</pre>"


def _csv_to_html(src: Path) -> str:
    raw = _read_text(src)
    delimiter = "\t" if src.suffix.lower() == ".tsv" else ","
    rows = list(csv.reader(io.StringIO(raw), delimiter=delimiter))
    if not rows:
        return f"<h1>{html.escape(src.name)}</h1><p>(empty)</p>"
    parts = [f"<h1>{html.escape(src.name)}</h1><table>"]
    for idx, row in enumerate(rows[:500]):
        tag = "th" if idx == 0 else "td"
        cells = "".join(f"<{tag}>{html.escape(cell)}</{tag}>" for cell in row)
        parts.append(f"<tr>{cells}</tr>")
    parts.append("</table>")
    return "".join(parts)


def _eml_to_html(src: Path) -> str:
    msg = BytesParser(policy=policy.default).parsebytes(src.read_bytes())
    headers = []
    for h in ("Subject", "From", "To", "Cc", "Date"):
        if msg.get(h):
            headers.append(f"<div><b>{html.escape(h)}:</b> {html.escape(str(msg.get(h)))}</div>")
    body_html = ""
    plain = msg.get_body(preferencelist=("plain",))
    rich = msg.get_body(preferencelist=("html",))
    if plain is not None:
        body_html = f"<pre>{html.escape(plain.get_content())}</pre>"
    elif rich is not None:
        body_html = rich.get_content()
    else:
        payload = msg.get_payload(decode=True)
        text = payload.decode("utf-8", errors="replace") if isinstance(payload, bytes) else str(payload or "")
        body_html = f"<pre>{html.escape(text)}</pre>"
    return f"<div class='meta'>{''.join(headers)}</div>{body_html}"


def _docx_to_html(src: Path) -> str:
    import docx

    doc = docx.Document(str(src))
    parts = []
    for p in doc.paragraphs:
        txt = p.text.strip()
        if not txt:
            continue
        style = (p.style.name or "").lower() if p.style else ""
        if style.startswith("heading 1"):
            parts.append(f"<h1>{html.escape(txt)}</h1>")
        elif style.startswith("heading"):
            parts.append(f"<h2>{html.escape(txt)}</h2>")
        else:
            parts.append(f"<p>{html.escape(txt)}</p>")
    for tbl in doc.tables:
        parts.append("<table>")
        for r_idx, row in enumerate(tbl.rows):
            tag = "th" if r_idx == 0 else "td"
            cells = "".join(f"<{tag}>{html.escape(c.text.strip())}</{tag}>" for c in row.cells)
            parts.append(f"<tr>{cells}</tr>")
        parts.append("</table>")
    return "\n".join(parts) or f"<p>{html.escape(src.name)} (empty document)</p>"


def _pptx_to_html(src: Path) -> str:
    parts = []
    with zipfile.ZipFile(src) as zf:
        slides = sorted(
            [n for n in zf.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)],
            key=lambda n: int(re.search(r"(\d+)", Path(n).stem).group(1)),
        )
        for idx, slide_name in enumerate(slides, 1):
            root = ET.fromstring(zf.read(slide_name))
            texts = [el.text.strip() for el in root.iter() if el.tag.endswith("}t") and el.text and el.text.strip()]
            body = "".join(f"<p>{html.escape(t)}</p>" for t in texts) if texts else "<p>(no text)</p>"
            parts.append(f"<h1>Slide {idx}</h1>{body}")
    return "\n".join(parts) or f"<p>{html.escape(src.name)} (empty presentation)</p>"


def _rtf_to_html(src: Path) -> str:
    raw = _read_text(src)
    # Strip RTF control groups/words for lightweight plain-text fallback
    cleaned = re.sub(r"\{\\[^{}]*\}", " ", raw)
    cleaned = re.sub(r"\\[a-zA-Z]+-?\d* ?", "", cleaned)
    cleaned = cleaned.replace("{", "").replace("}", "")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return f"<h1>{html.escape(src.name)}</h1><pre>{html.escape(cleaned)}</pre>"


def find_libreoffice() -> str | None:
    """Find the LibreOffice executable, honoring an explicit SOFFICE_CMD."""
    configured = os.getenv("SOFFICE_CMD", "").strip()
    candidates = [configured] if configured else ["soffice", "soffice.exe"]
    for candidate in candidates:
        executable = shutil.which(candidate)
        if executable:
            return executable
        if Path(candidate).is_file():
            return str(Path(candidate))
    if configured:
        raise FileNotFoundError(
            f"SOFFICE_CMD is set but does not point to an executable: {configured}"
        )
    return None


def has_libreoffice() -> bool:
    """Return whether a usable LibreOffice executable is configured."""
    try:
        return find_libreoffice() is not None
    except FileNotFoundError:
        return False


def convert_to_pdf(src: Path, out: Path) -> Path:
    """Convert HTML, text, structured data, email, or Office files into a PDF in `out`."""
    ext = src.suffix.lower()
    out_pdf = out / f"{src.stem}.converted.pdf"

    if ext in OFFICE_EXT:
        soffice = find_libreoffice()
        if soffice:
            converted_pdf = out / f"{src.stem}.pdf"
            try:
                completed = subprocess.run(
                    [
                        soffice,
                        "--headless",
                        "--convert-to",
                        "pdf",
                        "--outdir",
                        str(out),
                        str(src),
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"LibreOffice conversion timed out for {src.name}"
                ) from exc
            if completed.returncode != 0:
                detail = (completed.stderr or completed.stdout or "").strip()
                message = (
                    f"LibreOffice failed to convert {src.name} "
                    f"(exit code {completed.returncode})"
                )
                if detail:
                    message = f"{message}: {detail}"
                raise RuntimeError(message)
            if not converted_pdf.is_file():
                raise RuntimeError(
                    f"LibreOffice reported success but did not create "
                    f"{converted_pdf.name}"
                )
            return converted_pdf
        if ext == ".docx":
            return html_to_pdf(_docx_to_html(src), out_pdf)
        if ext == ".pptx":
            return html_to_pdf(_pptx_to_html(src), out_pdf)
        if ext == ".rtf":
            return html_to_pdf(_rtf_to_html(src), out_pdf)
        raise ValueError(f"{ext} needs LibreOffice (soffice) installed on the server")

    if ext in HTML_EXT:
        return html_to_pdf(_read_text(src), out_pdf)
    if ext in {".csv", ".tsv"}:
        return html_to_pdf(_csv_to_html(src), out_pdf)
    if ext in TEXT_EXT or ext in DATA_EXT:
        return html_to_pdf(_text_to_html(src), out_pdf)
    if ext in EMAIL_EXT:
        return html_to_pdf(_eml_to_html(src), out_pdf)

    raise ValueError(f"Unsupported file type: {ext or 'unknown'}")


def _flatten_to_rgb(img: Image.Image) -> Image.Image:
    """Normalize EXIF orientation and composite transparent images over white."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return img.convert("RGB")


def render_image_pages(
    src: Path,
    out: Path,
    ocr: Callable[[Image.Image, int], list[dict[str, Any]]] | None = None,
    selected_pages: set[int] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Render any Pillow-detectable image into pages and optional OCR word boxes.

    Pillow identifies the image from its contents, rather than trusting its file
    extension. This covers its registered formats (including multi-frame TIFF,
    GIF, ICO, WebP, AVIF when the installed Pillow supports it, and HEIC/HEIF
    when pillow-heif is available).
    """
    ext = src.suffix.lower()
    if ext in {".heic", ".heif"} and not HAS_HEIF:
        raise ValueError(f"{ext} images require pillow-heif to be installed on the server")

    pages: list[dict[str, Any]] = []
    words: list[dict[str, Any]] = []
    try:
        with Image.open(src) as img:
            frame_count = getattr(img, "n_frames", 1)
            if frame_count > MAX_IMAGE_FRAMES or frame_count > MAX_DOCUMENT_PAGES:
                raise DocumentLimitError(
                    f"Image has too many frames; maximum is "
                    f"{min(MAX_IMAGE_FRAMES, MAX_DOCUMENT_PAGES)}"
                )
            if selected_pages is not None and (
                not selected_pages
                or any(page < 1 or page > frame_count for page in selected_pages)
            ):
                raise ValueError(f"Selected pages must be between 1 and {frame_count}.")
            total_pixels = 0
            for idx, frame in enumerate(ImageSequence.Iterator(img), 1):
                if selected_pages is not None and idx not in selected_pages:
                    continue
                page_pixels = frame.width * frame.height
                if page_pixels > MAX_IMAGE_PIXELS:
                    raise DocumentLimitError(
                        f"Image frame {idx} exceeds the {MAX_IMAGE_PIXELS:,}-pixel page limit"
                    )
                total_pixels += page_pixels
                if total_pixels > MAX_DOCUMENT_PIXELS:
                    raise DocumentLimitError(
                        f"Image exceeds the {MAX_DOCUMENT_PIXELS:,}-pixel document limit"
                    )
                rgb = _flatten_to_rgb(frame)
                name = f"page_{idx}.png"
                dest = out / name
                rgb.save(dest, format="PNG")
                pages.append({"page": idx, "image": name, "width": rgb.width, "height": rgb.height})
                if ocr:
                    words.extend(ocr(rgb, idx))
    except DocumentLimitError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not decode image '{src.name}': {exc}") from exc
    return pages, words
