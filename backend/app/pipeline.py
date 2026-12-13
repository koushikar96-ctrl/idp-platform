"""Ingest -> normalize -> OCR -> extract -> ground. Every field carries page + bbox."""
from __future__ import annotations

import difflib
import hashlib
import json
import math
import mimetypes
import os
import re
import shutil
import tempfile
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pymupdf
from PIL import ExifTags, Image, ImageOps, UnidentifiedImageError

from .converters import (
    DATA_EXT,
    EMAIL_EXT,
    HAS_HEIF,
    HTML_EXT,
    IMG_EXT,
    MAX_IMAGE_FRAMES,
    MUPDF_EXT,
    OFFICE_EXT,
    TEXT_EXT,
    convert_to_pdf,
    has_libreoffice,
    render_image_pages,
)
from .llm import (
    LLMConfigError,
    LLMExtractionError,
    diagram_detail_layout,
    diagram_detail_regions,
    extract_with_llm,
    normalize_extraction_mode,
    resolve_provider,
)
from .limits import (
    MAX_DOCUMENT_PAGES,
    MAX_DOCUMENT_PIXELS,
    MAX_IMAGE_PIXELS,
    DocumentLimitError,
)
from .profiles import (
    PID_TAG_PATTERN,
    classify_document,
    get_document_profile,
    normalize_document_profile,
    normalize_document_type_label,
    profile_for_document_type,
)
from .yolo import run_pid_yolo

try:
    import pytesseract
except ImportError:  # OCR is optional; digital PDFs still work
    pytesseract = None

CONVERTIBLE_EXT = OFFICE_EXT | TEXT_EXT | DATA_EXT | HTML_EXT | EMAIL_EXT
SUPPORTED_EXTENSIONS = sorted(IMG_EXT | MUPDF_EXT | CONVERTIBLE_EXT | {".heic", ".heif"})
DETAIL_CROP_REGIONS = (
    (0.0, 0.0, 0.55, 0.55),
    (0.45, 0.0, 1.0, 0.55),
    (0.0, 0.45, 0.55, 1.0),
    (0.45, 0.45, 1.0, 1.0),
)
KV = re.compile(r"^(?P<k>[A-Za-z][\w /#.&()-]{1,60}?)\s*[:：=]\s*(?P<v>\S.*)$")
DIMENSION_ANNOTATION = re.compile(
    r"(?<![\w.])(?P<repeat>\d+\s*[x×]\s*)?"
    r"(?P<symbol>[Øø⌀@O�]|R\s*)?"
    r"(?P<number>[+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+))"
    r"(?P<unit>\s*(?:°|º|deg(?:rees?)?|mm|cm|in(?:ches)?|[\"']))?"
    r"(?![\w.])",
    re.IGNORECASE,
)
DIMENSION_TOKEN = re.compile(
    r"^(?:\d+\s*[x×]\s*)?(?:[Øø⌀@O�]|R\s*)?"
    r"[+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)"
    r"[sS]?(?:\s*(?:°|º|deg(?:rees?)?|mm|cm|in(?:ches)?|[\"']))?$",
    re.IGNORECASE,
)
DATE_VALUE = re.compile(
    r"(?<!\w)(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s+\d{1,2}(?:,?\s+\d{4})?|"
    r"\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{4})(?!\w)",
    re.IGNORECASE,
)
EMAIL_VALUE = re.compile(r"(?<![\w.+-])[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}(?![\w.-])", re.IGNORECASE)
URL_VALUE = re.compile(r"\bhttps?://[^\s<>\"']+", re.IGNORECASE)
PERCENT_VALUE = re.compile(r"(?<!\w)\d+(?:\.\d+)?\s?%(?!\w)")
PHONE_VALUE = re.compile(r"(?<!\w)\+?\d[\d().\-/ ]{5,}\d(?!\w)")
AMOUNT_VALUE = re.compile(
    r"(?<!\w)(?:[$€£]\s?\d{1,3}(?:,\d{3})*(?:\.\d{2})?|"
    r"\d+(?:,\d{3})*(?:\.\d{2})?\s?(?:USD|EUR|GBP))(?!\w)",
    re.IGNORECASE,
)
FIELD_LABEL_ALIASES: dict[str, tuple[str, ...]] = {
    "invoice number": ("invoice no", "invoice #", "bill number", "bill no"),
    "invoice date": ("date of invoice", "bill date"),
    "due date": ("payment due date", "due by"),
    "vendor name": ("supplier name", "vendor", "supplier", "seller"),
    "customer name": ("customer", "client", "buyer", "bill to"),
    "purchase order number": ("purchase order no", "po number", "po no", "po #"),
    "total amount": ("grand total", "total due", "amount due", "balance due"),
    "full name": ("candidate name", "applicant name", "employee name"),
    "email": ("e-mail", "email address", "contact email"),
    "phone": ("phone number", "telephone", "mobile", "contact number"),
    "reference number": ("reference no", "ref no", "document number", "document no", "record id"),
    "effective date": ("commencement date", "start date"),
    "end date": ("expiry date", "expiration date", "termination date"),
    "contract value": ("agreement value", "total contract value"),
    "drawing number": ("drawing no", "drawing #", "dwg no", "dwg #"),
    "revision": ("revision no", "rev", "rev no"),
    "sheet number": ("sheet no", "sheet #"),
    "part number": ("part no", "part #"),
    "project number": ("project no", "project #"),
}


def _find_tesseract() -> str | None:
    configured = os.getenv("TESSERACT_CMD", "").strip().strip('"')
    if configured:
        return shutil.which(configured) or (
            configured if Path(configured).is_file() else None
        )

    executable = shutil.which("tesseract")
    if executable:
        return executable

    if os.name == "nt":
        program_files = (
            os.getenv("ProgramFiles"),
            os.getenv("ProgramFiles(x86)"),
            r"C:\Program Files",
            r"C:\Program Files (x86)",
        )
        for root in dict.fromkeys(path for path in program_files if path):
            candidate = Path(root) / "Tesseract-OCR" / "tesseract.exe"
            if candidate.is_file():
                return str(candidate)
    return None


def has_ocr() -> bool:
    """Return True if pytesseract and the tesseract binary are available."""
    return bool(pytesseract and _find_tesseract())


def _word(x0, y0, x1, y1, w, h, text, line, page):
    """Word with bbox normalized to 0..1 (origin top-left)."""
    return {"text": text, "bbox": [x0 / w, y0 / h, x1 / w, y1 / h], "line": line, "page": page}


def _usable_ocr_word_count(words: list[dict[str, Any]]) -> int:
    count = 0
    for word in words:
        token = re.sub(r"[^a-z0-9]", "", str(word.get("text", "")).casefold())
        if len(token) >= 3 and (
            any(character.isalpha() for character in token) or len(token) >= 4
        ):
            count += 1
    return count


def _ocr_needs_retry(words: list[dict[str, Any]]) -> bool:
    if _usable_ocr_word_count(words) < 8:
        return True
    confidences = [
        float(word["ocr_confidence"])
        for word in words
        if isinstance(word.get("ocr_confidence"), (int, float))
    ]
    return bool(confidences) and sum(confidences) / len(confidences) < 0.45


def _ocr(
    img,
    page,
    warnings: list[str] | None = None,
    extraction_mode: str = "deep",
):
    mode = normalize_extraction_mode(extraction_mode)
    if not pytesseract:
        if warnings is not None:
            warnings.append(f"OCR is unavailable for page {page}: pytesseract is not installed.")
        return []
    tesseract_cmd = _find_tesseract()
    if not tesseract_cmd:
        if warnings is not None:
            configured = os.getenv("TESSERACT_CMD", "").strip()
            if configured:
                warnings.append(
                    f"OCR is unavailable for page {page}: TESSERACT_CMD does not point to "
                    f"a Tesseract executable: {configured}."
                )
            else:
                warnings.append(
                    f"OCR is unavailable for page {page}: the Tesseract executable was not found."
                )
        return []
    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    w, h = img.size
    try:
        d = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
    except Exception as exc:
        if warnings is not None:
            warnings.append(f"OCR failed for page {page}: {exc}")
        return []
    out = _ocr_words_from_data(d, page, w, h, line_suffix="base")
    if max(w, h) <= 1200 and _ocr_needs_retry(out):
        scale = min(4, max(2, math.ceil(1600 / max(w, h))))
        gray = ImageOps.grayscale(img)
        try:
            grayscale = ImageOps.autocontrast(gray)
        finally:
            gray.close()
        enlarged = grayscale.resize((w * scale, h * scale), Image.Resampling.LANCZOS)
        retry_errors = []
        try:
            for psm in (11, 6):
                try:
                    data = pytesseract.image_to_data(
                        enlarged,
                        output_type=pytesseract.Output.DICT,
                        config=f"--psm {psm}",
                    )
                except Exception as exc:
                    retry_errors.append(f"PSM {psm}: {exc}")
                    continue
                out = _merge_ocr_words(
                    out,
                    _ocr_words_from_data(
                        data,
                        page,
                        w,
                        h,
                        scale=scale,
                        min_confidence=20,
                        line_suffix=f"upscaled-{psm}",
                        keep_dimension_candidates=True,
                    ),
                )
            for index, (left, top, right, bottom) in enumerate(DETAIL_CROP_REGIONS):
                crop_box = (
                    round(left * w),
                    round(top * h),
                    round(right * w),
                    round(bottom * h),
                )
                crop = img.crop(crop_box)
                enlarged_crop = ImageOps.grayscale(crop).resize(
                    (crop.width * scale, crop.height * scale),
                    Image.Resampling.LANCZOS,
                )
                try:
                    try:
                        data = pytesseract.image_to_data(
                            enlarged_crop,
                            output_type=pytesseract.Output.DICT,
                            config="--psm 11",
                        )
                    except Exception as exc:
                        retry_errors.append(f"detail crop {index + 1}: {exc}")
                        continue
                    candidates = _ocr_words_from_data(
                        data,
                        page,
                        w,
                        h,
                        scale=scale,
                        min_confidence=20,
                        line_suffix=f"upscaled-crop-{index}",
                        keep_dimension_candidates=True,
                        offset=(crop_box[0], crop_box[1]),
                    )
                    candidates = [
                        word
                        for word in candidates
                        if DIMENSION_TOKEN.fullmatch(word["text"])
                        or re.fullmatch(r"\d+\s*[x×]", word["text"])
                    ]
                    out = _merge_ocr_words(out, candidates)
                finally:
                    enlarged_crop.close()
                    crop.close()
        finally:
            enlarged.close()
            grayscale.close()
        if retry_errors and warnings is not None:
            warnings.append(
                f"Some enhanced OCR passes failed on page {page}: "
                + "; ".join(retry_errors)
            )
        if out and warnings is not None:
            warnings.append(
                f"OCR used an enlarged low-resolution image pass on page {page}; "
                "verify technical dimensions."
            )
    elif mode == "deep" and max(w, h) > 1200 and _ocr_needs_retry(out):
        before = len(out)
        retry_errors = []
        for index, (left, top, right, bottom) in enumerate(DETAIL_CROP_REGIONS):
            crop_box = (
                round(left * w),
                round(top * h),
                round(right * w),
                round(bottom * h),
            )
            crop = img.crop(crop_box)
            gray = ImageOps.grayscale(crop)
            try:
                grayscale = ImageOps.autocontrast(gray)
            finally:
                gray.close()
            scale = min(3, max(1, math.ceil(1600 / max(crop.size))))
            enlarged_crop = grayscale.resize(
                (crop.width * scale, crop.height * scale),
                Image.Resampling.LANCZOS,
            )
            try:
                try:
                    data = pytesseract.image_to_data(
                        enlarged_crop,
                        output_type=pytesseract.Output.DICT,
                        config="--psm 11",
                    )
                except Exception as exc:
                    retry_errors.append(f"detail crop {index + 1}: {exc}")
                    continue
                candidates = _ocr_words_from_data(
                    data,
                    page,
                    w,
                    h,
                    scale=scale,
                    min_confidence=25,
                    line_suffix=f"deep-crop-{index}",
                    offset=(crop_box[0], crop_box[1]),
                )
                out = _merge_ocr_words(out, candidates)
            finally:
                enlarged_crop.close()
                grayscale.close()
                crop.close()
        if retry_errors and warnings is not None:
            warnings.append(
                f"Some detail-crop OCR passes failed on page {page}: "
                + "; ".join(retry_errors)
            )
        if len(out) > before and warnings is not None:
            warnings.append(
                f"OCR recovered additional text from detail crops on page {page}; "
                "verify technical callouts."
            )
    if not out and warnings is not None:
        warnings.append(f"OCR found no readable text on page {page}.")
    return out


def _ocr_words_from_data(
    data: dict[str, Any],
    page: int,
    width: int,
    height: int,
    *,
    scale: float = 1.0,
    min_confidence: float = 30,
    line_suffix: str = "",
    keep_dimension_candidates: bool = False,
    offset: tuple[float, float] = (0, 0),
) -> list[dict[str, Any]]:
    words = []
    for index, text in enumerate(data["text"]):
        token = text.strip()
        try:
            confidence = float(data["conf"][index])
        except (TypeError, ValueError):
            continue
        if not token or confidence <= min_confidence:
            continue
        if (
            keep_dimension_candidates
            and confidence <= 30
            and not DIMENSION_TOKEN.fullmatch(token)
        ):
            continue
        left = float(data["left"][index]) / scale + offset[0]
        top = float(data["top"][index]) / scale + offset[1]
        box_width = float(data["width"][index]) / scale
        box_height = float(data["height"][index]) / scale
        line = (
            f"{page}-{data['block_num'][index]}-{data['par_num'][index]}-"
            f"{data['line_num'][index]}-{line_suffix}"
        )
        word = _word(
            left,
            top,
            left + box_width,
            top + box_height,
            width,
            height,
            token,
            line,
            page,
        )
        word["ocr_confidence"] = confidence / 100
        words.append(word)
    return words


def _merge_ocr_words(
    existing: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged = list(existing)
    for candidate in candidates:
        match = next(
            (
                word
                for word in merged
                if word["text"].casefold() == candidate["text"].casefold()
                and max(
                    abs(left - right)
                    for left, right in zip(word["bbox"], candidate["bbox"])
                ) <= 0.015
            ),
            None,
        )
        if match is None:
            merged.append(candidate)
        elif candidate.get("ocr_confidence", 0) > match.get("ocr_confidence", 0):
            match.update(candidate)
    return merged


def _validate_page_selection(
    page_count: int,
    selected_pages: list[int] | set[int] | None,
) -> set[int] | None:
    if selected_pages is None:
        return None
    selected = set(selected_pages)
    if not selected or any(page < 1 or page > page_count for page in selected):
        raise ValueError(f"Selected pages must be between 1 and {page_count}.")
    return selected


def inspect_page_count(src: Path, out: Path) -> int:
    """Count pages without rendering or OCR so a user can choose pages first."""
    ext = src.suffix.lower()
    if ext in {".heic", ".heif"} and not HAS_HEIF:
        raise ValueError(f"{ext} requires 'pillow-heif' installed on the server")
    if ext in CONVERTIBLE_EXT:
        src = convert_to_pdf(src, out)
        ext = ".pdf"
    if ext in MUPDF_EXT:
        try:
            with pymupdf.open(src) as doc:
                page_count = len(doc)
        except Exception as exc:
            raise ValueError(f"Could not inspect document pages: {exc}") from exc
        if page_count > MAX_DOCUMENT_PAGES:
            raise DocumentLimitError(
                f"Document has {page_count} pages; maximum is {MAX_DOCUMENT_PAGES}"
            )
        if page_count < 1:
            raise ValueError("Document contains no pages.")
        return page_count
    try:
        with Image.open(src) as image:
            page_count = getattr(image, "n_frames", 1)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Unsupported file type: {ext or 'unknown'}") from exc
    max_pages = min(MAX_IMAGE_FRAMES, MAX_DOCUMENT_PAGES)
    if page_count > max_pages:
        raise DocumentLimitError(
            f"Image has too many frames; maximum is {max_pages}"
        )
    return page_count


def _render_mupdf(
    src: Path,
    out: Path,
    selected_pages: list[int] | set[int] | None = None,
    extraction_mode: str = "deep",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pages, words = [], []
    with pymupdf.open(src) as doc:
        if len(doc) > MAX_DOCUMENT_PAGES:
            raise DocumentLimitError(
                f"Document has {len(doc)} pages; maximum is {MAX_DOCUMENT_PAGES}"
            )
        selected = _validate_page_selection(len(doc), selected_pages)
        if len(doc) < 1:
            raise ValueError("Document contains no pages.")
        total_pixels = 0
        for i, p in enumerate(doc, 1):
            if selected is not None and i not in selected:
                continue
            width = math.ceil(p.rect.width * 150 / 72)
            height = math.ceil(p.rect.height * 150 / 72)
            page_pixels = width * height
            if page_pixels > MAX_IMAGE_PIXELS:
                raise DocumentLimitError(
                    f"Page {i} exceeds the {MAX_IMAGE_PIXELS:,}-pixel page limit"
                )
            total_pixels += page_pixels
            if total_pixels > MAX_DOCUMENT_PIXELS:
                raise DocumentLimitError(
                    f"Document exceeds the {MAX_DOCUMENT_PIXELS:,}-pixel limit"
                )
            name = f"page_{i}.png"
            pix = p.get_pixmap(dpi=150)
            pix.save(out / name)
            W, H = p.rect.width, p.rect.height
            ws = [
                _word(x0, y0, x1, y1, W, H, t, f"{i}-{b}-{l}", i)
                for x0, y0, x1, y1, t, b, l, _ in p.get_text("words")
            ]
            page_warnings = []
            if not ws:  # scanned page or vector-only SVG -> OCR
                with Image.open(out / name) as image:
                    ws = _ocr(image, i, page_warnings, extraction_mode)
            page = {"page": i, "image": name, "width": pix.width, "height": pix.height}
            if page_warnings:
                page["ocr_warning"] = "; ".join(page_warnings)
            pages.append(page)
            words += ws
    return pages, words


def normalize(
    src: Path,
    out: Path,
    selected_pages: list[int] | None = None,
    extraction_mode: str = "deep",
):
    mode = normalize_extraction_mode(extraction_mode)
    selected = set(selected_pages) if selected_pages is not None else None

    def render_image_with_ocr(path: Path):
        page_warnings: dict[int, list[str]] = {}

        def ocr_with_warnings(img, page):
            warnings: list[str] = []
            words = _ocr(img, page, warnings, mode)
            if warnings:
                page_warnings[page] = warnings
            return words

        pages, words = render_image_pages(
            path, out, ocr_with_warnings, selected_pages=selected
        )
        for page in pages:
            warnings = page_warnings.get(page["page"], [])
            if warnings:
                page["ocr_warning"] = "; ".join(warnings)
        return pages, words

    ext = src.suffix.lower()
    if ext in {".heic", ".heif"} and not HAS_HEIF:
        raise ValueError(f"{ext} requires 'pillow-heif' installed on the server")
    if ext in CONVERTIBLE_EXT:
        src = convert_to_pdf(src, out)
        ext = ".pdf"
    if ext in MUPDF_EXT:
        return _render_mupdf(src, out, selected, mode)
    if ext in IMG_EXT:
        return render_image_with_ocr(src)
    # Last-chance check for extensionless or misnamed image files
    try:
        return render_image_with_ocr(src)
    except (UnidentifiedImageError, OSError):
        raise ValueError(f"Unsupported file type: {ext or 'unknown'}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _orientation(width: int, height: int) -> str:
    if width > height:
        return "Landscape"
    if height > width:
        return "Portrait"
    return "Square"


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def _gps_coordinates(exif: Any) -> str | None:
    """Convert the standard EXIF DMS GPS fields to a compact decimal string."""
    try:
        gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    if not gps:
        return None

    def dms_to_decimal(values: Any, direction: Any) -> float | None:
        if not isinstance(values, (tuple, list)) or len(values) != 3:
            return None
        degrees, minutes, seconds = (_as_float(item) for item in values)
        decimal = degrees + minutes / 60 + seconds / 3600
        if str(direction).upper() in {"S", "W"}:
            decimal *= -1
        return decimal

    lat = dms_to_decimal(gps.get(2), gps.get(1))
    lon = dms_to_decimal(gps.get(4), gps.get(3))
    if lat is None or lon is None:
        return None
    return f"{lat:.6f}, {lon:.6f}"


def _image_embedded_metadata(image: Image.Image) -> dict[str, str | None]:
    try:
        exif = image.getexif()
    except (AttributeError, OSError):
        return {"creation_timestamp": None, "gps_coordinates": None}
    if not exif:
        return {"creation_timestamp": None, "gps_coordinates": None}
    creation = exif.get(36867) or exif.get(306)  # DateTimeOriginal, DateTime
    return {
        "creation_timestamp": str(creation) if creation else None,
        "gps_coordinates": _gps_coordinates(exif),
    }


def collect_metadata(
    src: Path,
    pages: list[dict[str, Any]],
    page_count: int | None = None,
) -> dict[str, Any]:
    """Return stable source-file and format metadata alongside extraction results."""
    stat = src.stat()
    ext = src.suffix.lower()
    metadata: dict[str, Any] = {
        "filename": src.name,
        "extension": ext or None,
        "mime_type": mimetypes.guess_type(src.name)[0] or "application/octet-stream",
        "size_bytes": stat.st_size,
        "sha256": _sha256(src),
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
        "page_count": page_count if page_count is not None else len(pages),
        "file_format": ext.lstrip(".").upper() or "Unknown",
        "orientation": None,
        "creation_timestamp": None,
        "gps_coordinates": None,
    }

    if ext in MUPDF_EXT:
        try:
            with pymupdf.open(src) as doc:
                document_properties = {
                    key: value for key, value in (doc.metadata or {}).items() if value
                }
                metadata["document_properties"] = document_properties
                metadata["creation_timestamp"] = document_properties.get("creationDate")
                if doc.page_count:
                    rect = doc[0].rect
                    metadata["orientation"] = _orientation(rect.width, rect.height)
                    metadata["first_page_size_points"] = {
                        "width": round(rect.width, 2),
                        "height": round(rect.height, 2),
                    }
        except Exception:
            # Rendering/extraction has already succeeded; container metadata is optional.
            pass
    else:
        try:
            with Image.open(src) as image:
                fmt = image.format or ext.lstrip(".").upper() or "unknown"
                metadata["mime_type"] = Image.MIME.get(fmt, metadata["mime_type"])
                metadata["file_format"] = fmt
                metadata["orientation"] = _orientation(image.width, image.height)
                metadata.update(_image_embedded_metadata(image))
                metadata["image_properties"] = {
                    "format": fmt,
                    "width": image.width,
                    "height": image.height,
                    "mode": image.mode,
                    "frame_count": getattr(image, "n_frames", 1),
                    "dpi": list(image.info["dpi"]) if image.info.get("dpi") else None,
                }
        except (UnidentifiedImageError, OSError):
            pass

    return metadata


def lines_of(words):
    g = {}
    for w in words:
        g.setdefault(w["line"], []).append(w)
    return [sorted(v, key=lambda w: w["bbox"][0]) for v in g.values()]


def page_texts_of(pages, words) -> list[tuple[int, str]]:
    """Build per-page text strings in reading order."""
    by_page: dict[int, list[dict[str, Any]]] = {p["page"]: [] for p in pages}
    for w in words:
        by_page.setdefault(w["page"], []).append(w)
    out = []
    for p in pages:
        pnum = p["page"]
        p_lines = lines_of(by_page.get(pnum, []))
        p_lines.sort(key=lambda ln: ln[0]["bbox"][1] if ln else 0.0)
        text = "\n".join(" ".join(w["text"] for w in ln) for ln in p_lines)
        out.append((pnum, text))
    return out


def _union(ws):
    b = [w["bbox"] for w in ws]
    return [min(x[0] for x in b), min(x[1] for x in b), max(x[2] for x in b), max(x[3] for x in b)]


def _field(key, value, conf, ws, grounding="ocr", fallback_source=None, status=None):
    source = {"page": ws[0]["page"], "bbox": _union(ws)} if ws else fallback_source
    resolved_grounding = grounding if ws else ("vision" if fallback_source else "none")
    if status is None:
        status = "auto" if source else "needs_review"
    return {
        "id": uuid.uuid4().hex[:8],
        "key": key,
        "value": value,
        "confidence": conf,
        "status": status,
        "grounding": resolved_grounding,
        "source": source,
    }


def _symbol(
    component_name,
    tag_number,
    conf,
    ws,
    fallback_source=None,
    component_source=None,
):
    source = {"page": ws[0]["page"], "bbox": _union(ws)} if ws else fallback_source
    symbol = {
        "id": uuid.uuid4().hex[:8],
        "component_name": component_name,
        "tag_number": tag_number,
        "confidence": conf,
        "status": "auto" if source else "needs_review",
        "grounding": "ocr" if ws else ("vision" if source else "none"),
        "source": source,
    }
    if component_source is not None:
        symbol["component_source"] = component_source
    return symbol


def _line_text_and_spans(line: list[dict[str, Any]]) -> tuple[str, list[tuple[int, int, dict[str, Any]]]]:
    chunks = []
    spans = []
    offset = 0
    for word in line:
        if chunks:
            offset += 1
        start = offset
        chunks.append(word["text"])
        offset += len(word["text"])
        spans.append((start, offset, word))
    return " ".join(chunks), spans


def _words_for_span(spans: list[tuple[int, int, dict[str, Any]]], start: int, end: int):
    return [word for word_start, word_end, word in spans if word_start < end and word_end > start]


def _schema_label_candidates(schema_fields: list[str] | None):
    candidates = []
    lookup = {}
    for field in schema_fields or []:
        aliases = (field, *FIELD_LABEL_ALIASES.get(_norm_text(field), ()))
        for alias in aliases:
            normalized = _norm_text(alias)
            if not normalized:
                continue
            lookup.setdefault(normalized, field)
            candidates.append((alias, field))
    candidates.sort(key=lambda item: len(item[0]), reverse=True)
    return candidates, lookup


def _canonical_rule_key(key: str, universal: bool, schema_lookup: dict[str, str]) -> str:
    key = key.strip()
    if universal:
        normalized = _norm_text(key)
        if normalized in {"category", "document category", "document type", "type"}:
            return "Document Category"
        if normalized in {"title", "document name"}:
            return "Document Title"
        if normalized in {
            "reference", "reference no", "reference number", "document number",
            "document no", "record id",
        }:
            return "Reference Number"
    return schema_lookup.get(_norm_text(key), key)


def heuristic_fields(
    words: list[dict[str, Any]],
    universal: bool = False,
    schema_fields: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Extract labeled and common typed values with OCR-backed source locations."""
    ordered_lines = sorted(
        lines_of(words),
        key=lambda line: (line[0]["page"], line[0]["bbox"][1], line[0]["bbox"][0]),
    )
    schema_candidates, schema_lookup = _schema_label_candidates(schema_fields)
    field_values = []
    parsed_lines = set()

    for line_index, line in enumerate(ordered_lines):
        text, spans = _line_text_and_spans(line)
        match = KV.match(text)
        if match:
            value = match["v"].strip()
            start, end = match.span("v")
            value_words = _words_for_span(spans, start, end)
            key = _canonical_rule_key(match["k"], universal, schema_lookup)
            if value and value_words:
                field_values.append(_field(key, value, 0.9, value_words))
                parsed_lines.add(line_index)
            continue

        schema_match = None
        for alias, field in schema_candidates:
            alias_pattern = re.escape(alias).replace(r"\ ", r"\s+")
            pattern = re.compile(
                rf"^\s*{alias_pattern}(?:\s*[:：=]\s*|\s+)(?P<value>\S.*)$",
                re.IGNORECASE,
            )
            schema_match = pattern.match(text)
            if schema_match:
                value = schema_match.group("value").strip()
                if value and not re.match(r"^(?:of|for|by|and|to)\b", value, re.IGNORECASE):
                    start, end = schema_match.span("value")
                    value_words = _words_for_span(spans, start, end)
                    if value_words:
                        field_values.append(
                            _field(field, value, 0.72, value_words, status="needs_review")
                        )
                        parsed_lines.add(line_index)
                break

        if schema_match:
            continue

        normalized_line = _norm_text(text)
        exact_field = next(
            (field for alias, field in schema_candidates if _norm_text(alias) == normalized_line),
            None,
        )
        if exact_field and line_index + 1 < len(ordered_lines):
            next_line = ordered_lines[line_index + 1]
            next_text, _ = _line_text_and_spans(next_line)
            gap = next_line[0]["bbox"][1] - max(word["bbox"][3] for word in line)
            if (
                next_line[0]["page"] == line[0]["page"]
                and 0 <= gap <= 0.08
                and not KV.match(next_text)
                and _norm_text(next_text) not in {
                    _norm_text(alias) for alias, _ in schema_candidates
                }
            ):
                field_values.append(
                    _field(exact_field, next_text.strip(), 0.58, next_line, status="needs_review")
                )
                parsed_lines.add(line_index + 1)

    existing = {(_norm_text(item["key"]), _norm_text(item["value"])) for item in field_values}
    typed_patterns = (
        (EMAIL_VALUE, "Email"),
        (URL_VALUE, "Website"),
        (DATE_VALUE, "Date"),
        (AMOUNT_VALUE, "Amount"),
        (PERCENT_VALUE, "Percentage"),
        (PHONE_VALUE, "Phone"),
    )
    for line_index, line in enumerate(ordered_lines):
        if line_index in parsed_lines:
            continue
        text, spans = _line_text_and_spans(line)
        if KV.match(text):
            continue
        excluded_spans = [
            match.span()
            for pattern in (DATE_VALUE, AMOUNT_VALUE)
            for match in pattern.finditer(text)
        ]
        for pattern, key in typed_patterns:
            for match in pattern.finditer(text):
                value = match.group(0).strip().rstrip(".,;:")
                value_end = match.start() + len(value)
                if key == "Phone":
                    digit_count = sum(character.isdigit() for character in value)
                    if not 7 <= digit_count <= 15 or any(
                        match.start() < excluded_end and value_end > excluded_start
                        for excluded_start, excluded_end in excluded_spans
                    ):
                        continue
                marker = (_norm_text(key), _norm_text(value))
                if not value or marker in existing:
                    continue
                value_words = _words_for_span(spans, match.start(), value_end)
                if value_words:
                    field_values.append(
                        _field(key, value, 0.65, value_words, status="needs_review")
                    )
                    existing.add(marker)
    return field_values


def _dimension_fields(
    words: list[dict[str, Any]],
    document_profile: str,
) -> list[dict[str, Any]]:
    profile_id = normalize_document_profile(document_profile)
    if profile_id not in {"engineering_drawing", "mechanical_drawing", "pid"}:
        return []

    field_key = "Dimensions / Callouts" if profile_id == "pid" else "Dimensions"
    words_by_page: dict[int, list[dict[str, Any]]] = {}
    for word in words:
        words_by_page.setdefault(word["page"], []).append(word)

    fields = []
    for _, page_words in sorted(words_by_page.items()):
        annotations: list[tuple[str, list[dict[str, Any]]]] = []
        for line in lines_of(page_words):
            text, spans = _line_text_and_spans(line)
            text = re.sub(
                r"(?P<prefix>(?:[rR]\s*)?(?:[Øø⌀@O�]\s*)?\d*[.,]\d*)[sS](?=$|\s|[°º])",
                lambda match: match.group("prefix") + "5",
                text,
            )
            for match in DIMENSION_ANNOTATION.finditer(text):
                number = match.group("number")
                if (
                    "." not in number
                    and "," not in number
                    and not match.group("symbol")
                    and not match.group("repeat")
                    and not match.group("unit")
                ):
                    continue
                source_words = _words_for_span(spans, *match.span())
                if not source_words:
                    continue
                value = " ".join(match.group().split())
                value = re.sub(
                    r"^[o@�](?=[+-]?(?:\d|[.,]))", "Ø", value, flags=re.I
                )
                bbox = tuple(round(item, 3) for item in _union(source_words))
                duplicate = next(
                    (
                        index
                        for index, (existing_value, existing_words) in enumerate(annotations)
                        if existing_value.casefold() == value.casefold()
                        and _bbox_iou(_union(existing_words), list(bbox)) > 0.5
                    ),
                    None,
                )
                if duplicate is None:
                    annotations.append((value, source_words))
                else:
                    previous_confidence = sum(
                        word.get("ocr_confidence", 0) for word in annotations[duplicate][1]
                    )
                    candidate_confidence = sum(
                        word.get("ocr_confidence", 0) for word in source_words
                    )
                    if candidate_confidence > previous_confidence:
                        annotations[duplicate] = (value, source_words)

        if not annotations:
            continue
        for value, source_words in annotations:
            confidences = [
                word["ocr_confidence"]
                for word in source_words
                if isinstance(word.get("ocr_confidence"), (int, float))
            ]
            confidence = (
                round(min(0.69, max(0.35, sum(confidences) / len(confidences) * 0.75)), 2)
                if confidences
                else 0.5
            )
            fields.append(_field(
                field_key,
                value,
                confidence,
                source_words,
                status="needs_review",
            ))
    return fields


def _merge_ocr_dimension_fields(
    fields: list[dict[str, Any]],
    words: list[dict[str, Any]],
    document_profile: str,
) -> list[dict[str, Any]]:
    merged = list(fields)
    dimension_keys = {"dimensions", "dimensions / callouts"}

    def compact(value: Any) -> str:
        return re.sub(r"[\s,;|]+", "", str(value)).casefold()

    for candidate in _dimension_fields(words, document_profile):
        source = candidate.get("source")
        if not isinstance(source, dict):
            continue
        candidate_page = source.get("page")
        candidate_value = compact(candidate.get("value", ""))
        already_present = any(
            str(existing.get("key", "")).casefold() in dimension_keys
            and (
                not isinstance(existing.get("source"), dict)
                or existing["source"].get("page") == candidate_page
            )
            and candidate_value
            and candidate_value in compact(existing.get("value", ""))
            for existing in merged
        )
        if not already_present:
            merged.append(candidate)
    return merged


def universal_auto_fields(
    words: list[dict[str, Any]],
    schema_fields: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Extract labeled values, common types, and a reviewable title for unknown documents."""
    fields = heuristic_fields(words, universal=True, schema_fields=schema_fields)
    seen_values = {_norm_text(item["value"]) for item in fields}
    ordered_lines = sorted(
        lines_of(words),
        key=lambda line: (line[0]["page"], line[0]["bbox"][1], line[0]["bbox"][0]),
    )

    if not any(item["key"].casefold() == "document title" for item in fields):
        for line in ordered_lines:
            text = " ".join(word["text"] for word in line).strip()
            if (
                text
                and len(text) <= 120
                and len(text.split()) <= 14
                and re.search(r"[A-Za-z]", text)
                and not KV.match(text)
                and not re.fullmatch(r"(?:page\s*)?\d+(?:\s+of\s+\d+)?", text, re.IGNORECASE)
                and _norm_text(text) not in seen_values
            ):
                fields.append(_field("Document Title", text, 0.55, line, status="needs_review"))
                seen_values.add(_norm_text(text))
                break
    return fields


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip()).lower()


def _compact_norm(s: str) -> str:
    return re.sub(r"[\s,]+", "", s.strip()).lower()


def _match_score(candidate_words: list[dict[str, Any]], target: str, compact_target: str) -> float:
    cand_raw = " ".join(w["text"] for w in candidate_words)
    cand = _norm_text(cand_raw)
    if cand == target:
        return 1.0
    r = difflib.SequenceMatcher(None, cand, target).ratio()
    if compact_target and len(compact_target) >= 3:
        cand_compact = _compact_norm(cand_raw)
        if cand_compact == compact_target:
            return 0.98
        r = max(r, difflib.SequenceMatcher(None, cand_compact, compact_target).ratio())
    return r


def _label_proximity_bonus(
    field_key: str | None,
    window: list[dict[str, Any]],
    line_words: list[dict[str, Any]],
) -> float:
    if not field_key or not window:
        return 0.0
    first = window[0]
    try:
        start = next(index for index, word in enumerate(line_words) if word is first)
    except StopIteration:
        return 0.0
    if not start:
        return 0.0

    field_label = _norm_text(field_key)
    labels = {field_label}
    for canonical, aliases in FIELD_LABEL_ALIASES.items():
        normalized_aliases = {_norm_text(alias) for alias in aliases}
        if field_label == canonical or field_label in normalized_aliases:
            labels.add(canonical)
            labels.update(normalized_aliases)
    prefix = " ".join(word["text"] for word in line_words[:start])
    prefix = re.sub(r"[\s:#]+$", "", _norm_text(prefix))
    if any(prefix == label or prefix.endswith(f" {label}") for label in labels if label):
        return 0.12
    return 0.0


def ground(
    value: str,
    words: list[dict[str, Any]],
    preferred_page: int | None = None,
    field_key: str | None = None,
):
    """Find the consecutive word run (single-line or multi-line) best matching `value`."""
    if not words or not value.strip():
        return None, 0.0

    target = _norm_text(value)
    compact_target = _compact_norm(value)
    n = max(1, len(target.split()))
    min_w, max_w = max(1, n - 1), n + 2

    best_rank = -1.0
    best_score = 0.0
    best_win = None
    words_by_line: dict[tuple[Any, Any], list[dict[str, Any]]] = {}
    for word in words:
        line = word.get("line")
        if line is not None:
            words_by_line.setdefault((word.get("page"), line), []).append(word)
    for line_words in words_by_line.values():
        line_words.sort(key=lambda word: word["bbox"][0])

    def label_bonus(window: list[dict[str, Any]]) -> float:
        first = window[0]
        line_words = words_by_line.get((first.get("page"), first.get("line")), [])
        return _label_proximity_bonus(field_key, window, line_words)

    # Pass 1: Single-line sliding window (handles exact/fuzzy & OCR token splits)
    for ln in lines_of(words):
        ln_len = len(ln)
        for win_size in range(min_w, min(max_w, ln_len) + 1):
            for i in range(ln_len - win_size + 1):
                win = ln[i : i + win_size]
                score = _match_score(win, target, compact_target)
                bonus = 0.03 if (preferred_page and win[0]["page"] == preferred_page) else 0.0
                rank = score + bonus + label_bonus(win)
                if rank > best_rank:
                    best_rank, best_score, best_win = rank, score, win

    if best_score >= 0.84:
        return best_win, best_score

    # Pass 2: Multi-line reading-order sliding window within each page
    by_page: dict[int, list[dict[str, Any]]] = {}
    for w in words:
        by_page.setdefault(w["page"], []).append(w)

    for pnum, pwords in by_page.items():
        ordered = sorted(pwords, key=lambda w: (round(w["bbox"][1], 3), w["bbox"][0]))
        p_len = len(ordered)
        for win_size in range(min_w, min(max_w + 1, p_len) + 1):
            for i in range(p_len - win_size + 1):
                win = ordered[i : i + win_size]
                # Guard against spanning across unrelated distant sections on the page
                bbox = _union(win)
                if (bbox[3] - bbox[1]) > 0.35 and n < 12:
                    continue
                score = _match_score(win, target, compact_target)
                bonus = 0.03 if (preferred_page and pnum == preferred_page) else 0.0
                rank = score + bonus + label_bonus(win)
                if rank > best_rank:
                    best_rank, best_score, best_win = rank, score, win

    return (best_win, best_score) if best_score >= 0.84 else (None, best_score)


def _create_detail_crop_views(
    pages: list[dict[str, Any]],
    out: Path,
    crop_dir: Path,
) -> tuple[list[tuple[int, Path]], dict[int, tuple[int, int]]]:
    views = []
    layouts = {}
    for page in pages:
        image_path = out / page["image"]
        if not image_path.is_file():
            continue
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        try:
            width, height = image.size
            rows, columns = diagram_detail_layout(width, height)
            layouts[page["page"]] = (rows, columns)
            for index, (left, top, right, bottom) in enumerate(
                diagram_detail_regions(width, height)
            ):
                box = (
                    round(width * left),
                    round(height * top),
                    round(width * right),
                    round(height * bottom),
                )
                crop_path = crop_dir / f"page-{page['page']}-crop-{index + 1}.jpg"
                crop = image.crop(box)
                try:
                    crop.save(crop_path, format="JPEG", quality=92)
                finally:
                    crop.close()
                views.append((page["page"], crop_path))
        finally:
            image.close()
    return views, layouts


def _merge_llm_items(first: list[dict[str, Any]], second: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged = []
    indices = {}
    for item in [*first, *second]:
        signature = (
            str(item.get("key") or "").casefold(),
            str(item.get("value") or "").casefold(),
            item.get("page"),
        )
        index = indices.get(signature)
        if index is None:
            indices[signature] = len(merged)
            merged.append(dict(item))
            continue
        current = merged[index]
        if current.get("bbox") is None and item.get("bbox") is not None:
            current["bbox"] = item["bbox"]
        if (
            item.get("confidence") is not None
            and (
                current.get("confidence") is None
                or item["confidence"] > current["confidence"]
            )
        ):
            current["confidence"] = item["confidence"]
    return merged


def _merge_llm_symbols(
    first: list[dict[str, Any]],
    second: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged = [dict(item) for item in first]
    generic_names = {"", "part", "item", "component", "symbol"}
    for item in second:
        tag_number = str(item.get("tag_number") or "").strip()
        name = str(item.get("component_name") or "").strip()
        page = item.get("page")
        bbox = item.get("bbox")
        match = None
        for current in merged:
            current_tag = str(current.get("tag_number") or "").strip()
            if page != current.get("page"):
                continue
            if tag_number and current_tag:
                if tag_number.casefold() == current_tag.casefold():
                    match = current
                    break
                continue
            current_name = str(current.get("component_name") or "").strip()
            current_bbox = current.get("bbox")
            if (
                name.casefold() == current_name.casefold()
                and bbox
                and current_bbox
                and len(bbox) == len(current_bbox)
                and max(abs(left - right) for left, right in zip(bbox, current_bbox)) <= 0.05
            ):
                match = current
                break
        if match is None:
            merged.append(dict(item))
            continue
        if tag_number and not match.get("tag_number"):
            match["tag_number"] = tag_number
        current_name = str(match.get("component_name") or "").strip()
        if (
            current_name.casefold().strip(" .:-#0123456789") in generic_names
            or len(name) > len(current_name)
        ):
            match["component_name"] = name
        if match.get("bbox") is None and bbox is not None:
            match["bbox"] = bbox
        if (
            item.get("confidence") is not None
            and (
                match.get("confidence") is None
                or item["confidence"] > match["confidence"]
            )
        ):
            match["confidence"] = item["confidence"]
    return merged


def _merge_visual_passes(
    first: dict[str, Any] | None,
    second: dict[str, Any] | None,
    *,
    inventory_label: str,
    second_error: Exception | None = None,
) -> dict[str, Any] | None:
    if first is None:
        if second is None:
            return None
        merged = dict(second)
        warnings = [
            f"The full-page extraction did not produce a result; the focused {inventory_label} crop pass was used."
        ]
    else:
        merged = dict(first)
        warnings = []
        if second is not None:
            merged["items"] = _merge_llm_items(
                first.get("items", []), second.get("items", [])
            )
            merged["symbols"] = _merge_llm_symbols(
                first.get("symbols", []), second.get("symbols", [])
            )
            models = [
                model for model in (first.get("model"), second.get("model")) if model
            ]
            merged["model"] = ", ".join(dict.fromkeys(
                model for value in models for model in value.split(", ")
            ))
            merged["vision_used"] = bool(
                first.get("vision_used") or second.get("vision_used")
            )
            if not merged.get("document_type"):
                merged["document_type"] = second.get("document_type")
        elif second_error is not None:
            warnings.append(
                f"The focused {inventory_label} crop pass could not complete; review the result."
            )

    warnings.extend(
        warning
        for warning in (
            first.get("vision_fallback") if first else None,
            second.get("vision_fallback") if second else None,
        )
        if warning
    )
    merged["vision_fallback"] = "; ".join(dict.fromkeys(warnings)) or None
    return merged


def _bbox_iou(first: list[float], second: list[float]) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def _merge_pid_yolo_detections(
    symbols: list[dict[str, Any]],
    detections: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged = [dict(symbol) for symbol in symbols]
    generic_names = {"", "part", "item", "component", "symbol"}
    for detection in detections:
        label = str(detection["label"]).replace("_", " ").strip()
        page = detection["page"]
        bbox = detection["bbox"]
        best_match = None
        best_overlap = 0.0
        for symbol in merged:
            component_source = symbol.get("component_source") or symbol.get("source")
            if not isinstance(component_source, dict) or component_source.get("page") != page:
                continue
            symbol_bbox = component_source.get("bbox")
            if not isinstance(symbol_bbox, list) or len(symbol_bbox) != 4:
                continue
            overlap = _bbox_iou(symbol_bbox, bbox)
            if overlap > best_overlap:
                best_match = symbol
                best_overlap = overlap

        detector_metadata = {
            "model": "yolo11n-research",
            "label": label,
            "confidence": detection["confidence"],
        }
        if best_match is not None and best_overlap >= 0.2:
            best_match["detector"] = detector_metadata
            if (
                str(best_match.get("component_name") or "")
                .casefold()
                .strip(" .:-#0123456789")
                in generic_names
            ):
                best_match["component_name"] = label
            best_match.setdefault(
                "component_source", {"page": page, "bbox": bbox}
            )
            continue

        merged.append({
            "id": uuid.uuid4().hex[:8],
            "component_name": label,
            "tag_number": "",
            "confidence": round(detection["confidence"], 2),
            "status": "needs_review",
            "grounding": "vision",
            "source": {"page": page, "bbox": bbox},
            "component_source": {"page": page, "bbox": bbox},
            "detector": detector_metadata,
        })
    return merged


def _pid_ocr_tag_candidates(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped = defaultdict(list)
    for word in words:
        page = word.get("page")
        bbox = word.get("bbox")
        if isinstance(page, int) and isinstance(bbox, list) and len(bbox) == 4:
            grouped[(page, str(word.get("line") or ""))].append(word)

    candidates = {}
    for (page, _), line_words in grouped.items():
        line_words.sort(key=lambda word: word["bbox"][0])
        for start in range(len(line_words)):
            for end in range(start + 1, min(len(line_words), start + 4) + 1):
                window = line_words[start:end]
                tag = "".join(str(word.get("text") or "").strip() for word in window)
                tag = tag.strip(".,;:()[]{}<>")
                if not PID_TAG_PATTERN.fullmatch(tag):
                    continue
                confidences = [
                    float(word["ocr_confidence"])
                    for word in window
                    if isinstance(word.get("ocr_confidence"), (int, float))
                ]
                confidence = min(confidences) if confidences else 1.0
                signature = (page, tag.casefold())
                candidate = {
                    "page": page,
                    "tag": tag,
                    "bbox": _union(window),
                    "confidence": confidence,
                }
                previous = candidates.get(signature)
                if previous is None or confidence > previous["confidence"]:
                    candidates[signature] = candidate
    return list(candidates.values())


def _associate_ocr_tags_to_symbols(
    symbols: list[dict[str, Any]],
    words: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    candidates = _pid_ocr_tag_candidates(words)
    if not candidates or not symbols:
        return symbols

    grid_size = 20
    tag_cells = defaultdict(list)
    for tag_index, candidate in enumerate(candidates):
        x0, y0, x1, y1 = candidate["bbox"]
        cell_x = min(grid_size - 1, max(0, int(((x0 + x1) / 2) * grid_size)))
        cell_y = min(grid_size - 1, max(0, int(((y0 + y1) / 2) * grid_size)))
        tag_cells[(candidate["page"], cell_x, cell_y)].append(tag_index)

    existing_tags = set()
    for symbol in symbols:
        if not symbol.get("tag_number"):
            continue
        source = symbol.get("source")
        page = source.get("page") if isinstance(source, dict) else None
        existing_tags.add((page, str(symbol["tag_number"]).casefold()))
    symbol_edges = defaultdict(list)
    tag_edges = defaultdict(list)
    for symbol_index, symbol in enumerate(symbols):
        if symbol.get("tag_number"):
            continue
        component_source = symbol.get("component_source") or symbol.get("source")
        if not isinstance(component_source, dict):
            continue
        page = component_source.get("page")
        bbox = component_source.get("bbox")
        if not isinstance(page, int) or not isinstance(bbox, list) or len(bbox) != 4:
            continue
        x0, y0, x1, y1 = bbox
        width = max(x1 - x0, 0.01)
        height = max(y1 - y0, 0.01)
        pad_x = max(0.04, width * 2.0)
        pad_y = max(0.05, height * 2.5)
        left, right = max(0.0, x0 - pad_x), min(1.0, x1 + pad_x)
        top, bottom = max(0.0, y0 - pad_y), min(1.0, y1 + pad_y)
        first_x = max(0, int(left * grid_size))
        last_x = min(grid_size - 1, int(right * grid_size))
        first_y = max(0, int(top * grid_size))
        last_y = min(grid_size - 1, int(bottom * grid_size))
        nearby_tags = set()
        for cell_x in range(first_x, last_x + 1):
            for cell_y in range(first_y, last_y + 1):
                nearby_tags.update(tag_cells.get((page, cell_x, cell_y), []))
        symbol_x, symbol_y = (x0 + x1) / 2, (y0 + y1) / 2
        for tag_index in nearby_tags:
            candidate = candidates[tag_index]
            if (page, candidate["tag"].casefold()) in existing_tags:
                continue
            tag_x0, tag_y0, tag_x1, tag_y1 = candidate["bbox"]
            tag_x, tag_y = (tag_x0 + tag_x1) / 2, (tag_y0 + tag_y1) / 2
            if not (left <= tag_x <= right and top <= tag_y <= bottom):
                continue
            distance = math.hypot(
                (tag_x - symbol_x) / pad_x,
                (tag_y - symbol_y) / pad_y,
            )
            if distance <= 1.25:
                symbol_edges[symbol_index].append((distance, tag_index))
                tag_edges[tag_index].append((distance, symbol_index))

    def unambiguous_best(edges):
        ranked = sorted(edges)
        return (
            ranked[0][1]
            if ranked and (len(ranked) == 1 or ranked[1][0] - ranked[0][0] >= 0.15)
            else None
        )

    for symbol_index, edges in symbol_edges.items():
        tag_index = unambiguous_best(edges)
        if tag_index is None or unambiguous_best(tag_edges[tag_index]) != symbol_index:
            continue
        candidate = candidates[tag_index]
        symbol = symbols[symbol_index]
        symbol["tag_number"] = candidate["tag"]
        symbol["tag_source"] = {
            "page": candidate["page"],
            "bbox": candidate["bbox"],
        }
        symbol["tag_grounding"] = "ocr"
        symbol["tag_confidence"] = round(candidate["confidence"], 2)

    return symbols


def llm_fields(
    pages: list[dict[str, Any]],
    words: list[dict[str, Any]],
    out: Path,
    provider: str | None = None,
    model: str | None = None,
    schema_fields: list[str] | None = None,
    instructions: str | None = None,
    vision: bool = True,
    document_profile: str = "auto",
    extraction_mode: str = "deep",
) -> dict[str, Any]:
    """Extract fields with configured LLM (vision + text) and ground to page/bbox."""
    page_texts = page_texts_of(pages, words)
    valid_pages = {p["page"] for p in pages}
    profile_id = normalize_document_profile(document_profile)
    visual_inventory_profile = vision and profile_id in {
        "engineering_drawing", "mechanical_drawing", "pid",
    }
    first_error = None
    try:
        res = extract_with_llm(
            page_texts=page_texts,
            page_images=[(p["page"], out / p["image"]) for p in pages],
            provider=provider,
            model=model,
            schema_fields=schema_fields,
            instructions=instructions,
            vision=vision,
            document_profile=document_profile,
            extraction_mode=extraction_mode,
        )
    except LLMExtractionError as exc:
        if not visual_inventory_profile:
            raise
        res = None
        first_error = exc

    if visual_inventory_profile and normalize_extraction_mode(extraction_mode) == "deep":
        focused_inventory_needed = profile_id == "pid" or res is None or (
            not res.get("symbols")
            and not any(
                str(item.get("key") or "").casefold() in (
                    {"feature symbol inventory"}
                    if profile_id == "mechanical_drawing"
                    else {"symbol inventory", "feature symbol inventory"}
                )
                for item in res.get("items", [])
            )
        )
    else:
        focused_inventory_needed = False

    if focused_inventory_needed:
        second_res = None
        second_error = None
        if profile_id == "pid":
            inventory_label = "P&ID symbol-and-tag"
            focused_instructions = (
                "Focused P&ID symbol-and-tag inventory pass. Identify every distinct, "
                "clearly visible valve, instrument, equipment item, and other P&ID symbol. "
                "Return one symbols entry per physical component, with its exact visible "
                "tag number and the most specific name supported by the drawing legend or "
                "label. Leave the tag empty when none is legible; never invent a tag or "
                "component name. Do not list dimensions or line segments as components."
            )
        elif profile_id == "mechanical_drawing":
            inventory_label = "mechanical component/feature"
            focused_instructions = (
                "Focused mechanical drawing pass. Decide whether this is an assembly or a "
                "single-piece part. For an assembly, identify every distinct visible physical "
                "component in `symbols` with its exact BOM/balloon name and tag when available. "
                "For a single-piece part, do not report holes, slots, radii, dimensions, or "
                "repeated views as separate components; add a `Feature Symbol Inventory` field "
                "listing the distinct, clearly visible geometric features instead. Inspect "
                "these overlapping crops systematically and use original-page coordinates."
            )
        else:
            inventory_label = "engineering drawing symbol/component"
            focused_instructions = (
                "Focused engineering drawing pass. Identify every distinct, clearly visible "
                "symbol, tagged equipment item, or assembly component in `symbols`, resolving "
                "names from the legend/BOM when possible. For a single-piece mechanical part, "
                "put geometric features in `Feature Symbol Inventory`, not `symbols`. Preserve "
                "visible tags exactly and do not infer missing connections."
            )
        with tempfile.TemporaryDirectory(prefix="idp-detail-crops-") as crop_directory:
            crop_views, crop_layouts = _create_detail_crop_views(
                pages, out, Path(crop_directory)
            )
            if crop_views:
                crop_descriptions = []
                page_sizes = {
                    page["page"]: (page["width"], page["height"])
                    for page in pages
                }
                for page_number, (rows, columns) in crop_layouts.items():
                    width, height = page_sizes[page_number]
                    regions = diagram_detail_regions(width, height)
                    bounds = ", ".join(
                        f"{index + 1}={tuple(round(value, 3) for value in region)}"
                        for index, region in enumerate(regions)
                    )
                    crop_descriptions.append(
                        f"page {page_number}: {rows} rows x {columns} columns; "
                        f"tile bounds [left,top,right,bottom]: {bounds}"
                    )
                crop_instructions = (
                    focused_instructions
                    + " Images are overlapping detail crops grouped by original page; "
                    "within each page, tiles are ordered left-to-right, then top-to-bottom. "
                    + "; ".join(crop_descriptions)
                    + ". Return page numbers and normalized bounding boxes in coordinates "
                    "of the original full page, not the crop. Deduplicate a component visible "
                    "in overlapping crops."
                )
                if instructions and instructions.strip():
                    crop_instructions = f"{instructions.strip()}\n\n{crop_instructions}"
                try:
                    second_res = extract_with_llm(
                        page_texts=page_texts,
                        page_images=crop_views,
                        provider=provider,
                        model=model,
                        schema_fields=schema_fields,
                        instructions=crop_instructions,
                        vision=True,
                        document_profile="pid",
                        include_diagram_details=False,
                        max_pages_per_batch=1,
                        extraction_mode=extraction_mode,
                    )
                except LLMExtractionError as exc:
                    second_error = exc
            else:
                second_error = LLMExtractionError(
                    f"No page images were available for the focused {inventory_label} pass"
                )

        res = _merge_visual_passes(
            res,
            second_res,
            inventory_label=inventory_label,
            second_error=second_error,
        )
        if res is None:
            raise LLMExtractionError(
                f"Full-page extraction failed: {first_error}; "
                f"focused P&ID crop pass failed: {second_error}"
            ) from (second_error or first_error)
    elif res is None:
        raise LLMExtractionError("LLM extraction produced no result")

    fields = []
    for it in res["items"]:
        v = it["value"]
        ws, score = ground(
            v, words, preferred_page=it.get("page"), field_key=it["key"]
        )
        if ws:
            grounding_confidence = round(score, 2)
            model_confidence = it["confidence"]
            conf = round(model_confidence, 2) if model_confidence is not None else grounding_confidence
            status = (
                "auto"
                if conf >= 0.7 and grounding_confidence >= 0.9
                else "needs_review"
            )
            field = _field(it["key"], v, conf, ws, grounding="ocr", status=status)
            field["model_confidence"] = model_confidence
            field["grounding_confidence"] = grounding_confidence
            fields.append(field)
        elif it.get("bbox") and it.get("page") in valid_pages:
            model_confidence = it["confidence"]
            conf = round(model_confidence if model_confidence is not None else 0.75, 2)
            fallback_src = {"page": it["page"], "bbox": it["bbox"]}
            status = "auto" if conf >= 0.7 else "needs_review"
            field = _field(
                it["key"], v, conf, None, grounding="vision",
                fallback_source=fallback_src, status=status,
            )
            field["model_confidence"] = model_confidence
            field["grounding_confidence"] = None
            fields.append(field)
        else:
            model_confidence = it["confidence"]
            conf = round(model_confidence if model_confidence is not None else 0.4, 2)
            field = _field(it["key"], v, conf, None, grounding="none", status="needs_review")
            field["model_confidence"] = model_confidence
            field["grounding_confidence"] = None
            fields.append(field)

    symbols = []
    for item in res["symbols"]:
        tag_number = item["tag_number"]
        ws, score = ground(tag_number, words, preferred_page=item.get("page")) if tag_number else (None, 0.0)
        confidence = round(score, 2) if ws else round(item["confidence"] if item["confidence"] is not None else 0.4, 2)
        fallback_source = (
            {"page": item["page"], "bbox": item["bbox"]}
            if item.get("bbox") and item.get("page") in valid_pages else None
        )
        component_source = (
            {"page": item["page"], "bbox": item["bbox"]}
            if item.get("bbox") and item.get("page") in valid_pages
            else None
        )
        symbols.append(_symbol(
            item["component_name"],
            tag_number,
            confidence,
            ws,
            fallback_source,
            component_source,
        ))

    engine = "llm+vision" if res["vision_used"] else "llm+grounding"
    return {
        "engine": engine,
        "provider": res["provider"],
        "model": res["model"],
        "requested_model": res["requested_model"],
        "document_type": res["document_type"],
        "document_profile": res["document_profile"],
        "extraction_mode": res.get(
            "extraction_mode", normalize_extraction_mode(extraction_mode)
        ),
        "llm_warning": res["vision_fallback"],
        "pages_processed": res["pages_processed"],
        "batch_count": res["batch_count"],
        "fields": fields,
        "symbols": symbols,
    }


def extract_fields(
    pages: list[dict[str, Any]],
    words: list[dict[str, Any]],
    out: Path,
    doc_id: str,
    filename: str,
    provider: str | None = None,
    model: str | None = None,
    schema_fields: list[str] | None = None,
    instructions: str | None = None,
    vision: bool = True,
    strict: bool = False,
    metadata: dict[str, Any] | None = None,
    document_profile: str = "auto",
    extraction_mode: str = "deep",
    ocr_extraction_mode: str | None = None,
) -> dict[str, Any]:
    """Run LLM extraction (or heuristic fallback) on normalized pages and words."""
    llm_error = None
    extracted = None
    req_provider = (provider or "auto").strip().lower()
    requested_profile = normalize_document_profile(document_profile)
    mode = normalize_extraction_mode(extraction_mode)
    page_texts = page_texts_of(pages, words)
    detected = classify_document("\n".join(text for _, text in page_texts))
    profile_id = (
        requested_profile
        if requested_profile != "auto"
        else detected["selected_profile"]
    )
    profile = get_document_profile(profile_id)
    classification = {
        "detected_document_type": detected["detected_document_type"],
        "candidate_profile": detected["candidate_profile"],
        "selected_profile": profile_id,
        "profile_version": profile["version"],
        "confidence": detected["confidence"] if requested_profile == "auto" else None,
        "auto_fallback_used": requested_profile == "auto" and profile_id == "auto",
        "method": (
            "local_ocr_text"
            if requested_profile == "auto"
            else "user_selected_profile"
        ),
        "evidence": detected["evidence"],
    }
    effective_schema_fields = schema_fields or list(get_document_profile(profile_id)["fields"])

    def run_llm(provider_id: str, requested_model: str | None = model) -> dict[str, Any]:
        return llm_fields(
            pages=pages,
            words=words,
            out=out,
            provider=provider_id,
            model=requested_model,
            schema_fields=effective_schema_fields,
            instructions=instructions,
            vision=vision,
            document_profile=profile_id,
            extraction_mode=mode,
        )

    primary_provider_id = req_provider if req_provider != "auto" else None
    primary_error: Exception | None = None
    fallback_error: Exception | None = None
    fallback_warning = None
    profile_route_warning = None
    if req_provider != "heuristic":
        try:
            cfg = resolve_provider(req_provider)
            if cfg is not None:
                primary_provider_id = cfg["id"]
                extracted = run_llm(primary_provider_id)
            elif strict:
                raise LLMConfigError("No LLM provider is configured. Set a Gemini or OpenRouter API key.")
        except (LLMConfigError, LLMExtractionError) as exc:
            primary_error = exc
        except Exception as exc:
            primary_error = LLMExtractionError(f"LLM extraction failed: {exc}")

        gemini_failover = req_provider == "gemini" or (
            req_provider == "auto" and primary_provider_id == "gemini"
        )
        if primary_error is not None and gemini_failover:
            try:
                resolve_provider("openrouter")
                extracted = run_llm("openrouter", requested_model=None)
                fallback_warning = (
                    f"Gemini failed ({primary_error}); extraction succeeded via OpenRouter."
                )
            except Exception as exc:
                fallback_error = exc

        if extracted is None and primary_error is not None:
            if gemini_failover:
                llm_error = (
                    f"Gemini failed: {primary_error}; "
                    f"OpenRouter fallback failed: {fallback_error}"
                )
            else:
                llm_error = str(primary_error)

        if extracted is not None and requested_profile == "auto" and profile_id == "auto":
            visual_document_type = normalize_document_type_label(
                extracted.get("document_type")
            )
            if not visual_document_type:
                visual_document_type = next(
                    (
                        normalize_document_type_label(item.get("value"))
                        for item in extracted.get("fields", [])
                        if str(item.get("key") or "").casefold()
                        in {"document category", "document type"}
                        and normalize_document_type_label(item.get("value"))
                    ),
                    None,
                )
            visual_profile = profile_for_document_type(visual_document_type)
            if visual_document_type:
                profile_label = (
                    get_document_profile(visual_profile)["label"]
                    if visual_profile
                    else str(visual_document_type).strip()
                )
                profile_id = visual_profile or "auto"
                profile = get_document_profile(profile_id)
                classification = {
                    **classification,
                    "detected_document_type": profile_label,
                    "candidate_profile": visual_profile,
                    "selected_profile": profile_id,
                    "profile_version": profile["version"],
                    "confidence": None,
                    "auto_fallback_used": visual_profile is None,
                    "method": "llm_vision",
                    "evidence": ["multimodal visual document classification"],
                }
            else:
                classification = {
                    **classification,
                    "selected_profile": "auto",
                    "confidence": None,
                    "auto_fallback_used": True,
                    "method": "llm_vision",
                    "evidence": [
                        "multimodal visual classification could not determine a category"
                    ],
                }
            if visual_profile:
                effective_schema_fields = schema_fields or list(
                    get_document_profile(visual_profile)["fields"]
                )
            if visual_profile and mode == "deep":
                try:
                    extracted = run_llm(
                        extracted.get("provider"),
                        extracted.get("model"),
                    )
                except (LLMConfigError, LLMExtractionError) as exc:
                    warning = (
                        f"Visual classification selected {profile_label}, but the "
                        f"profile-specific extraction pass failed: {exc}"
                    )
                    profile_route_warning = warning
                    if not extracted.get("fields") and not extracted.get("symbols"):
                        extracted = None
                    else:
                        previous_warning = extracted.get("llm_warning")
                        extracted["llm_warning"] = "; ".join(
                            value for value in (previous_warning, warning) if value
                        )

    if extracted is None:
        fields = (
            universal_auto_fields(words, schema_fields=effective_schema_fields)
            if profile_id == "auto"
            else heuristic_fields(words, schema_fields=effective_schema_fields)
        )
        extracted = {
            "engine": "heuristic",
            "provider": None,
            "model": None,
            "requested_model": None,
            "document_type": None,
            "document_profile": profile_id,
            "extraction_mode": mode,
            "llm_warning": None,
            "fields": fields,
            "symbols": [],
        }

    if profile_route_warning and not extracted.get("llm_warning"):
        extracted["llm_warning"] = profile_route_warning

    fields = _merge_ocr_dimension_fields(
        list(extracted["fields"]),
        words,
        profile_id,
    )

    result = {
        "id": doc_id,
        "filename": filename,
        "engine": extracted["engine"],
        "provider": extracted["provider"],
        "model": extracted["model"],
        "requested_model": extracted["requested_model"],
        "document_type": normalize_document_type_label(
            extracted.get("document_type")
        ) or (
            detected["detected_document_type"]
            if detected["detected_document_type"] != "unknown"
            else None
        ),
        "document_profile": profile_id,
        "extraction_mode": mode,
        "ocr_extraction_mode": ocr_extraction_mode or mode,
        "requested_document_profile": requested_profile,
        "classification": classification,
        "schema_fields": effective_schema_fields,
        "instructions": instructions or "",
        "llm_error": llm_error,
        "provider_fallback_warning": fallback_warning,
        "ocr_warnings": [
            page["ocr_warning"] for page in pages if page.get("ocr_warning")
        ],
        "llm_warning": extracted.get("llm_warning"),
        "fields": fields,
        "symbols": extracted["symbols"],
        "pages": [{**p, "url": f"/files/{doc_id}/{p['image']}"} for p in pages],
        "metadata": metadata or {},
    }
    if profile_id == "pid":
        detector_runs = []
        detections = []
        for page in pages:
            run = run_pid_yolo(out / page["image"])
            page_detections = [
                {**detection, "page": page["page"]}
                for detection in run["detections"]
            ]
            detections.extend(page_detections)
            detector_runs.append({
                "page": page["page"],
                "status": run["status"],
                "detection_count": len(page_detections),
                "message": run["message"],
            })

        if not detector_runs:
            detection_status = "unavailable"
        elif all(run["status"] == "completed" for run in detector_runs):
            detection_status = "completed"
        elif all(run["status"] == "unavailable" for run in detector_runs):
            detection_status = "unavailable"
        elif all(run["status"] == "failed" for run in detector_runs):
            detection_status = "failed"
        else:
            detection_status = "partial"

        result["symbols"] = _merge_pid_yolo_detections(
            result["symbols"], detections
        )
        result["symbols"] = _associate_ocr_tags_to_symbols(
            result["symbols"], words
        )
        result["symbol_detection"] = {
            "status": detection_status,
            "model": "yolo11n-research",
            "purpose": "research",
            "runs": detector_runs,
            "detections": detections,
        }
    return result


def process(
    src: Path,
    out: Path,
    doc_id: str,
    provider: str | None = None,
    model: str | None = None,
    schema_fields: list[str] | None = None,
    instructions: str | None = None,
    vision: bool = True,
    strict: bool = False,
    document_profile: str = "auto",
    selected_pages: list[int] | None = None,
    original_page_count: int | None = None,
    extraction_mode: str = "deep",
) -> dict[str, Any]:
    mode = normalize_extraction_mode(extraction_mode)
    pages, words = normalize(src, out, selected_pages, mode)
    (out / "words.json").write_text(json.dumps(words))
    metadata = collect_metadata(src, pages, original_page_count)
    return extract_fields(
        pages=pages,
        words=words,
        out=out,
        doc_id=doc_id,
        filename=src.name,
        provider=provider,
        model=model,
        schema_fields=schema_fields,
        instructions=instructions,
        vision=vision,
        strict=strict,
        metadata=metadata,
        document_profile=document_profile,
        extraction_mode=mode,
        ocr_extraction_mode=mode,
    )
