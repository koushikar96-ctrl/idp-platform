"""Configurable multimodal LLM client for Gemini and OpenRouter."""
from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from datetime import date
from pathlib import Path
from typing import Any

try:
    # Use the operating system certificate store (particularly important on
    # Windows networks that install an enterprise TLS-inspection root CA).
    import truststore
    truststore.inject_into_ssl()
except ImportError:  # pragma: no cover - dependencies may be installed incrementally
    pass

import httpx
from dotenv import load_dotenv
from PIL import Image

from .profiles import (
    get_document_profile,
    normalize_document_profile,
    normalize_document_type_label,
)

# Load .env from project root or current working directory for local runs
_ROOT_ENV = Path(__file__).resolve().parents[2] / ".env"
if _ROOT_ENV.exists():
    load_dotenv(_ROOT_ENV, override=False)
load_dotenv(override=False)

SUPPORTED_PROVIDERS = ("gemini", "openrouter")

DEFAULT_MODELS = {
    "gemini": "gemini-3.8-flash",
    "openrouter": "openrouter/free",
}

MAX_VISION_PAGES = int(os.getenv("LLM_MAX_PAGES", "8"))
MAX_DIAGRAM_PAGES_PER_BATCH = 4
MAX_BATCH_TEXT_CHARS = 40_000
MAX_OPENROUTER_MODEL_ATTEMPTS = 3
MAX_IMAGE_DIM = int(os.getenv("LLM_MAX_IMAGE_DIM", "1600"))
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT_SECONDS", "120"))
MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))
FAST_LLM_TIMEOUT = min(LLM_TIMEOUT, 45.0)


class LLMConfigError(ValueError):
    """Raised when a requested LLM provider is not configured."""


class LLMExtractionError(RuntimeError):
    """Raised when an LLM API call or response parsing fails."""


def normalize_extraction_mode(value: str | None) -> str:
    mode = (value or "deep").strip().lower()
    if mode not in {"fast", "deep"}:
        raise ValueError(f"Unsupported extraction mode: {value}")
    return mode


def diagram_detail_layout(width: int, height: int) -> tuple[int, int]:
    """Choose more detail tiles for large sheets while preserving useful tile size."""
    if width <= 0 or height <= 0 or max(width, height) < 3200:
        return 2, 2
    aspect_ratio = width / height
    if aspect_ratio >= 1.4:
        return 2, 3
    if aspect_ratio <= 1 / 1.4:
        return 3, 2
    return 3, 3


def diagram_detail_regions(width: int, height: int) -> list[tuple[float, float, float, float]]:
    rows, columns = diagram_detail_layout(width, height)

    def starts(count: int) -> list[float]:
        if count == 1:
            return [0.0]
        tile_size = min(1.0, 1 / count + 0.05)
        return [index * (1 - tile_size) / (count - 1) for index in range(count)]

    tile_width = min(1.0, 1 / columns + 0.05)
    tile_height = min(1.0, 1 / rows + 0.05)
    return [
        (left, top, min(1.0, left + tile_width), min(1.0, top + tile_height))
        for top in starts(rows)
        for left in starts(columns)
    ]


def _first_env(*names: str, default: str = "") -> str:
    for name in names:
        val = os.getenv(name, "").strip()
        if val:
            return val
    return default


def get_provider_config(provider: str) -> dict[str, Any]:
    """Return resolved configuration and readiness for a given provider."""
    p = provider.lower().strip()
    if p == "gemini":
        key = _first_env("GEMINI_API_KEY", "GOOGLE_API_KEY")
        return {
            "id": "gemini",
            "label": "Google Gemini (Free Tier)",
            "configured": bool(key),
            "api_key": key,
            "model": _first_env("GEMINI_MODEL", default=DEFAULT_MODELS["gemini"]),
            "base_url": _first_env("GEMINI_BASE_URL", default="https://generativelanguage.googleapis.com/v1beta"),
        }
    if p == "openrouter":
        key = _first_env("OPENROUTER_API_KEY")
        return {
            "id": "openrouter",
            "label": "OpenRouter (Free Tier)",
            "configured": bool(key),
            "api_key": key,
            "model": _first_env("OPENROUTER_MODEL", default=DEFAULT_MODELS["openrouter"]),
            "base_url": _first_env("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1").rstrip("/"),
            "extra_headers": {"X-Title": "Enterprise IDP"},
        }
    raise LLMConfigError(f"Unsupported LLM provider: {provider}")


def list_providers() -> list[dict[str, Any]]:
    """Return public provider metadata (without API keys) for UI discovery."""
    out = []
    for p in SUPPORTED_PROVIDERS:
        cfg = get_provider_config(p)
        out.append({
            "id": cfg["id"],
            "label": cfg["label"],
            "configured": cfg["configured"],
            "default_model": cfg["model"],
        })
    return out


def resolve_provider(requested: str | None = None) -> dict[str, Any] | None:
    """Resolve explicit or auto-detected provider configuration.

    Returns None in 'auto' mode when no provider is configured, so callers
    can fall back to heuristic extraction. Raises LLMConfigError if an explicit
    provider is requested but unconfigured.
    """
    choice = (requested or _first_env("LLM_PROVIDER", default="auto")).lower().strip()
    if choice and choice != "auto":
        cfg = get_provider_config(choice)
        if not cfg["configured"]:
            raise LLMConfigError(
                f"Provider '{choice}' is selected, but its API key is not configured."
            )
        return cfg

    for p in SUPPORTED_PROVIDERS:
        cfg = get_provider_config(p)
        if cfg["configured"]:
            return cfg
    return None


def _encode_rgb_image(image: Image.Image, max_dim: int) -> tuple[str, str]:
    rgb = image.convert("RGB")
    width, height = rgb.size
    if max(width, height) > max_dim:
        scale = max_dim / max(width, height)
        rgb = rgb.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))),
            Image.Resampling.LANCZOS,
        )
    buffer = io.BytesIO()
    rgb.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("ascii"), "image/jpeg"


def _encode_page_image(path: Path, max_dim: int = MAX_IMAGE_DIM) -> tuple[str, str]:
    """Load, optionally downscale, and base64-encode a page image."""
    with Image.open(path) as image:
        return _encode_rgb_image(image, max_dim)


def _encode_diagram_detail_image(
    path: Path,
    max_dim: int = MAX_IMAGE_DIM,
) -> tuple[str, str, int, int]:
    """Encode overlapping detail tiles, increasing coverage on large drawing sheets."""
    with Image.open(path) as source:
        image = source.convert("RGB")
        width, height = image.size
        tile_size = max(1, max_dim // 2)
        rows, columns = diagram_detail_layout(width, height)
        regions = diagram_detail_regions(width, height)
        montage = Image.new("RGB", (tile_size * columns, tile_size * rows), "white")
        for index, region in enumerate(regions):
            box = (
                round(width * region[0]),
                round(height * region[1]),
                round(width * region[2]),
                round(height * region[3]),
            )
            crop = image.crop(box)
            crop_width, crop_height = crop.size
            scale = tile_size / max(crop_width, crop_height)
            resized = crop.resize(
                (
                    max(1, round(crop_width * scale)),
                    max(1, round(crop_height * scale)),
                ),
                Image.Resampling.LANCZOS,
            )
            column, row = index % columns, index // columns
            x = column * tile_size + (tile_size - resized.width) // 2
            y = row * tile_size + (tile_size - resized.height) // 2
            montage.paste(resized, (x, y))
        encoded = _encode_rgb_image(
            montage,
            max(max_dim, tile_size * max(rows, columns)),
        )
        return encoded[0], encoded[1], rows, columns


def build_extraction_prompt(
    page_texts: list[tuple[int, str]],
    schema_fields: list[str] | None = None,
    instructions: str | None = None,
    has_images: bool = False,
    document_profile: str = "auto",
    image_page_numbers: list[int] | None = None,
    detail_page_numbers: list[int] | None = None,
    detail_layouts: dict[int, tuple[int, int]] | None = None,
) -> str:
    """Build a structured extraction prompt supporting optional schema & vision."""
    profile_id = normalize_document_profile(document_profile)
    profile = get_document_profile(profile_id)
    parts = [
        "You are an expert Document Intelligence (IDP) extraction engine.",
        "Analyze the provided document" + (" page images and extracted text." if has_images else " text."),
    ]
    parts.append(f"Target document profile: {profile['label']}. {profile['guidance']}")
    if image_page_numbers:
        image_pages = ", ".join(str(page) for page in dict.fromkeys(image_page_numbers))
        if has_images:
            parts.append(
                f"The attached images, in order, show original document page(s) {image_pages}. "
                "Use these original page numbers, not the position within this batch."
            )
        else:
            parts.append(
                f"This text-only batch covers original document page(s) {image_pages}. "
                "Use these original page numbers, not the position within this batch."
            )
    if detail_page_numbers:
        detail_pages = ", ".join(str(page) for page in dict.fromkeys(detail_page_numbers))
        layouts = detail_layouts or {}
        layout_text = "; ".join(
            f"page {page}: {layouts.get(page, (2, 2))[0]} rows by "
            f"{layouts.get(page, (2, 2))[1]} columns"
            for page in dict.fromkeys(detail_page_numbers)
        )
        parts.append(
            f"For original page(s) {detail_pages}, each full-page image is followed by an overlapping "
            f"detail-tile montage ({layout_text}). Tiles are ordered left-to-right, then top-to-bottom. "
            "Use the full page for context and tiles for small marks. Report page numbers and bounding boxes "
            "relative to the original full-page image, and do not count a component more than once across tiles."
        )
    if profile_id in {"engineering_drawing", "mechanical_drawing", "pid"}:
        if profile_id == "mechanical_drawing":
            parts.append(
                "Component rules: Inspect the page images for each distinct physical part in an assembly. Name "
                "clearly identifiable parts using a conservative common functional name, even when no BOM or tag "
                "is printed; leave `tag_number` empty when absent. Use the BOM name for a balloon when available. "
                "Do not count holes, slots, radii, dimensions, or repeated views as separate components. Never "
                "invent a specific part number, material, or model name. Omit ambiguous shapes. Set bbox to the "
                "visible part location and confidence to reflect visual certainty."
            )
        else:
            parts.append(
                "Component and symbol rules: Use the attached page images to inspect graphical symbols, not just OCR "
                "text. Return each clearly identifiable component/symbol as an item in the `symbols` array. Set "
                "`component_name` to the exact component name/function from the BOM, legend, key, or nearby label; "
                "set `tag_number` to its adjacent, verbatim tag, balloon, or callout. Never use generic values such as "
                "`Part`, `Item`, `Component`, `Symbol`, or a bare number for `component_name`. If a tag cannot be "
                "resolved to a real name, omit it. Set bbox to the visual component/callout location. If a symbol is "
                "ambiguous, skip it rather than guessing; confidence must reflect visual certainty."
            )
        if detail_page_numbers:
            parts.append(
                "Inventory the diagram systematically from left to right and top to bottom. Use the full-page "
                "image for context and the detail montage to read small symbols, tags, and callouts. Return one "
                "symbol per physical component, using its BOM name or a conservative visible description."
            )
    elif profile_id == "auto":
        classification_evidence = (
            "Inspect the page images and use OCR as supporting evidence."
            if has_images
            else "Use the supplied extracted text as classification evidence."
        )
        parts.append(
            "Open-world document classification: "
            + classification_evidence
            + " Set `document_type` to a concise, human-readable best-fit category based on the actual "
            "document content. This is an open category label, not a closed list: use specific categories such "
            "as a shipping manifest, laboratory report, purchase order, maintenance log, insurance claim, "
            "scientific paper, electrical schematic, or another category when appropriate. For known supported "
            "profiles, use their canonical labels (invoice, resume, legal_contract, engineering_drawing, pid, "
            "or mechanical_drawing) so specialized guidance can be applied. Do not force an unfamiliar type into "
            "a known profile, and do not call every technical drawing a P&ID. If the evidence is insufficient, "
            "use `unknown`. Always include a `Document Category` field with the same concise label when it is "
            "supported by the supplied evidence. Extract useful general fields for any category; do not invent "
            "values or category details. "
            + (
                "Conditional component inventory: If the images show a technical drawing, also extract visible "
                "dimensions/callouts individually "
                "and preserve their notation. For assemblies, return each distinct confidently identifiable "
                "physical component in `symbols`, using its common functional name even when unlabelled and its "
                "visible tag; for a single-piece part, use `Feature Symbol Inventory`. Do not count holes, slots, "
                "radii, dimensions, or repeated views as components."
                if has_images
                else ""
            )
        )
    if schema_fields:
        joined = ", ".join(f'"{f}"' for f in schema_fields)
        if profile_id == "auto" and has_images:
            parts.append(
                f"Extract these general schema fields when present: [{joined}]. Use the exact requested names. "
                "Because this is visual Universal Auto, you may also add clearly visible profile-specific keys, "
                "including each separate dimension/callout and `Feature Symbol Inventory` for technical drawings."
            )
        else:
            parts.append(
                f"Extract ONLY the following requested schema fields: [{joined}]. "
                "Use the exact requested field names as keys. Skip fields that do not appear in the document."
            )
    else:
        parts.append(
            "Extract all key metadata fields from this document (such as IDs, document numbers, "
            "dates, parties/names, addresses, contact details, amounts, totals, tags, references). "
            "For Universal Auto, also extract useful category-specific facts using concise descriptive field "
            "names; do not force unfamiliar document types into a fixed field taxonomy."
        )

    if instructions and instructions.strip():
        parts.append(f"Additional user instructions: {instructions.strip()}")

    location_rule = (
        "4. Every returned field or component MUST include its 1-indexed `page` and a valid normalized `bbox` "
        "[x0, y0, x1, y1] (0..1, top-left origin) locating the visible value/tag on the page. Do not return "
        "an item that cannot be located on an attached image.\n"
        if has_images else
        "4. Include `page` and `bbox` whenever the value can be located in the supplied text.\n"
    )
    include_visual_components = profile_id in {
        "engineering_drawing", "mechanical_drawing", "pid",
    } or (profile_id == "auto" and has_images)
    symbols_instruction = (
        "For engineering/mechanical/P&ID profiles, or Auto when images clearly show a technical drawing, include "
        "`symbols`: an array of `{\"component_name\": \"string\", \"tag_number\": \"string\", \"page\": 1, "
        "\"confidence\": 0.95, \"bbox\": [0.1, 0.2, 0.3, 0.23]}`. Leave `tag_number` empty when no tag is visible.\n"
        if include_visual_components else
        "For other profiles, use an empty `symbols` array.\n"
    )
    parts.append(
        "Rules:\n"
        "1. Copy extracted values verbatim from the document whenever possible so they can be located on the page.\n"
        "2. Set 'page' to the 1-indexed page number where the value appears.\n"
        "3. Set 'confidence' to a float between 0.0 and 1.0.\n"
        + location_rule +
        "5. " + symbols_instruction +
        "6. Return ONLY valid JSON (no markdown fences, no commentary) matching this exact object structure:\n"
        '{"document_type": "string", "fields": [{"key": "string", "value": "string", "page": 1, "confidence": 0.95, "bbox": [0.1, 0.2, 0.3, 0.23]}], "symbols": [{"component_name": "string", "tag_number": "string", "page": 1, "confidence": 0.95, "bbox": [0.1, 0.2, 0.3, 0.23}]}'
    )

    text_block = "\n\n".join(
        f"--- Page {page} ---\n{txt}" for page, txt in page_texts if txt.strip()
    )
    if text_block:
        parts.append("Extracted OCR / PDF text (for verbatim value matching):\n" + text_block[:40000])
    else:
        parts.append(
            "No readable OCR/PDF text was available; use attached page images if provided."
        )

    return "\n\n".join(parts)


def parse_llm_json(raw_text: str) -> dict[str, Any]:
    """Parse structured extraction JSON from an LLM response reliably."""
    cleaned = raw_text.strip()
    # Strip optional markdown fences
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.S | re.I)
    if fence:
        cleaned = fence.group(1).strip()

    decoder = json.JSONDecoder()
    parsed = None
    for idx, ch in enumerate(cleaned):
        if ch in "{[":
            try:
                parsed, _ = decoder.raw_decode(cleaned, idx)
                break
            except json.JSONDecodeError:
                continue

    if parsed is None:
        raise LLMExtractionError(f"Model did not return valid JSON: {raw_text[:200]}")

    if isinstance(parsed, list):
        return {"document_type": None, "fields": parsed, "symbols": []}
    if isinstance(parsed, dict):
        fields = parsed.get("fields")
        if fields is None and "items" in parsed:
            fields = parsed["items"]
        if not isinstance(fields, list):
            raise LLMExtractionError("JSON object missing 'fields' list")
        doc_type = normalize_document_type_label(parsed.get("document_type"))
        return {
            "document_type": doc_type,
            "fields": fields,
            "symbols": parsed.get("symbols") if isinstance(parsed.get("symbols"), list) else [],
        }
    raise LLMExtractionError("Unexpected JSON root type from model")


def _sanitize_bbox(raw_bbox: Any) -> list[float] | None:
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
        return None
    try:
        vals = [float(v) for v in raw_bbox]
    except (TypeError, ValueError):
        return None
    # Handle 0..1000 or 0..100 coordinate scales gracefully if a vision model returns them
    if max(vals) > 1.0:
        scale = 1000.0 if max(vals) > 100.0 else 100.0
        vals = [v / scale for v in vals]
    x0, y0, x1, y1 = [min(1.0, max(0.0, v)) for v in vals]
    if x1 <= x0 or y1 <= y0:
        return None
    return [x0, y0, x1, y1]


def _post_with_retry(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
    timeout: float = LLM_TIMEOUT,
    max_retries: int = MAX_RETRIES,
) -> httpx.Response:
    """POST JSON with bounded retry on transient transport errors and 429/503."""
    resp = None
    for attempt in range(max_retries + 1):
        try:
            resp = httpx.post(
                url, params=params, headers=headers, json=json_body, timeout=timeout
            )
        except httpx.TransportError:
            if attempt == max_retries:
                raise
            # A reset can hide whether the provider accepted the POST, so keep retries bounded.
            time.sleep(min(10.0, 1.5 * (attempt + 1)))
            continue
        if resp.status_code not in (429, 503) or attempt == max_retries:
            return resp
        retry_after = getattr(resp, "headers", {}).get("Retry-After")
        try:
            delay = min(10.0, max(0.5, float(retry_after))) if retry_after else 1.5 * (attempt + 1)
        except (TypeError, ValueError):
            delay = 1.5 * (attempt + 1)
        time.sleep(delay)
    return resp  # pragma: no cover


def _is_vision_input_error(error: LLMExtractionError) -> bool:
    """Identify a provider/model rejection of image input so OCR-text fallback is safe."""
    message = str(error).lower()
    return any(term in message for term in (
        "image input", "image_url", "image url", "vision", "multimodal", "does not support image",
        "unsupported content type", "unsupported modality",
    ))


def _split_page_text(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    chunks = []
    current = ""
    for line in text.splitlines(keepends=True):
        if len(line) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(
                line[start:start + max_chars]
                for start in range(0, len(line), max_chars)
            )
        elif current and len(current) + len(line) > max_chars:
            chunks.append(current)
            current = line
        else:
            current += line
    if current:
        chunks.append(current)
    return chunks or [""]


def _build_extraction_batches(
    page_texts: list[tuple[int, str]],
    page_images: list[tuple[int, Path]],
    max_pages: int,
) -> tuple[list[tuple[list[tuple[int, str, bool]], list[tuple[int, Path]]]], list[int]]:
    text_by_page = dict(page_texts)
    image_by_page: dict[int, list[Path]] = {}
    for page, path in page_images:
        image_by_page.setdefault(page, []).append(path)
    for page, _ in page_images:
        text_by_page.setdefault(page, "")
    source_pages = sorted(text_by_page.items())

    units = []
    for page, text in source_pages:
        chunks = _split_page_text(text, MAX_BATCH_TEXT_CHARS - 128)
        units.extend((page, chunk, index == 0) for index, chunk in enumerate(chunks))

    batches = []
    current = []
    current_pages = set()
    current_chars = 0
    for page, text, include_image in units:
        page_header_size = len(f"--- Page {page} ---\n\n")
        entry_size = len(text) + page_header_size
        if current and (
            (page not in current_pages and len(current_pages) >= max_pages)
            or current_chars + entry_size > MAX_BATCH_TEXT_CHARS
        ):
            batches.append(current)
            current = []
            current_pages = set()
            current_chars = 0
        current.append((page, text, include_image))
        current_pages.add(page)
        current_chars += entry_size
    if current:
        batches.append(current)
    if not batches:
        batches.append([])

    numbered_batches = []
    for batch in batches:
        batch_images = []
        seen_pages = set()
        for page, _, include_image in batch:
            if include_image and page in image_by_page and page not in seen_pages:
                batch_images.extend(
                    (page, path) for path in image_by_page[page]
                )
                seen_pages.add(page)
        numbered_batches.append((batch, batch_images))

    return numbered_batches, sorted({page for page, _ in source_pages})


def _call_gemini(cfg: dict[str, Any], model: str, prompt: str, images: list[tuple[str, str]]) -> str:
    url = f"{cfg['base_url']}/models/{model}:generateContent"
    parts: list[dict[str, Any]] = [{"text": prompt}]
    for b64, mime in images:
        parts.append({"inline_data": {"mime_type": mime, "data": b64}})

    field_required = ["key", "value"] + (["page", "bbox"] if images else [])
    symbol_required = ["component_name"] + (["page", "bbox"] if images else [])
    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "document_type": {"type": "STRING"},
                    "fields": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "key": {"type": "STRING"},
                                "value": {"type": "STRING"},
                                "page": {"type": "INTEGER"},
                                "confidence": {"type": "NUMBER"},
                                "bbox": {"type": "ARRAY", "items": {"type": "NUMBER"}},
                            },
                            "required": field_required,
                        },
                    },
                    "symbols": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "component_name": {"type": "STRING"},
                                "tag_number": {"type": "STRING"},
                                "page": {"type": "INTEGER"},
                                "confidence": {"type": "NUMBER"},
                                "bbox": {"type": "ARRAY", "items": {"type": "NUMBER"}},
                            },
                            "required": symbol_required,
                        },
                    },
                },
                "required": ["fields", "symbols"],
            },
        },
    }
    resp = _post_with_retry(
        url,
        headers={"x-goog-api-key": cfg["api_key"]},
        json_body=payload,
        timeout=cfg.get("_request_timeout", LLM_TIMEOUT),
        max_retries=cfg.get("_max_retries", MAX_RETRIES),
    )
    if resp.status_code >= 400:
        raise LLMExtractionError(f"Gemini API error ({resp.status_code}): {resp.text[:300]}")
    data = resp.json()
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMExtractionError(f"Unexpected Gemini response shape: {str(data)[:300]}") from exc


def _call_openrouter(
    cfg: dict[str, Any],
    model: str,
    prompt: str,
    images: list[tuple[str, str]],
) -> str | tuple[str, str | None]:
    url = f"{cfg['base_url']}/chat/completions"
    headers = {"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"}
    if cfg.get("extra_headers"):
        headers.update(cfg["extra_headers"])
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for b64, mime in images:
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})

    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.1,
        "messages": [{"role": "user", "content": content}],
        "response_format": {"type": "json_object"},
    }
    timeout = cfg.get("_request_timeout", LLM_TIMEOUT)
    max_retries = cfg.get("_max_retries", MAX_RETRIES)
    resp = _post_with_retry(
        url,
        headers=headers,
        json_body=payload,
        timeout=timeout,
        max_retries=max_retries,
    )
    # Some chat-completions endpoints reject response_format; retry once without it.
    if resp.status_code == 400 and "response_format" in resp.text:
        payload.pop("response_format", None)
        resp = _post_with_retry(
            url,
            headers=headers,
            json_body=payload,
            timeout=timeout,
            max_retries=max_retries,
        )
    if resp.status_code >= 400:
        raise LLMExtractionError(f"{cfg['label']} API error ({resp.status_code}): {resp.text[:300]}")
    data = resp.json()
    try:
        # OpenRouter returns the routed underlying model in the top-level `model` field.
        actual_model = data.get("model") if isinstance(data.get("model"), str) else None
        content = data["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise LLMExtractionError("OpenRouter returned non-text message content")
        return content, actual_model
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMExtractionError(f"Unexpected OpenRouter response shape: {str(data)[:300]}") from exc


def _list_openrouter_free_models(
    cfg: dict[str, Any],
    vision: bool,
) -> list[str]:
    """List currently available free models compatible with the extraction modality."""
    url = f"{cfg['base_url']}/models"
    headers = {"Authorization": f"Bearer {cfg['api_key']}"}
    try:
        response = httpx.get(url, headers=headers, timeout=min(LLM_TIMEOUT, 15.0))
    except httpx.HTTPError as exc:
        raise LLMExtractionError(f"Could not list OpenRouter free models: {exc}") from exc
    if response.status_code >= 400:
        raise LLMExtractionError(
            f"Could not list OpenRouter free models ({response.status_code}): "
            f"{response.text[:300]}"
        )
    try:
        data = response.json()
    except ValueError as exc:
        raise LLMExtractionError("OpenRouter returned invalid model-catalog data") from exc
    if not isinstance(data, dict) or not isinstance(data.get("data"), list):
        raise LLMExtractionError("OpenRouter model catalog is missing its data list")

    models = []
    today = date.today()
    for model in data["data"]:
        if not isinstance(model, dict):
            continue
        model_id = model.get("id")
        pricing = model.get("pricing")
        architecture = model.get("architecture")
        if (
            not isinstance(model_id, str)
            or not model_id.endswith(":free")
            or not isinstance(pricing, dict)
            or not isinstance(architecture, dict)
        ):
            continue
        try:
            is_free = (
                float(pricing.get("prompt")) == 0
                and float(pricing.get("completion")) == 0
            )
        except (TypeError, ValueError):
            is_free = False
        if not is_free:
            continue

        input_modalities = architecture.get("input_modalities")
        output_modalities = architecture.get("output_modalities")
        if (
            not isinstance(input_modalities, list)
            or "text" not in input_modalities
            or not isinstance(output_modalities, list)
            or "text" not in output_modalities
            or (vision and "image" not in input_modalities)
        ):
            continue

        expiration = model.get("expiration_date")
        if isinstance(expiration, str):
            try:
                if date.fromisoformat(expiration[:10]) <= today:
                    continue
            except ValueError:
                continue
        models.append(model_id)
    return models


_DISPATCH = {
    "gemini": _call_gemini,
    "openrouter": _call_openrouter,
}


def _has_extractable_items(parsed: dict[str, Any]) -> bool:
    if any(
        isinstance(item, dict)
        and item.get("value") is not None
        and str(item["value"]).strip()
        for item in parsed["fields"]
    ):
        return True

    generic_names = {"", "part", "item", "component", "symbol"}
    for item in parsed["symbols"]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("component_name") or item.get("symbol_type") or "").strip()
        if name and name.casefold().strip(" .:-#0123456789") not in generic_names:
            return True
    return False


def extract_with_llm(
    page_texts: list[tuple[int, str]],
    image_paths: list[Path] | None = None,
    provider: str | None = None,
    model: str | None = None,
    schema_fields: list[str] | None = None,
    instructions: str | None = None,
    vision: bool = True,
    document_profile: str = "auto",
    page_images: list[tuple[int, Path]] | None = None,
    include_diagram_details: bool = True,
    max_pages_per_batch: int | None = None,
    extraction_mode: str = "deep",
) -> dict[str, Any]:
    """Run multimodal/text structured extraction using the configured provider."""
    cfg = resolve_provider(provider)
    if cfg is None:
        raise LLMConfigError("No LLM provider is configured.")

    mode = normalize_extraction_mode(extraction_mode)
    chosen_model = (model or "").strip() or cfg["model"]
    profile_id = normalize_document_profile(document_profile)
    detailed_diagram_vision = mode == "deep" and vision and include_diagram_details and profile_id in {
        "engineering_drawing", "mechanical_drawing", "pid",
    }
    request_cfg = {
        **cfg,
        "_request_timeout": FAST_LLM_TIMEOUT if mode == "fast" else LLM_TIMEOUT,
        "_max_retries": 0 if mode == "fast" else MAX_RETRIES,
    }
    max_pages = min(MAX_VISION_PAGES, cfg["max_images"]) if cfg.get("max_images") else MAX_VISION_PAGES
    if max_pages_per_batch is not None:
        max_pages = min(max_pages, max_pages_per_batch)
    if detailed_diagram_vision:
        max_pages = min(max_pages, MAX_DIAGRAM_PAGES_PER_BATCH)
    if max_pages < 1:
        raise LLMConfigError("LLM_MAX_PAGES must be a positive integer.")
    if page_images is None:
        paths = image_paths or []
        if len(paths) == len(page_texts):
            page_images = [
                (page, path) for (page, _), path in zip(page_texts, paths)
            ]
        else:
            page_images = [(index + 1, path) for index, path in enumerate(paths)]
    batches, document_pages = _build_extraction_batches(page_texts, page_images, max_pages)
    caller = _DISPATCH[cfg["id"]]
    normalized_items = []
    normalized_symbols = []
    item_signatures = set()
    symbol_signatures = set()
    actual_models = []
    document_types = []
    vision_warnings = []
    vision_used = False
    free_fallback_models: list[str] | None = None
    free_fallback_models_loaded = False
    can_try_free_fallbacks = (
        mode == "deep"
        and
        cfg["id"] == "openrouter"
        and (chosen_model == "openrouter/free" or chosen_model.endswith(":free"))
    )
    max_model_attempts = (
        1 if mode == "fast" else MAX_OPENROUTER_MODEL_ATTEMPTS
    )

    for batch, batch_images in batches:
        batch_texts = [(page, text) for page, text, _ in batch]
        batch_pages = sorted({page for page, _, _ in batch})
        page_label = ", ".join(str(page) for page in batch_pages) or "unknown"
        encoded_images: list[tuple[str, str]] = []
        image_page_numbers = []
        detail_page_numbers = []
        detail_layouts: dict[int, tuple[int, int]] = {}
        if vision:
            for page, path in batch_images:
                if path.exists():
                    encoded_images.append(_encode_page_image(path))
                    image_page_numbers.append(page)
                    if detailed_diagram_vision:
                        try:
                            detail_image = _encode_diagram_detail_image(path)
                        except (OSError, ValueError) as exc:
                            vision_warnings.append(
                                f"High-detail diagram view was unavailable for page {page}: {exc}"
                            )
                        else:
                            encoded_images.append((detail_image[0], detail_image[1]))
                            detail_layouts[page] = (detail_image[2], detail_image[3])
                            detail_page_numbers.append(page)
                else:
                    vision_warnings.append(
                        f"Page image for page {page} was unavailable; only extracted text was used."
                    )

        prompt = build_extraction_prompt(
            page_texts=batch_texts,
            schema_fields=schema_fields,
            instructions=instructions,
            has_images=bool(encoded_images),
            document_profile=document_profile,
            image_page_numbers=image_page_numbers,
            detail_page_numbers=detail_page_numbers,
            detail_layouts=detail_layouts,
        )
        models_to_try = [chosen_model]
        model_errors = []
        parsed = None
        selected_model = None
        selected_actual_model = None
        selected_images: list[tuple[str, str]] = []

        model_index = 0
        model_attempt_count = 0
        while model_index < min(len(models_to_try), max_model_attempts):
            candidate_model = models_to_try[model_index]
            model_attempt_count += 1
            attempt_images = list(encoded_images)
            attempt_prompt = prompt
            try:
                try:
                    response = caller(request_cfg, candidate_model, attempt_prompt, attempt_images)
                except LLMExtractionError as exc:
                    if not attempt_images or not _is_vision_input_error(exc):
                        raise
                    vision_warnings.append(
                        f"{cfg['label']} model '{candidate_model}' rejected image input for "
                        f"page(s) {page_label}; it was retried using OCR/PDF text only."
                    )
                    attempt_images = []
                    attempt_prompt = build_extraction_prompt(
                        page_texts=batch_texts,
                        schema_fields=schema_fields,
                        instructions=instructions,
                        has_images=False,
                        document_profile=document_profile,
                        image_page_numbers=batch_pages,
                        detail_page_numbers=[],
                    )
                    response = caller(request_cfg, candidate_model, attempt_prompt, attempt_images)
            except httpx.HTTPError as exc:
                model_errors.append(f"{candidate_model}: request failed: {exc}")
            except LLMExtractionError as exc:
                model_errors.append(f"{candidate_model}: {exc}")
            else:
                raw, actual_model = response if isinstance(response, tuple) else (response, None)
                try:
                    parsed = parse_llm_json(raw)
                except LLMExtractionError as exc:
                    model_errors.append(f"{candidate_model}: invalid extraction data: {exc}")
                else:
                    if not _has_extractable_items(parsed) and not (
                        profile_id == "auto" and parsed["document_type"]
                    ):
                        model_errors.append(
                            f"{candidate_model}: returned no extractable fields or components"
                        )
                    else:
                        selected_model = candidate_model
                        selected_actual_model = actual_model
                        selected_images = attempt_images
                        break

            if model_index == 0 and can_try_free_fallbacks:
                if not free_fallback_models_loaded:
                    free_fallback_models_loaded = True
                    try:
                        free_fallback_models = _list_openrouter_free_models(
                            cfg, bool(encoded_images)
                        )
                    except LLMExtractionError as exc:
                        model_errors.append(f"free-model discovery failed: {exc}")
                        free_fallback_models = []
                for fallback_model in free_fallback_models or []:
                    if fallback_model not in models_to_try:
                        models_to_try.append(fallback_model)
                    if len(models_to_try) >= max_model_attempts:
                        break
            model_index += 1

        if parsed is None or selected_model is None:
            raise LLMExtractionError(
                f"{cfg['label']} extraction failed for page(s) {page_label} after "
                f"{model_attempt_count} model attempt(s): {'; '.join(model_errors)}"
            )
        if model_errors:
            vision_warnings.append(
                f"OpenRouter model attempts failed for page(s) {page_label}; "
                f"extraction succeeded with '{selected_actual_model or selected_model}' "
                f"after {model_attempt_count} attempt(s)."
            )
        actual_models.append(selected_actual_model or selected_model)
        vision_used = vision_used or bool(selected_images)
        if parsed["document_type"]:
            document_types.append(parsed["document_type"])

        for item in parsed["fields"]:
            if not isinstance(item, dict):
                continue
            val = item.get("value")
            if val is None:
                continue
            val_str = str(val).strip()
            if not val_str:
                continue
            key_str = str(item.get("key") or "field").strip()
            page_num = item.get("page")
            try:
                page_int = int(page_num) if page_num is not None else None
            except (TypeError, ValueError):
                page_int = None
            conf = item.get("confidence")
            try:
                conf_float = min(1.0, max(0.0, float(conf))) if conf is not None else None
            except (TypeError, ValueError):
                conf_float = None

            normalized = {
                "key": key_str,
                "value": val_str,
                "page": page_int,
                "confidence": conf_float,
                "bbox": _sanitize_bbox(item.get("bbox")),
            }
            signature = (
                key_str.casefold(),
                val_str.casefold(),
                page_int,
            )
            if signature not in item_signatures:
                normalized_items.append(normalized)
                item_signatures.add(signature)

        for item in parsed["symbols"]:
            if not isinstance(item, dict):
                continue
            component_name = str(item.get("component_name") or item.get("symbol_type") or "").strip()
            tag_number = str(item.get("tag_number") or "").strip()
            if not component_name or component_name.casefold().strip(" .:-#0123456789") in {"", "part", "item", "component", "symbol"}:
                continue
            page_num = item.get("page")
            try:
                page_int = int(page_num) if page_num is not None else None
            except (TypeError, ValueError):
                page_int = None
            try:
                confidence = min(1.0, max(0.0, float(item["confidence"]))) if item.get("confidence") is not None else None
            except (TypeError, ValueError):
                confidence = None
            normalized = {
                "component_name": component_name,
                "tag_number": tag_number,
                "page": page_int,
                "confidence": confidence,
                "bbox": _sanitize_bbox(item.get("bbox")),
            }
            signature = (
                ("tag", tag_number.casefold(), page_int)
                if tag_number
                else (
                    "location",
                    component_name.casefold(),
                    page_int,
                    tuple(round(value, 2) for value in normalized["bbox"])
                    if normalized["bbox"] is not None
                    else None,
                )
            )
            if signature not in symbol_signatures:
                normalized_symbols.append(normalized)
                symbol_signatures.add(signature)

    return {
        "provider": cfg["id"],
        "model": ", ".join(dict.fromkeys(actual_models)) if actual_models else chosen_model,
        "requested_model": chosen_model,
        "extraction_mode": mode,
        "vision_used": vision_used,
        "document_type": document_types[0] if document_types else None,
        "document_profile": normalize_document_profile(document_profile),
        "vision_fallback": "; ".join(dict.fromkeys(vision_warnings)) or None,
        "items": normalized_items,
        "symbols": normalized_symbols,
        "pages_processed": document_pages,
        "batch_count": len(batches),
    }
