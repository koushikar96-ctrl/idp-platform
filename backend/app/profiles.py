"""Document-specific extraction profiles for the IDP pipeline."""
from __future__ import annotations

import re
from typing import Any


DOCUMENT_PROFILES: dict[str, dict[str, Any]] = {
    "auto": {
        "version": "1.0.0",
        "label": "Universal Auto",
        "description": "Extract generally useful information from any document type.",
        "fields": [
            "Document Title", "Document Category", "Names", "Dates",
            "Reference Numbers", "Amounts", "Key Information",
        ],
        "guidance": (
            "This is the universal fallback for any document type. First identify the document category from "
            "the page images when available, using OCR as supporting evidence. Extract only information visibly "
            "present in the supplied text or images. Preserve wording, spelling, dates, identifiers, and amounts "
            "exactly. Do not infer missing values or invent a document category; omit uncertain fields. "
            "When attached page images clearly depict a mechanical assembly or technical drawing, also list each "
            "distinct, confidently identifiable named component. Use its common functional name even when it has "
            "no printed tag, and leave the tag number empty in that case. For a single-piece mechanical drawing, "
            "describe visible geometric features in Feature Symbol Inventory instead of treating holes, slots, "
            "radii, or dimensions as separate components."
        ),
    },
    "invoice": {
        "version": "1.0.0",
        "label": "Invoice",
        "description": "Invoices, bills, receipts, purchase invoices, and credit notes.",
        "fields": [
            "Invoice Number", "Invoice Date", "Due Date", "Vendor Name", "Customer Name",
            "Purchase Order Number", "Currency", "Subtotal", "Tax", "Discount", "Total Amount",
            "Payment Terms", "Line Items",
        ],
        "guidance": (
            "Treat the invoice number, dates, parties, payment terms, monetary totals, and line-item table as "
            "high-priority. Do not confuse a purchase-order number with an invoice number. Copy monetary "
            "amounts exactly, including currency symbols and separators. For multiple line items, return a "
            "compact, verbatim semicolon-separated value."
        ),
    },
    "resume": {
        "version": "1.0.0",
        "label": "Resume / CV",
        "description": "Resumes, CVs, candidate profiles, and professional bios.",
        "fields": [
            "Full Name", "Email", "Phone", "Location", "LinkedIn", "GitHub", "Professional Summary",
            "Skills", "Education", "Work Experience", "Projects", "Certifications",
        ],
        "guidance": (
            "Extract only information stated in the resume. Keep work experience and education in reading order; "
            "include employer/institution, role or qualification, and dates when present. Never infer a skill, "
            "degree, or contact detail."
        ),
    },
    "legal_contract": {
        "version": "1.0.0",
        "label": "Legal contract",
        "description": "Contracts, agreements, amendments, and terms.",
        "fields": [
            "Contract Title", "Agreement Type", "Parties", "Reference Number", "Effective Date",
            "End Date", "Governing Law", "Contract Value", "Payment Terms", "Renewal Terms",
            "Termination Terms", "Notice Period", "Signatories",
        ],
        "guidance": (
            "Extract only clauses and details explicitly stated in the document. Copy party names, dates, "
            "reference numbers, governing-law text, and monetary values verbatim. Do not provide legal advice, "
            "interpret legal effect, or infer missing terms."
        ),
    },
    "engineering_drawing": {
        "version": "1.0.0",
        "label": "Engineering drawing",
        "description": "Technical drawings, P&IDs, electrical drawings, civil drawings, and schematics.",
        "fields": [
            "Drawing Title", "Drawing Number", "Revision", "Sheet Number", "Scale", "Drawing Date",
            "Designer", "Checker", "Approver", "Project Number", "Part Number", "Material", "Dimensions",
            "Tolerances", "Notes", "Bill of Materials", "Referenced Drawings", "Symbol Inventory",
            "Legend / Symbol Key", "Connection Summary",
        ],
        "guidance": (
            "Prioritize the title block, revision block, callouts, dimension annotations, notes, and bill of "
            "materials. Preserve units, plus/minus signs, diameter symbols, and tolerance notation exactly. "
            "Inspect the visible diagram for symbols, tags, callouts, and connection lines. Resolve each diagram "
            "tag to its named component or function using the legend, key, BOM, or adjacent label. Do not return "
            "generic labels such as `Part`, `Symbol`, `Item`, or a number as a component name. Do not estimate "
            "dimensions from drawing geometry or invent labels for symbols that are not legible."
        ),
    },
    "pid": {
        "version": "1.0.0",
        "label": "P&ID / Digitize P&ID",
        "description": "Engineering diagrams, including Piping and Instrumentation Diagrams for process plants and control systems.",
        "fields": [
            "Drawing Title", "Drawing Number", "Revision", "Sheet Number", "Plant / Unit", "Process Area",
            "Line Numbers", "Pipe Specifications", "Equipment List", "Valve List", "Instrument List",
            "Control Loops", "Safety Devices", "Flow Direction", "Dimensions / Callouts",
            "P&ID Notes", "Referenced Drawings",
        ],
        "guidance": (
            "Digitize the P&ID into verifiable engineering data. Read the legend/key and then identify equipment, "
            "piping, valves, instruments, control loops, safety devices, line numbers, and flow directions. Resolve "
            "each tag to its exact device/function name from the legend or conventional P&ID notation: examples "
            "include centrifugal pump, globe control valve, check valve, pressure transmitter, flow indicator, and "
            "pressure safety valve. Preserve tags verbatim (for example P-101, FV-101, PT-201, PSV-301). "
            "Preserve explicit dimensions and units exactly when shown. Never "
            "invent a device type, tag, connection, line number, or dimension; capture visible dimension callouts "
            "verbatim and omit ambiguous marks for review."
        ),
    },
    "mechanical_drawing": {
        "version": "1.0.0",
        "label": "Mechanical drawing",
        "description": "Mechanical part, assembly, fabrication, and machining drawings.",
        "fields": [
            "Part Name", "Part Number", "Drawing Number", "Revision", "Sheet Number", "Scale", "Material",
            "Finish", "Dimensions", "General Tolerances", "GD&T", "Thread Specifications", "Hole Callouts",
            "Surface Finish", "Bill of Materials", "Notes", "Feature Symbol Inventory",
        ],
        "guidance": (
            "Prioritize the title block, BOM, dimensions, GD&T frames, thread and hole callouts, material, finish, "
            "surface roughness, and tolerances. Preserve technical notation verbatim. Do not calculate a missing "
            "dimension, infer a tolerance, or translate a symbol into an unverified value. Inspect the original "
            "image and detail views even when OCR does not recognize a callout. Return every distinct legible "
            "dimension separately under Dimensions, preserving its prefix, repeat count, unit, angle, and tolerance. "
            "For Feature Symbol Inventory, list visible GD&T frames, datum identifiers, weld/surface-finish symbols, "
            "and geometric features such as slots, holes, bosses, and curved profiles; keep this separate from "
            "dimensions and component names. For assembly drawings, list each distinct, clearly identifiable "
            "physical component using its common functional name, even when no BOM or tag is printed; leave its tag "
            "number empty when absent. Join an assembly balloon to its exact BOM name when available. Do not count "
            "holes, slots, radii, or dimensions as separate components, and never invent a specific part number, "
            "material, or model name."
        ),
    },
}

CLASSIFICATION_CONFIDENCE_THRESHOLD = 0.72
MAX_DOCUMENT_TYPE_LABEL_LENGTH = 80
PID_TAG_PATTERN = re.compile(
    r"\b(?:[a-z]{1,5}[-_]\d{1,5}(?:[-_]\d{1,5})*|\d{1,4}[-_][a-z]{1,5}[-_]\d{1,5}(?:[-_]\d{1,5})*)\b",
    re.IGNORECASE,
)
PID_CONTEXT_PATTERN = re.compile(
    r"\b(?:valves?|instruments?|transmitters?|gauges?|switches|orifices?|"
    r"piping|process\s+flow|control\s+panel)\b",
    re.IGNORECASE,
)
MECHANICAL_DIMENSION_PATTERN = re.compile(
    r"(?<![\w.])(?:\d+\s*[x×]\s*)?(?:[rR]|[Øø⌀@O�])\s*"
    r"(?:\d+[.,]\d+|[.,]\d+|\d{3,})(?![\w.])",
    re.IGNORECASE,
)
CLASSIFICATION_RULES: dict[str, tuple[tuple[str, int, str], ...]] = {
    "invoice": (
        (r"\binvoice\b", 4, "invoice"),
        (r"\binvoice\s+(?:number|no\.?|#)\b", 3, "invoice identifier"),
        (r"\b(?:amount\s+due|bill\s+to|remit\s+to)\b", 2, "invoice billing terms"),
        (r"\b(?:subtotal|payment\s+terms|purchase\s+order)\b", 1, "invoice totals or terms"),
    ),
    "resume": (
        (r"\b(?:resume|résumé|curriculum\s+vitae|cv)\b", 5, "resume heading"),
        (r"\b(?:work|professional)\s+experience\b", 3, "work experience"),
        (r"\b(?:education|certifications|skills)\b", 1, "resume section"),
    ),
    "legal_contract": (
        (r"\b(?:agreement|contract)\b", 4, "agreement heading"),
        (r"\b(?:governing\s+law|effective\s+date|terms\s+and\s+conditions)\b", 2, "contract clause"),
        (r"\b(?:the\s+parties\s+agree|hereby|indemnif(?:y|ication)|termination)\b", 2, "contract language"),
        (r"\b(?:party|parties|signature|confidentiality)\b", 1, "contract section"),
    ),
    "pid": (
        (r"\b(?:p\s*&\s*id|piping\s+and\s+instrumentation)\b", 5, "P&ID heading"),
        (r"\b(?:instrument\s+index|control\s+valve|process\s+flow\s+diagram)\b", 2, "process diagram term"),
        (r"\b(?:pipe\s+specification|line\s+number|flow\s+direction)\b", 1, "process drawing detail"),
        (r"\b(?:P|FV|PT|PSV|FT|LT|TT)-\d{2,}\b", 2, "instrument or equipment tag"),
    ),
    "engineering_drawing": (
        (r"\bengineering\s+drawing\b", 4, "engineering drawing heading"),
        (r"\btitle\s+block\b", 2, "title block"),
        (r"\bdrawing\s+(?:number|no\.?|title)\b", 2, "drawing identifier"),
        (r"\b(?:revision|scale|bill\s+of\s+materials|schematic)\b", 1, "drawing detail"),
    ),
    "mechanical_drawing": (
        (r"\bmechanical\s+drawing\b", 4, "mechanical drawing heading"),
        (r"\b(?:gd\s*&?\s*t|geometric\s+dimensioning\s+and\s+tolerancing)\b", 4, "GD&T"),
        (r"\b(?:tolerance|thread\s+specification|surface\s+finish|hole\s+callout)\b", 2, "mechanical detail"),
    ),
}


def normalize_document_profile(profile: str | None) -> str:
    normalized = (profile or "auto").strip().lower().replace("-", "_").replace(" ", "_")
    normalized = {
        "universal_auto": "auto",
        "legal": "legal_contract",
        "contract": "legal_contract",
        "engineering_diagrams_pid": "pid",
        "engineering_diagram_pid": "pid",
        "p&id": "pid",
    }.get(normalized, normalized)
    if normalized not in DOCUMENT_PROFILES:
        raise ValueError(f"Unsupported document profile: {profile}")
    return normalized


def normalize_document_type_label(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    label = re.sub(r"\s+", " ", value).strip(" \t\r\n.,;:")
    if (
        not label
        or len(label) > MAX_DOCUMENT_TYPE_LABEL_LENGTH
        or label.casefold() in {"unknown", "unclassified", "not a document"}
    ):
        return None
    return label


def classify_document(text: str) -> dict[str, Any]:
    """Classify OCR text conservatively; low-confidence inputs use Universal Auto."""
    normalized_text = re.sub(r"\s+", " ", text).casefold()
    pid_tags = set(PID_TAG_PATTERN.findall(normalized_text))
    dense_pid_evidence = (
        len(pid_tags) >= 2 and PID_CONTEXT_PATTERN.search(normalized_text) is not None
    )
    dimension_callouts = {
        value.casefold()
        for value in MECHANICAL_DIMENSION_PATTERN.findall(normalized_text)
    }
    scored = []
    for profile_id, rules in CLASSIFICATION_RULES.items():
        score = 0
        evidence = []
        for pattern, weight, description in rules:
            if re.search(pattern, normalized_text, re.IGNORECASE):
                score += weight
                evidence.append(description)
        if profile_id == "pid" and dense_pid_evidence:
            score += min(len(pid_tags), 4) * 2
            evidence.append("multiple instrument-style tags with P&ID terminology")
        if profile_id == "mechanical_drawing" and len(dimension_callouts) >= 3:
            score += min(len(dimension_callouts), 4) + 2
            evidence.append("multiple radius or diameter dimension callouts")
        scored.append((score, profile_id, evidence))

    scored.sort(key=lambda result: result[0], reverse=True)
    best_score, candidate, evidence = scored[0]
    runner_up_score = scored[1][0]
    confidence = (
        best_score / (best_score + runner_up_score + 1)
        if best_score
        else 0.0
    )
    selected_profile = (
        candidate
        if (
            best_score >= 5 and confidence >= CLASSIFICATION_CONFIDENCE_THRESHOLD
        ) or (candidate == "pid" and dense_pid_evidence)
        else "auto"
    )
    detected_type = (
        DOCUMENT_PROFILES[candidate]["label"]
        if best_score >= 3
        else "unknown"
    )
    return {
        "detected_document_type": detected_type,
        "candidate_profile": candidate if best_score else None,
        "selected_profile": selected_profile,
        "confidence": round(confidence, 3),
        "evidence": evidence,
        "auto_fallback_used": selected_profile == "auto",
    }


def profile_for_document_type(document_type: str | None) -> str | None:
    """Map a multimodal model's document label to a supported extraction profile."""
    document_type = normalize_document_type_label(document_type)
    if not document_type:
        return None

    normalized = re.sub(r"[^a-z0-9]+", " ", document_type.casefold()).strip()
    profile_key = normalized.replace(" ", "_")
    if profile_key in DOCUMENT_PROFILES and profile_key != "auto":
        return profile_key
    if (
        re.search(r"\bp\s*(?:&|and)\s*i\s*d\b", document_type, re.IGNORECASE)
        or "piping and instrumentation" in normalized
        or "process and instrumentation" in normalized
    ):
        return "pid"
    if any(
        term in normalized
        for term in (
            "mechanical",
            "machining drawing",
            "part drawing",
            "fabrication drawing",
            "assembly drawing",
        )
    ):
        return "mechanical_drawing"
    if any(
        term in normalized
        for term in (
            "engineering drawing",
            "technical drawing",
            "electrical drawing",
            "civil drawing",
            "schematic",
            "blueprint",
        )
    ):
        return "engineering_drawing"
    if "invoice" in normalized or "receipt" in normalized or normalized == "bill":
        return "invoice"
    if normalized in {"cv", "resume"} or "curriculum vitae" in normalized:
        return "resume"
    if any(term in normalized for term in ("contract", "agreement")):
        return "legal_contract"
    return None


def get_document_profile(profile: str | None) -> dict[str, Any]:
    return DOCUMENT_PROFILES[normalize_document_profile(profile)]


def list_document_profiles() -> list[dict[str, str]]:
    return [
        {
            "id": profile_id,
            "label": profile["label"],
            "description": profile["description"],
            "version": profile["version"],
        }
        for profile_id, profile in DOCUMENT_PROFILES.items()
    ]
