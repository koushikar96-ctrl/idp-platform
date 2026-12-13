"""Unit and API integration tests for multimodal LLM extraction and grounding."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import fitz
import httpx
import pytest
from fastapi import HTTPException, UploadFile
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import converters, llm, main, persistence, pipeline, yolo  # noqa: E402
from app.limits import DocumentLimitError  # noqa: E402
from app.persistence import DocumentOwnerRecord, UserRecord  # noqa: E402
from app.profiles import (  # noqa: E402
    classify_document,
    list_document_profiles,
    profile_for_document_type,
)

TEST_USER = {"sub": "google-user-123", "email": "user@example.com", "name": "Test User"}


@pytest.fixture(autouse=True)
def use_file_repository(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("S3_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("SOFFICE_CMD", raising=False)
    monkeypatch.delenv("PID_MODEL_CHECKPOINT", raising=False)
    monkeypatch.delenv("PID_PYTHON", raising=False)
    monkeypatch.delenv("PID_MODEL_CONFIDENCE", raising=False)
    monkeypatch.setattr(main, "DATA", tmp_path)
    monkeypatch.setattr(main, "repository", main.DocumentRepository(tmp_path, url=""))
    monkeypatch.setattr(main, "object_store", main.ObjectStore())


def _make_pdf(path: Path, lines: list[str]) -> None:
    doc = fitz.open()
    page = doc.new_page(width=600, height=800)
    y = 72
    for line in lines:
        page.insert_text((50, y), line, fontsize=12)
        y += 22
    doc.save(path)
    doc.close()


def test_office_conversion_uses_configured_libreoffice(tmp_path, monkeypatch):
    source = tmp_path / "sample.docx"
    output_dir = tmp_path / "output"
    source.write_bytes(b"office document")
    output_dir.mkdir()
    monkeypatch.setenv("SOFFICE_CMD", "configured-soffice")
    monkeypatch.setattr(
        converters.shutil,
        "which",
        lambda command: "C:/tools/soffice.exe" if command == "configured-soffice" else None,
    )
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        (output_dir / "sample.pdf").write_bytes(b"%PDF-1.7")
        return Mock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(converters.subprocess, "run", run)

    converted = converters.convert_to_pdf(source, output_dir)

    assert converted == output_dir / "sample.pdf"
    assert commands == [[
        "C:/tools/soffice.exe",
        "--headless",
        "--convert-to",
        "pdf",
        "--outdir",
        str(output_dir),
        str(source),
    ]]


def test_office_conversion_surfaces_libreoffice_failure(tmp_path, monkeypatch):
    source = tmp_path / "sample.docx"
    output_dir = tmp_path / "output"
    source.write_bytes(b"office document")
    output_dir.mkdir()
    monkeypatch.setenv("SOFFICE_CMD", "configured-soffice")
    monkeypatch.setattr(
        converters.shutil,
        "which",
        lambda command: "C:/tools/soffice.exe" if command == "configured-soffice" else None,
    )
    monkeypatch.setattr(
        converters.subprocess,
        "run",
        lambda *_args, **_kwargs: Mock(
            returncode=1, stdout="", stderr="unsupported document format"
        ),
    )

    with pytest.raises(RuntimeError, match="unsupported document format"):
        converters.convert_to_pdf(source, output_dir)


def _process_accepted_job(response, repository, worker_id="test-worker"):
    from app.worker import process_claimed_job

    assert response.status_code == 202
    accepted = json.loads(response.body)
    job = repository.claim_job(worker_id)
    assert job is not None
    assert job["job_id"] == accepted["job_id"]
    process_claimed_job(job, worker_id)
    return accepted, repository.load_job(accepted["job_id"], TEST_USER["sub"])


class _FakeResp:
    def __init__(self, payload: dict, status_code: int = 200, headers: dict | None = None):
        self._payload = payload
        self.status_code = status_code
        self.headers = headers or {}
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


def test_pid_yolo_requires_checkpoint_and_isolated_python(monkeypatch, tmp_path):
    monkeypatch.delenv("PID_MODEL_CHECKPOINT", raising=False)
    monkeypatch.delenv("PID_PYTHON", raising=False)

    result = yolo.run_pid_yolo(tmp_path / "page.png")

    assert result["status"] == "unavailable"
    assert result["detections"] == []
    assert "PID_MODEL_CHECKPOINT and PID_PYTHON" in result["message"]


def test_pid_yolo_parses_normalized_detections(monkeypatch, tmp_path):
    checkpoint = tmp_path / "best.pt"
    python_executable = tmp_path / "python.exe"
    source = tmp_path / "page.png"
    checkpoint.touch()
    python_executable.touch()
    source.touch()
    monkeypatch.setenv("PID_MODEL_CHECKPOINT", str(checkpoint))
    monkeypatch.setenv("PID_PYTHON", str(python_executable))
    monkeypatch.setattr(
        yolo.subprocess,
        "run",
        Mock(return_value=Mock(
            returncode=0,
            stdout=json.dumps({
                "status": "completed",
                "detections": [{
                    "label": "Gate_Valve",
                    "confidence": 0.91,
                    "bbox": [0.1, 0.2, 0.3, 0.4],
                }],
            }),
            stderr="",
        )),
    )

    result = yolo.run_pid_yolo(source)

    assert result["status"] == "completed"
    assert result["detections"] == [{
        "label": "Gate_Valve",
        "confidence": 0.91,
        "bbox": [0.1, 0.2, 0.3, 0.4],
    }]


def test_pid_yolo_merges_detector_symbols_without_losing_llm_tag():
    symbols = [{
        "id": "llm-symbol",
        "component_name": "Control Valve",
        "tag_number": "FV-101",
        "confidence": 0.92,
        "status": "auto",
        "grounding": "ocr",
        "source": {"page": 1, "bbox": [0.1, 0.1, 0.2, 0.2]},
        "component_source": {"page": 1, "bbox": [0.3, 0.3, 0.4, 0.4]},
    }]
    detections = [
        {
            "page": 1,
            "label": "Control_Valve",
            "confidence": 0.88,
            "bbox": [0.3, 0.3, 0.4, 0.4],
        },
        {
            "page": 1,
            "label": "Gate_Valve",
            "confidence": 0.81,
            "bbox": [0.6, 0.6, 0.7, 0.7],
        },
    ]

    merged = pipeline._merge_pid_yolo_detections(symbols, detections)

    assert len(merged) == 2
    assert merged[0]["tag_number"] == "FV-101"
    assert merged[0]["detector"]["label"] == "Control Valve"
    assert merged[1]["component_name"] == "Gate Valve"
    assert merged[1]["tag_number"] == ""
    assert merged[1]["status"] == "needs_review"
    assert merged[1]["source"]["bbox"] == [0.6, 0.6, 0.7, 0.7]


def test_pid_profile_runs_detector_and_adds_reviewable_symbols(monkeypatch, tmp_path):
    page_image = tmp_path / "page-1.png"
    page_image.touch()
    detector = Mock(return_value={
        "status": "completed",
        "detections": [{
            "label": "Gate_Valve",
            "confidence": 0.86,
            "bbox": [0.2, 0.3, 0.4, 0.5],
        }],
        "message": None,
    })
    monkeypatch.setattr(pipeline, "run_pid_yolo", detector)

    result = pipeline.extract_fields(
        pages=[{"page": 1, "image": page_image.name, "width": 100, "height": 100}],
        words=[],
        out=tmp_path,
        doc_id="pid-test",
        filename="pid.png",
        provider="heuristic",
        document_profile="pid",
    )

    detector.assert_called_once_with(page_image)
    assert result["symbol_detection"]["status"] == "completed"
    assert result["symbols"][0]["component_name"] == "Gate Valve"
    assert result["symbols"][0]["tag_number"] == ""
    assert result["symbols"][0]["status"] == "needs_review"


def test_pid_profile_uses_yolo_when_llm_returns_no_fields(monkeypatch, tmp_path):
    page_image = tmp_path / "page-1.png"
    page_image.touch()
    llm_symbol = {
        "id": "llm-symbol",
        "component_name": "Control Valve",
        "tag_number": "FV-101",
        "confidence": 0.9,
        "status": "needs_review",
        "grounding": "vision",
        "source": {"page": 1, "bbox": [0.1, 0.1, 0.2, 0.2]},
        "component_source": {"page": 1, "bbox": [0.3, 0.3, 0.4, 0.4]},
    }
    monkeypatch.setattr(
        pipeline,
        "resolve_provider",
        lambda _provider: {"id": "openrouter"},
    )
    monkeypatch.setattr(pipeline, "llm_fields", lambda **_kwargs: {
        "engine": "llm+vision",
        "provider": "openrouter",
        "model": "test-model",
        "requested_model": "test-model",
        "document_type": "P&ID",
        "document_profile": "pid",
        "llm_warning": None,
        "fields": [],
        "symbols": [llm_symbol],
    })
    detector = Mock(return_value={
        "status": "completed",
        "detections": [{
            "label": "Gate_Valve",
            "confidence": 0.86,
            "bbox": [0.6, 0.6, 0.7, 0.7],
        }],
        "message": None,
    })
    monkeypatch.setattr(pipeline, "run_pid_yolo", detector)

    result = pipeline.extract_fields(
        pages=[{"page": 1, "image": page_image.name, "width": 100, "height": 100}],
        words=[],
        out=tmp_path,
        doc_id="pid-empty-fields",
        filename="pid.png",
        provider="openrouter",
        document_profile="pid",
    )

    detector.assert_called_once_with(page_image)
    assert result["fields"] == []
    assert {item["component_name"] for item in result["symbols"]} == {
        "Control Valve",
        "Gate Valve",
    }


def test_pid_profile_runs_yolo_alongside_successful_llm_extraction(monkeypatch, tmp_path):
    page_image = tmp_path / "page-1.png"
    page_image.touch()
    monkeypatch.setattr(
        pipeline,
        "resolve_provider",
        lambda _provider: {"id": "openrouter"},
    )
    monkeypatch.setattr(pipeline, "llm_fields", lambda **_kwargs: {
        "engine": "llm+vision",
        "provider": "openrouter",
        "model": "test-model",
        "requested_model": "test-model",
        "document_type": "P&ID",
        "document_profile": "pid",
        "llm_warning": None,
        "fields": [{
            "id": "field",
            "key": "Drawing number",
            "value": "PID-101",
            "confidence": 0.9,
            "status": "needs_review",
            "grounding": "vision",
            "source": {"page": 1, "bbox": [0.1, 0.1, 0.2, 0.2]},
        }],
        "symbols": [{
            "id": "symbol",
            "component_name": "Control Valve",
            "tag_number": "FV-101",
            "confidence": 0.9,
            "status": "needs_review",
            "grounding": "vision",
            "source": {"page": 1, "bbox": [0.3, 0.3, 0.4, 0.4]},
        }],
    })
    detector = Mock(return_value={
        "status": "completed",
        "detections": [{
            "label": "Gate_Valve",
            "confidence": 0.86,
            "bbox": [0.6, 0.6, 0.7, 0.7],
        }],
        "message": None,
    })
    monkeypatch.setattr(pipeline, "run_pid_yolo", detector)

    result = pipeline.extract_fields(
        pages=[{"page": 1, "image": page_image.name, "width": 100, "height": 100}],
        words=[],
        out=tmp_path,
        doc_id="pid-complete-llm",
        filename="pid.png",
        provider="openrouter",
        document_profile="pid",
    )

    detector.assert_called_once_with(page_image)
    assert result["symbol_detection"]["status"] == "completed"
    assert len(result["fields"]) == 1
    assert len(result["symbols"]) == 2
    assert result["symbols"][1]["component_name"] == "Gate Valve"


@pytest.mark.parametrize("document_profile", ["engineering_drawing", "mechanical_drawing"])
def test_non_pid_profile_does_not_run_pid_detector(monkeypatch, tmp_path, document_profile):
    detector = Mock()
    monkeypatch.setattr(pipeline, "run_pid_yolo", detector)

    result = pipeline.extract_fields(
        pages=[],
        words=[],
        out=tmp_path,
        doc_id="mechanical-test",
        filename="cad.webp",
        provider="heuristic",
        document_profile=document_profile,
    )

    detector.assert_not_called()
    assert "symbol_detection" not in result
    assert result["classification"]["method"] == "user_selected_profile"
    assert result["classification"]["confidence"] is None


def test_parse_llm_json_variants():
    # Object wrapped in markdown fences with trailing note
    raw = 'Here is the result:\n```json\n{"document_type": "invoice", "fields": [{"key": "Total", "value": "$100"}]}\n```\nDone.'
    parsed = llm.parse_llm_json(raw)
    assert parsed["document_type"] == "invoice"
    assert parsed["fields"] == [{"key": "Total", "value": "$100"}]
    assert parsed["symbols"] == []

    # Bare array
    arr = llm.parse_llm_json('[{"key": "ID", "value": "INV-9"}]')
    assert arr["document_type"] is None
    assert arr["fields"] == [{"key": "ID", "value": "INV-9"}]
    assert arr["symbols"] == []

    with pytest.raises(llm.LLMExtractionError):
        llm.parse_llm_json("no json here")


def test_engineering_profile_prompt_uses_domain_rules_and_schema():
    prompt = llm.build_extraction_prompt(
        page_texts=[(1, "DRAWING NO: M-42")],
        schema_fields=["Drawing Number", "GD&T"],
        document_profile="mechanical_drawing",
    )

    assert "Mechanical drawing" in prompt
    assert "thread and hole callouts" in prompt
    assert '"Drawing Number"' in prompt
    assert "Do not calculate a missing dimension" in prompt
    assert "Component rules" in prompt
    assert "each distinct physical part in an assembly" in prompt
    assert "common functional name" in prompt
    assert "leave `tag_number` empty" in prompt


def test_dimension_callouts_are_extracted_as_reviewable_ocr_field():
    words = _words_from_lines([
        "2x R.62S �1.625 R1.375 1.000 2.312 40°",
    ])
    for word in words:
        word["ocr_confidence"] = 0.8

    fields = pipeline._dimension_fields(words, "mechanical_drawing")

    assert [field["value"] for field in fields] == [
        "2x R.625", "Ø1.625", "R1.375", "1.000", "2.312", "40°",
    ]
    assert all(field["key"] == "Dimensions" for field in fields)
    assert all(field["status"] == "needs_review" for field in fields)
    assert all(field["grounding"] == "ocr" for field in fields)


def test_dimension_callouts_can_classify_an_image_only_mechanical_drawing():
    result = classify_document(
        "R750 Ø1.625 R1.375 1.000 2.312 40 degrees"
    )

    assert result["selected_profile"] == "mechanical_drawing"
    assert "multiple radius or diameter dimension callouts" in result["evidence"]


def test_ocr_dimensions_fill_gaps_in_partial_model_dimension_field():
    words = _words_from_lines(["R.625 Ø1.625 R1.375"])
    for word in words:
        word["ocr_confidence"] = 0.8
    existing = pipeline._field(
        "Dimensions",
        "R.625; R1.375",
        0.9,
        words[:1],
    )

    merged = pipeline._merge_ocr_dimension_fields(
        [existing],
        words,
        "mechanical_drawing",
    )

    assert [field["value"] for field in merged] == [
        "R.625; R1.375",
        "Ø1.625",
    ]
    assert merged[1]["status"] == "needs_review"
    assert merged[1]["source"]["bbox"] != existing["source"]["bbox"]


def test_auto_image_prompt_can_extract_visually_identifiable_components():
    prompt = llm.build_extraction_prompt(
        page_texts=[(1, "")],
        has_images=True,
        document_profile="auto",
    )

    assert "Conditional component inventory" in prompt
    assert "common functional name even when unlabelled" in prompt
    assert "Do not count holes, slots, radii, dimensions" in prompt
    assert "For engineering/mechanical/P&ID profiles, or Auto" in prompt


def test_auto_accepts_document_classification_without_ocr_fields(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    monkeypatch.setitem(
        llm._DISPATCH,
        "openrouter",
        lambda cfg, model, prompt, images: (
            json.dumps({
                "document_type": "mechanical_drawing",
                "fields": [],
                "symbols": [],
            }),
            model,
        ),
    )

    result = llm.extract_with_llm(
        page_texts=[(1, "")],
        provider="openrouter",
        vision=False,
        document_profile="auto",
    )

    assert result["document_type"] == "mechanical_drawing"
    assert result["items"] == []


def test_universal_auto_prompt_allows_open_world_document_categories():
    prompt = llm.build_extraction_prompt(
        page_texts=[(1, "Calibration Reference Standard")],
        has_images=True,
        document_profile="auto",
    )

    assert "open category label, not a closed list" in prompt
    assert "laboratory report" in prompt
    assert "Do not force an unfamiliar type into a known profile" in prompt
    assert "to one canonical value when supported" not in prompt


def test_universal_auto_text_only_prompt_classifies_using_text_evidence():
    prompt = llm.build_extraction_prompt(
        page_texts=[(1, "Calibration Reference Standard")],
        has_images=False,
        document_profile="auto",
    )

    assert "Use the supplied extracted text as classification evidence" in prompt
    assert "open category label, not a closed list" in prompt
    assert "category-specific facts using concise descriptive field names" in prompt


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  Laboratory   Calibration Certificate  ", "Laboratory Calibration Certificate"),
        ("unknown", None),
        ("unclassified", None),
        ("x" * 81, None),
        ({"category": "invoice"}, None),
    ],
)
def test_parse_llm_document_type_accepts_only_bounded_category_labels(raw, expected):
    parsed = llm.parse_llm_json(json.dumps({
        "document_type": raw,
        "fields": [],
        "symbols": [],
    }))

    assert parsed["document_type"] == expected


def test_pid_profile_has_piping_and_instrumentation_rules():
    prompt = llm.build_extraction_prompt(
        page_texts=[(1, "FV-101")], document_profile="pid",
    )
    assert "P&ID / Digitize P&ID" in prompt
    assert "pressure transmitter" in prompt
    assert "Component and symbol rules" in prompt


@pytest.mark.parametrize(
    ("text", "expected_profile"),
    [
        ("Invoice Number: INV-42 Amount Due: $100.00 Bill To Acme", "invoice"),
        ("Resume Professional Experience Education Skills", "resume"),
        ("Agreement Effective Date Governing Law The parties agree to these terms", "legal_contract"),
        ("Piping and Instrumentation Diagram P-101 FV-101 Control Valve Line Number", "pid"),
    ],
)
def test_local_classifier_selects_confident_builtin_profiles(text, expected_profile):
    result = classify_document(text)

    assert result["selected_profile"] == expected_profile
    assert result["detected_document_type"] != "unknown"
    assert result["confidence"] >= 0.72
    assert result["auto_fallback_used"] is False
    assert all(profile["version"] for profile in list_document_profiles())


def test_local_classifier_recognizes_dense_pid_tag_lists_without_p_id_heading():
    result = classify_document(
        "Engineering Drawing FV-101 PT-202 LG-10-190 Control Valve Pressure Gauge"
    )

    assert result["selected_profile"] == "pid"
    assert "multiple instrument-style tags with P&ID terminology" in result["evidence"]


def test_local_classifier_does_not_treat_plain_part_numbers_as_pid_tags():
    result = classify_document("Part numbers AB-12345 and XY-56789")

    assert result["selected_profile"] == "auto"


@pytest.mark.parametrize(
    ("document_type", "expected_profile"),
    [
        ("mechanical_drawing", "mechanical_drawing"),
        ("Mechanical part drawing", "mechanical_drawing"),
        ("P&ID", "pid"),
        ("piping and instrumentation diagram", "pid"),
        ("engineering drawing", "engineering_drawing"),
        ("receipt", "invoice"),
        ("curriculum vitae", "resume"),
        ("auto", None),
    ],
)
def test_visual_document_type_maps_to_supported_profile(document_type, expected_profile):
    assert profile_for_document_type(document_type) == expected_profile


def _words_from_lines(lines: list[str]) -> list[dict]:
    words = []
    for row, text in enumerate(lines):
        for column, token in enumerate(text.split()):
            x0 = 0.05 + column * 0.08
            words.append({
                "text": token,
                "bbox": [x0, 0.05 + row * 0.05, x0 + 0.06, 0.08 + row * 0.05],
                "line": f"1-0-{row}",
                "page": 1,
            })
    return words


def test_unknown_document_uses_versioned_universal_auto_and_grounded_fields(tmp_path):
    words = _words_from_lines([
        "Operations Summary",
        "Category: Internal",
        "Prepared By: Jane Doe",
        "Reference Number: REF-0042",
        "Signed On: 2025-01-03",
        "Amount: $42.00",
    ])
    original_words = json.loads(json.dumps(words))
    result = pipeline.extract_fields(
        pages=[{"page": 1, "image": "page_1.png", "width": 100, "height": 100}],
        words=words,
        out=tmp_path,
        doc_id="unknown-doc",
        filename="summary.pdf",
        provider="heuristic",
    )

    assert result["document_profile"] == "auto"
    assert result["classification"] == {
        "detected_document_type": "unknown",
        "candidate_profile": None,
        "selected_profile": "auto",
        "profile_version": "1.0.0",
        "confidence": 0.0,
        "auto_fallback_used": True,
        "method": "local_ocr_text",
        "evidence": [],
    }
    assert {
        (item["key"], item["value"])
        for item in result["fields"]
    } >= {
        ("Document Title", "Operations Summary"),
        ("Document Category", "Internal"),
        ("Prepared By", "Jane Doe"),
        ("Reference Number", "REF-0042"),
        ("Signed On", "2025-01-03"),
        ("Amount", "$42.00"),
    }
    assert all(item["source"] and item["grounding"] == "ocr" for item in result["fields"])
    assert words == original_words


def test_auto_profile_classifies_invoice_and_records_profile_version(tmp_path):
    words = _words_from_lines([
        "Invoice Number: INV-42",
        "Amount Due: $100.00",
        "Bill To: Acme",
    ])
    result = pipeline.extract_fields(
        pages=[{"page": 1, "image": "page_1.png", "width": 100, "height": 100}],
        words=words,
        out=tmp_path,
        doc_id="invoice-doc",
        filename="invoice.pdf",
        provider="heuristic",
    )

    assert result["classification"]["detected_document_type"] == "Invoice"
    assert result["classification"]["selected_profile"] == "invoice"
    assert result["classification"]["profile_version"] == "1.0.0"
    assert result["classification"]["auto_fallback_used"] is False
    assert result["document_profile"] == "invoice"


def test_universal_auto_uses_visual_type_then_runs_specialized_extraction(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    calls = []
    detector = Mock()
    monkeypatch.setattr(pipeline, "run_pid_yolo", detector)

    def fake_extract(**kwargs):
        calls.append(kwargs)
        if kwargs["document_profile"] == "auto":
            return {
                "engine": "llm+vision",
                "provider": "openrouter",
                "model": "test/model",
                "requested_model": "openrouter/free",
                "document_type": None,
                "document_profile": "auto",
                "llm_warning": None,
                "fields": [{
                    "key": "Document Category",
                    "value": "Mechanical drawing",
                    "page": 1,
                    "confidence": 0.9,
                    "bbox": [0.1, 0.1, 0.3, 0.2],
                }],
                "symbols": [],
            }
        return {
            "engine": "llm+vision",
            "provider": "openrouter",
            "model": "test/model",
            "requested_model": "test/model",
            "document_type": "Mechanical drawing",
            "document_profile": "mechanical_drawing",
            "llm_warning": None,
            "fields": [],
            "symbols": [],
        }

    monkeypatch.setattr(pipeline, "llm_fields", fake_extract)
    result = pipeline.extract_fields(
        pages=[{"page": 1, "image": "page_1.png", "width": 623, "height": 382}],
        words=[],
        out=tmp_path,
        doc_id="visual-auto-mechanical",
        filename="drawing.png",
        provider="auto",
    )

    assert [call["document_profile"] for call in calls] == [
        "auto", "mechanical_drawing",
    ]
    assert result["document_profile"] == "mechanical_drawing"
    assert result["requested_document_profile"] == "auto"
    assert result["classification"]["method"] == "llm_vision"
    assert result["classification"]["confidence"] is None
    assert result["classification"]["auto_fallback_used"] is False
    assert "Dimensions" in result["schema_fields"]
    detector.assert_not_called()


def test_fast_universal_auto_skips_second_specialist_extraction(tmp_path, monkeypatch):
    calls = []

    def fake_extract(**kwargs):
        calls.append(kwargs)
        return {
            "engine": "llm+vision",
            "provider": "openrouter",
            "model": "test/model",
            "requested_model": "test/model",
            "document_type": "Mechanical drawing",
            "document_profile": "auto",
            "llm_warning": None,
            "fields": [],
            "symbols": [],
        }

    monkeypatch.setattr(pipeline, "llm_fields", fake_extract)
    result = pipeline.extract_fields(
        pages=[{"page": 1, "image": "page_1.png", "width": 623, "height": 382}],
        words=[],
        out=tmp_path,
        doc_id="visual-auto-fast",
        filename="drawing.png",
        provider="openrouter",
        extraction_mode="fast",
    )

    assert len(calls) == 1
    assert calls[0]["extraction_mode"] == "fast"
    assert result["document_profile"] == "mechanical_drawing"
    assert result["extraction_mode"] == "fast"


def test_universal_auto_keeps_unfamiliar_visual_category_and_uses_generic_profile(
    tmp_path, monkeypatch
):
    calls = []

    def fake_extract(**kwargs):
        calls.append(kwargs)
        return {
            "engine": "llm+vision",
            "provider": "openrouter",
            "model": "test/model",
            "requested_model": "test/model",
            "document_type": "Laboratory Calibration Certificate",
            "document_profile": "auto",
            "extraction_mode": "deep",
            "llm_warning": None,
            "pages_processed": [1],
            "batch_count": 1,
            "fields": [],
            "symbols": [],
        }

    monkeypatch.setattr(pipeline, "llm_fields", fake_extract)
    result = pipeline.extract_fields(
        pages=[{"page": 1, "image": "page_1.png", "width": 600, "height": 800}],
        words=[],
        out=tmp_path,
        doc_id="open-world-category",
        filename="certificate.png",
        provider="openrouter",
        document_profile="auto",
        extraction_mode="deep",
    )

    assert len(calls) == 1
    assert result["document_type"] == "Laboratory Calibration Certificate"
    assert result["document_profile"] == "auto"
    assert result["classification"]["detected_document_type"] == (
        "Laboratory Calibration Certificate"
    )
    assert result["classification"]["candidate_profile"] is None
    assert result["classification"]["selected_profile"] == "auto"
    assert result["classification"]["method"] == "llm_vision"
    assert result["classification"]["auto_fallback_used"] is True
    assert result["schema_fields"] == pipeline.get_document_profile("auto")["fields"]


def test_universal_auto_runs_pid_yolo_only_after_visual_pid_classification(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    extraction_calls = []
    detector = Mock(return_value={
        "status": "completed",
        "detections": [{
            "label": "Control Valve",
            "confidence": 0.88,
            "bbox": [0.2, 0.2, 0.4, 0.4],
        }],
        "message": None,
    })
    monkeypatch.setattr(pipeline, "run_pid_yolo", detector)

    def fake_extract(**kwargs):
        extraction_calls.append(kwargs)
        profile = kwargs["document_profile"]
        return {
            "engine": "llm+vision",
            "provider": "openrouter",
            "model": "test/model",
            "requested_model": "test/model",
            "document_type": "P&ID" if profile == "auto" else "pid",
            "document_profile": profile,
            "llm_warning": None,
            "fields": [],
            "symbols": [],
        }

    monkeypatch.setattr(pipeline, "llm_fields", fake_extract)
    result = pipeline.extract_fields(
        pages=[{"page": 1, "image": "page_1.png", "width": 400, "height": 400}],
        words=[],
        out=tmp_path,
        doc_id="visual-auto-pid",
        filename="diagram.png",
        provider="auto",
    )

    assert [call["document_profile"] for call in extraction_calls] == ["auto", "pid"]
    detector.assert_called_once_with(tmp_path / "page_1.png")
    assert result["document_profile"] == "pid"
    assert result["symbol_detection"]["status"] == "completed"
    assert result["symbols"][0]["component_name"] == "Control Valve"


def test_rule_based_fallback_uses_schema_labels_and_unlabeled_values(tmp_path):
    words = _words_from_lines([
        "Invoice Number INV-42",
        "Email",
        "ada@example.com",
        "+1 (415) 555-0134",
        "Policy expires 2027-03-01",
        "Discount rate 15%",
    ])
    result = pipeline.extract_fields(
        pages=[{"page": 1, "image": "page_1.png", "width": 100, "height": 100}],
        words=words,
        out=tmp_path,
        doc_id="rule-based-doc",
        filename="custom.pdf",
        provider="heuristic",
        document_profile="invoice",
        schema_fields=["Invoice Number", "Email"],
    )

    extracted = {(item["key"], item["value"]) for item in result["fields"]}
    assert {
        ("Invoice Number", "INV-42"),
        ("Email", "ada@example.com"),
        ("Phone", "+1 (415) 555-0134"),
        ("Date", "2027-03-01"),
        ("Percentage", "15%"),
    } <= extracted
    assert all(item["source"] and item["grounding"] == "ocr" for item in result["fields"])
    assert all(item["status"] in {"auto", "needs_review"} for item in result["fields"])


def test_auto_provider_falls_back_from_gemini_to_openrouter(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    fallback_result = {
        "engine": "llm+grounding",
        "provider": "openrouter",
        "model": "openrouter/free",
        "requested_model": "openrouter/free",
        "document_type": "invoice",
        "document_profile": "invoice",
        "llm_warning": None,
        "fields": [],
        "symbols": [],
    }
    with patch(
        "app.pipeline.llm_fields",
        side_effect=[llm.LLMExtractionError("Gemini unavailable"), fallback_result],
    ) as mock_extract:
        result = pipeline.extract_fields(
            pages=[{"page": 1, "image": "page_1.png", "width": 100, "height": 100}],
            words=_words_from_lines(["Invoice Number: INV-42", "Amount Due: $100.00"]),
            out=tmp_path,
            doc_id="fallback-doc",
            filename="invoice.pdf",
            provider="auto",
        )

    assert [call.kwargs["provider"] for call in mock_extract.call_args_list] == [
        "gemini", "openrouter",
    ]
    assert mock_extract.call_args_list[1].kwargs["model"] is None
    assert result["provider"] == "openrouter"
    assert result["engine"] == "llm+grounding"
    assert result["llm_error"] is None
    assert result["llm_warning"] is None
    assert "Gemini failed" in result["provider_fallback_warning"]


def test_gemini_and_openrouter_failures_fall_back_to_heuristics(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    with patch(
        "app.pipeline.llm_fields",
        side_effect=[
            llm.LLMExtractionError("Gemini unavailable"),
            llm.LLMExtractionError("OpenRouter unavailable"),
        ],
    ) as mock_extract:
        result = pipeline.extract_fields(
            pages=[{"page": 1, "image": "page_1.png", "width": 100, "height": 100}],
            words=_words_from_lines(["Invoice Number: INV-42"]),
            out=tmp_path,
            doc_id="heuristic-fallback-doc",
            filename="invoice.pdf",
            provider="gemini",
            strict=True,
        )

    assert mock_extract.call_count == 2
    assert result["engine"] == "heuristic"
    assert result["provider"] is None
    assert result["fields"][0]["value"] == "INV-42"
    assert "Gemini failed" in result["llm_error"]
    assert "OpenRouter fallback failed" in result["llm_error"]


def test_universal_auto_prompt_requires_verbatim_grounded_values():
    prompt = llm.build_extraction_prompt(
        page_texts=[(1, "Memo Title")],
        schema_fields=["Document Title", "Dates", "Amounts"],
    )

    assert "Universal Auto" in prompt
    assert "Preserve wording, spelling, dates, identifiers, and amounts exactly" in prompt
    assert "Do not infer missing values" in prompt


def test_vision_prompt_requires_boxes_for_connectors():
    prompt = llm.build_extraction_prompt(
        page_texts=[(1, "Invoice Number: INV-1")], has_images=True,
    )
    assert "MUST include" in prompt
    assert "Do not return an item that cannot be located" in prompt


def test_extraction_batches_all_explicitly_numbered_images(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    page_images = []
    for page in range(1, 10):
        image_path = tmp_path / f"page_{page}.png"
        image_path.touch()
        page_images.append((page, image_path))

    calls = []

    def fake_caller(cfg, model, prompt, images):
        assert cfg["id"] == "openrouter"
        assert model == llm.get_provider_config("openrouter")["model"]
        calls.append((prompt, images))
        return json.dumps({
            "fields": [{
                "key": "Reference Number",
                "value": "REF-1",
                "page": 1,
                "bbox": [0.1, 0.1, 0.2, 0.2],
            }],
            "symbols": [],
        })

    monkeypatch.setattr(llm, "_encode_page_image", lambda path: (path.name, "image/png"))
    monkeypatch.setitem(llm._DISPATCH, "openrouter", fake_caller)
    result = llm.extract_with_llm(
        page_texts=[(page, f"page {page} text") for page in range(1, 10) if page != 2],
        page_images=page_images,
        provider="openrouter",
        document_profile="invoice",
    )

    assert len(calls) == 2
    assert [len(images) for _, images in calls] == [8, 1]
    assert "original document page(s) 1, 2, 3, 4, 5, 6, 7, 8" in calls[0][0]
    assert "original document page(s) 9" in calls[1][0]
    assert result["pages_processed"] == list(range(1, 10))
    assert result["batch_count"] == 2
    assert len(result["items"]) == 1


def test_diagram_detail_montage_contains_overlapping_page_regions(tmp_path, monkeypatch):
    image_path = tmp_path / "diagram.png"
    image = Image.new("RGB", (400, 400), "white")
    for box, color in (
        ((0, 0, 200, 200), "red"),
        ((200, 0, 400, 200), "green"),
        ((0, 200, 200, 400), "blue"),
        ((200, 200, 400, 400), "yellow"),
    ):
        image.paste(color, box)
    image.save(image_path)

    captured = []
    monkeypatch.setattr(
        llm,
        "_encode_rgb_image",
        lambda value, max_dim: (captured.append(value.copy()) or "encoded", "image/jpeg"),
    )
    llm._encode_diagram_detail_image(image_path, max_dim=400)

    montage = captured[0]
    assert montage.size == (400, 400)
    assert montage.getpixel((100, 100)) == (255, 0, 0)
    assert montage.getpixel((300, 100)) == (0, 128, 0)
    assert montage.getpixel((100, 300)) == (0, 0, 255)
    assert montage.getpixel((300, 300)) == (255, 255, 0)
    assert montage.getpixel((186, 45)) == montage.getpixel((223, 45)) == (0, 128, 0)
    assert montage.getpixel((45, 186)) == montage.getpixel((45, 223)) == (0, 0, 255)


def test_diagram_profiles_send_detail_montages_and_merge_duplicate_symbols(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    page_images = []
    for page in range(1, 6):
        image_path = tmp_path / f"page_{page}.png"
        image_path.touch()
        page_images.append((page, image_path))

    calls = []

    def fake_caller(cfg, model, prompt, images):
        calls.append((prompt, images))
        page = int(next(image for image, _ in images if image.startswith("full:"))
                   .split("page_")[1].split(".")[0])
        symbol = {
            "component_name": "Control Valve",
            "tag_number": f"FV-{page}",
            "page": page,
            "confidence": 0.9,
            "bbox": [0.1, 0.1, 0.2, 0.2],
        }
        return json.dumps({
            "fields": [],
            "symbols": [symbol, dict(symbol)],
        })

    monkeypatch.setattr(
        llm, "_encode_page_image", lambda path: (f"full:{path.name}", "image/jpeg")
    )
    monkeypatch.setattr(
        llm, "_encode_diagram_detail_image",
        lambda path: (f"detail:{path.name}", "image/jpeg", 2, 2),
    )
    monkeypatch.setitem(llm._DISPATCH, "openrouter", fake_caller)

    result = llm.extract_with_llm(
        page_texts=[(page, f"page {page} tag FV-{page}") for page in range(1, 6)],
        page_images=page_images,
        provider="openrouter",
        document_profile="pid",
    )

    assert [len(images) for _, images in calls] == [8, 2]
    assert all("2 rows by 2 columns" in prompt for prompt, _ in calls)
    assert result["pages_processed"] == [1, 2, 3, 4, 5]
    assert [(symbol["page"], symbol["tag_number"]) for symbol in result["symbols"]] == [
        (1, "FV-1"), (5, "FV-5"),
    ]


def test_fast_mode_uses_one_model_and_skips_detail_images(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    image_path = tmp_path / "drawing.png"
    image_path.touch()
    calls = []

    def fake_caller(cfg, model, prompt, images):
        calls.append((cfg, model, prompt, images))
        return json.dumps({"fields": [], "symbols": [{
            "component_name": "Control Valve",
            "tag_number": "FV-101",
            "page": 1,
            "confidence": 0.9,
            "bbox": [0.1, 0.1, 0.2, 0.2],
        }]})

    monkeypatch.setattr(
        llm, "_encode_page_image", lambda path: ("full-image", "image/png")
    )
    monkeypatch.setattr(
        llm, "_encode_diagram_detail_image",
        lambda path: pytest.fail("Fast mode must not encode diagram detail tiles"),
    )
    monkeypatch.setattr(
        llm, "_list_openrouter_free_models",
        lambda *args: pytest.fail("Fast mode must not discover fallback models"),
    )
    monkeypatch.setitem(llm._DISPATCH, "openrouter", fake_caller)

    result = llm.extract_with_llm(
        page_texts=[(1, "FV-101")],
        page_images=[(1, image_path)],
        provider="openrouter",
        document_profile="pid",
        extraction_mode="fast",
    )

    assert len(calls) == 1
    assert len(calls[0][3]) == 1
    assert calls[0][0]["_request_timeout"] == llm.FAST_LLM_TIMEOUT
    assert calls[0][0]["_max_retries"] == 0
    assert "detail-tile montage" not in calls[0][2]
    assert result["extraction_mode"] == "fast"


def test_adaptive_diagram_detail_layout_scales_for_large_drawings():
    assert llm.diagram_detail_layout(4000, 2000) == (2, 3)
    regions = llm.diagram_detail_regions(4000, 2000)
    assert len(regions) == 6
    assert regions[0] == pytest.approx((0.0, 0.0, 0.3833, 0.55), abs=0.001)
    assert regions[-1][2:] == (1.0, 1.0)


def test_pid_ocr_tag_association_is_conservative_and_preserves_sources():
    component_source = {"page": 1, "bbox": [0.4, 0.4, 0.5, 0.5]}
    base_symbol = {
        "id": "symbol-1",
        "tag_number": "",
        "status": "needs_review",
        "source": component_source,
        "component_source": component_source,
    }
    symbols = [dict(base_symbol)]
    words = [{
        "text": "FV-101",
        "bbox": [0.53, 0.42, 0.59, 0.45],
        "page": 1,
        "line": "1-1",
        "ocr_confidence": 0.94,
    }]

    associated = pipeline._associate_ocr_tags_to_symbols(symbols, words)

    assert associated[0]["tag_number"] == "FV-101"
    assert associated[0]["tag_source"] == {
        "page": 1,
        "bbox": [0.53, 0.42, 0.59, 0.45],
    }
    assert associated[0]["tag_grounding"] == "ocr"
    assert associated[0]["source"] is component_source
    assert associated[0]["status"] == "needs_review"

    ambiguous_symbols = [
        {**base_symbol, "id": "symbol-1"},
        {**base_symbol, "id": "symbol-2"},
    ]
    ambiguous = pipeline._associate_ocr_tags_to_symbols(
        ambiguous_symbols, words
    )
    assert [symbol["tag_number"] for symbol in ambiguous] == ["", ""]


def test_extract_fields_applies_ocr_tag_association_to_pid_results(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    monkeypatch.setattr(
        pipeline,
        "llm_fields",
        lambda **kwargs: {
            "engine": "llm+vision",
            "provider": "openrouter",
            "model": "test/model",
            "requested_model": "test/model",
            "document_type": "P&ID",
            "document_profile": "pid",
            "extraction_mode": "fast",
            "llm_warning": None,
            "pages_processed": [1],
            "batch_count": 1,
            "fields": [],
            "symbols": [{
                "id": "symbol-1",
                "component_name": "Control Valve",
                "tag_number": "",
                "confidence": 0.8,
                "status": "needs_review",
                "grounding": "vision",
                "source": {"page": 1, "bbox": [0.4, 0.4, 0.5, 0.5]},
                "component_source": {"page": 1, "bbox": [0.4, 0.4, 0.5, 0.5]},
            }],
        },
    )
    monkeypatch.setattr(
        pipeline,
        "run_pid_yolo",
        lambda path: {"status": "unavailable", "detections": [], "message": None},
    )

    result = pipeline.extract_fields(
        pages=[{"page": 1, "image": "page_1.png", "width": 1000, "height": 1000}],
        words=[{
            "text": "FV-101",
            "bbox": [0.53, 0.42, 0.59, 0.45],
            "page": 1,
            "line": "1-1",
            "ocr_confidence": 0.94,
        }],
        out=tmp_path,
        doc_id="pid-ocr-tag",
        filename="pid.png",
        provider="openrouter",
        document_profile="pid",
        extraction_mode="fast",
    )

    symbol = result["symbols"][0]
    assert symbol["tag_number"] == "FV-101"
    assert symbol["tag_grounding"] == "ocr"
    assert symbol["tag_source"]["page"] == 1


def test_extract_with_llm_keeps_multiple_crop_views_for_one_page(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    crop_paths = []
    for index in range(4):
        crop_path = tmp_path / f"crop_{index + 1}.jpg"
        crop_path.touch()
        crop_paths.append(crop_path)
    calls = []

    def fake_caller(cfg, model, prompt, images):
        calls.append((prompt, images))
        return json.dumps({
            "fields": [],
            "symbols": [{
                "component_name": "Pressure Gauge",
                "tag_number": "PI-101",
                "page": 1,
                "bbox": [0.2, 0.2, 0.3, 0.3],
            }],
        }), model

    monkeypatch.setattr(llm, "_encode_page_image", lambda path: (path.name, "image/jpeg"))
    monkeypatch.setitem(llm._DISPATCH, "openrouter", fake_caller)
    result = llm.extract_with_llm(
        page_texts=[(1, "PI-101")],
        page_images=[(1, path) for path in crop_paths],
        provider="openrouter",
        document_profile="pid",
        include_diagram_details=False,
        max_pages_per_batch=1,
        instructions="Use the original page coordinate system.",
    )

    assert len(calls) == 1
    assert [image for image, _ in calls[0][1]] == [path.name for path in crop_paths]
    assert calls[0][0].count("original document page(s) 1") == 1
    assert result["symbols"][0]["tag_number"] == "PI-101"


def test_pid_llm_fields_merge_focused_crop_inventory(tmp_path, monkeypatch):
    source = tmp_path / "page_1.png"
    Image.new("RGB", (400, 400), "white").save(source)
    first_symbol = {
        "component_name": "Globe Valve",
        "tag_number": "FV-101",
        "page": 1,
        "confidence": 0.8,
        "bbox": [0.1, 0.1, 0.2, 0.2],
    }
    second_symbol = {
        "component_name": "Pressure Gauge",
        "tag_number": "PI-101",
        "page": 1,
        "confidence": 0.9,
        "bbox": [0.5, 0.5, 0.6, 0.6],
    }
    calls = []

    def fake_extract(**kwargs):
        calls.append(kwargs)
        symbols = (
            [first_symbol]
            if len(calls) == 1
            else [dict(first_symbol), second_symbol]
        )
        return {
            "provider": "openrouter",
            "model": "test/model:free",
            "requested_model": "openrouter/free",
            "vision_used": True,
            "document_type": "P&ID",
            "document_profile": "pid",
            "vision_fallback": None,
            "items": [],
            "symbols": symbols,
            "pages_processed": [1],
            "batch_count": 1,
        }

    monkeypatch.setattr(pipeline, "extract_with_llm", fake_extract)
    result = pipeline.llm_fields(
        pages=[{"page": 1, "image": source.name, "width": 400, "height": 400}],
        words=[],
        out=tmp_path,
        provider="openrouter",
        vision=True,
        document_profile="pid",
    )

    assert len(calls) == 2
    assert len(calls[0]["page_images"]) == 1
    assert len(calls[1]["page_images"]) == 4
    assert calls[1]["include_diagram_details"] is False
    assert calls[1]["max_pages_per_batch"] == 1
    assert "normalized bounding boxes" in calls[1]["instructions"]
    assert [(item["component_name"], item["tag_number"]) for item in result["symbols"]] == [
        ("Globe Valve", "FV-101"),
        ("Pressure Gauge", "PI-101"),
    ]


def test_pid_crop_pass_recovers_when_full_page_model_returns_empty(tmp_path, monkeypatch):
    source = tmp_path / "page_1.png"
    Image.new("RGB", (400, 400), "white").save(source)
    calls = []

    def fake_extract(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise llm.LLMExtractionError("full-page result was empty")
        return {
            "provider": "openrouter",
            "model": "test/crop-model:free",
            "requested_model": "openrouter/free",
            "vision_used": True,
            "document_type": "P&ID",
            "document_profile": "pid",
            "vision_fallback": None,
            "items": [],
            "symbols": [{
                "component_name": "Check Valve",
                "tag_number": "CV-105",
                "page": 1,
                "confidence": 0.85,
                "bbox": [0.25, 0.25, 0.4, 0.4],
            }],
            "pages_processed": [1],
            "batch_count": 1,
        }

    monkeypatch.setattr(pipeline, "extract_with_llm", fake_extract)
    result = pipeline.llm_fields(
        pages=[{"page": 1, "image": source.name, "width": 400, "height": 400}],
        words=[],
        out=tmp_path,
        provider="openrouter",
        vision=True,
        document_profile="pid",
    )

    assert len(calls) == 2
    assert result["symbols"][0]["component_name"] == "Check Valve"
    assert result["symbols"][0]["tag_number"] == "CV-105"
    assert result["llm_warning"]


def test_mechanical_profile_runs_focused_pass_for_missing_features(tmp_path, monkeypatch):
    source = tmp_path / "page_1.png"
    Image.new("RGB", (400, 400), "white").save(source)
    calls = []

    def fake_extract(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            items = [{
                "key": "Dimensions",
                "value": "Ø1.625; R1.750",
                "page": 1,
                "confidence": 0.9,
                "bbox": [0.2, 0.2, 0.5, 0.3],
            }]
        else:
            items = [{
                "key": "Feature Symbol Inventory",
                "value": "central circular hole; elongated slot; curved outer profile",
                "page": 1,
                "confidence": 0.85,
                "bbox": [0.1, 0.1, 0.9, 0.9],
            }]
        return {
            "provider": "openrouter",
            "model": "test/model",
            "requested_model": "openrouter/free",
            "vision_used": True,
            "document_type": "Mechanical drawing",
            "document_profile": "mechanical_drawing",
            "vision_fallback": None,
            "items": items,
            "symbols": [],
            "pages_processed": [1],
            "batch_count": 1,
        }

    monkeypatch.setattr(pipeline, "extract_with_llm", fake_extract)
    result = pipeline.llm_fields(
        pages=[{"page": 1, "image": source.name, "width": 400, "height": 400}],
        words=[],
        out=tmp_path,
        provider="openrouter",
        vision=True,
        document_profile="mechanical_drawing",
    )

    assert len(calls) == 2
    assert len(calls[1]["page_images"]) == 4
    assert "single-piece part" in calls[1]["instructions"]
    assert "Feature Symbol Inventory" in {
        item["key"] for item in result["fields"]
    }


def test_long_page_text_is_split_without_loss():
    text = "first line\n" + ("x" * (llm.MAX_BATCH_TEXT_CHARS + 100)) + "\nlast line"
    chunks = llm._split_page_text(text, llm.MAX_BATCH_TEXT_CHARS - 128)

    assert "".join(chunks) == text
    assert all(len(chunk) <= llm.MAX_BATCH_TEXT_CHARS - 128 for chunk in chunks)


def test_symbol_items_are_normalized_from_llm_response(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    image_path = tmp_path / "page_1.png"
    Image.new("RGB", (200, 300), color="white").save(image_path)
    payload = {
        "choices": [{"message": {"content": json.dumps({
            "document_type": "engineering drawing", "fields": [],
            "symbols": [{"component_name": "Throttle Valve", "tag_number": "UV-35245", "page": 1,
                         "confidence": 0.91, "bbox": [100, 200, 200, 260]}],
        })}}],
    }
    with patch("app.llm.httpx.post", return_value=_FakeResp(payload)):
        result = llm.extract_with_llm(
            page_texts=[(1, "UV-35245")], image_paths=[image_path], provider="openrouter",
            document_profile="engineering_drawing",
        )
    assert result["symbols"] == [{
        "component_name": "Throttle Valve", "tag_number": "UV-35245", "page": 1,
        "confidence": 0.91, "bbox": [0.1, 0.2, 0.2, 0.26],
    }]


def test_resolve_provider_priority_and_errors(monkeypatch):
    for var in (
        "LLM_PROVIDER",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    assert llm.resolve_provider("auto") is None

    with pytest.raises(llm.LLMConfigError):
        llm.resolve_provider("gemini")

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    cfg = llm.resolve_provider("auto")
    assert cfg is not None
    assert cfg["id"] == "openrouter"

    monkeypatch.setenv("GEMINI_API_KEY", "gm-test")
    assert llm.resolve_provider("auto")["id"] == "gemini"
    assert llm.resolve_provider("openrouter")["id"] == "openrouter"
    with pytest.raises(llm.LLMConfigError, match="Unsupported LLM provider"):
        llm.resolve_provider("unsupported")


def test_grounding_single_split_and_multiline():
    words = [
        {"text": "Total", "bbox": [0.1, 0.1, 0.2, 0.12], "line": "1-0-0", "page": 1},
        {"text": "$", "bbox": [0.22, 0.1, 0.23, 0.12], "line": "1-0-0", "page": 1},
        {"text": "1,250.00", "bbox": [0.24, 0.1, 0.34, 0.12], "line": "1-0-0", "page": 1},
        {"text": "221B", "bbox": [0.1, 0.2, 0.16, 0.22], "line": "1-0-1", "page": 1},
        {"text": "Baker", "bbox": [0.17, 0.2, 0.24, 0.22], "line": "1-0-1", "page": 1},
        {"text": "Street,", "bbox": [0.1, 0.23, 0.18, 0.25], "line": "1-0-2", "page": 1},
        {"text": "London", "bbox": [0.19, 0.23, 0.28, 0.25], "line": "1-0-2", "page": 1},
    ]

    ws_amt, score_amt = pipeline.ground("$1,250.00", words)
    assert ws_amt is not None and score_amt >= 0.95
    assert [w["text"] for w in ws_amt] == ["$", "1,250.00"]

    ws_addr, score_addr = pipeline.ground("221B Baker Street, London", words)
    assert ws_addr is not None and score_addr >= 0.95
    assert len(ws_addr) == 4


def test_grounding_prefers_nearby_matching_field_label():
    words = _words_from_lines([
        "Reference: INV-42",
        "Invoice Number: INV-42",
    ])

    matched, score = pipeline.ground("INV-42", words, field_key="Invoice Number")

    assert matched is not None
    assert score == 1.0
    assert matched[0]["line"] == words[-2]["line"]


def test_llm_field_keeps_model_and_ocr_confidence_separate(tmp_path, monkeypatch):
    words = _words_from_lines(["Invoice Number: INV-42"])
    monkeypatch.setattr(
        pipeline,
        "extract_with_llm",
        lambda **_: {
            "items": [{
                "key": "Invoice Number",
                "value": "INV-42",
                "page": 1,
                "confidence": 0.63,
                "bbox": None,
            }],
            "symbols": [],
            "provider": "gemini",
            "model": "gemini-test",
            "requested_model": "gemini-test",
            "vision_used": False,
            "document_type": "invoice",
            "document_profile": "invoice",
            "vision_fallback": None,
            "pages_processed": [1],
            "batch_count": 1,
        },
    )

    result = pipeline.llm_fields(
        pages=[{"page": 1, "image": "page_1.png", "width": 100, "height": 100}],
        words=words,
        out=tmp_path,
    )
    field = result["fields"][0]

    assert field["model_confidence"] == 0.63
    assert field["grounding_confidence"] == 1.0
    assert field["confidence"] == 0.63
    assert field["status"] == "needs_review"


def test_ocr_unavailable_is_reported_in_extraction_result(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "pytesseract", None)
    image_path = tmp_path / "scan.png"
    Image.new("RGB", (20, 20), color="white").save(image_path)
    pages, words = pipeline.normalize(image_path, tmp_path)
    result = pipeline.extract_fields(
        pages=pages,
        words=words,
        out=tmp_path,
        doc_id="ocr-warning",
        filename="scan.png",
        provider="heuristic",
    )

    assert "pytesseract is not installed" in result["ocr_warnings"][0]


def test_ocr_uses_configured_tesseract_executable(tmp_path, monkeypatch):
    executable = tmp_path / "tesseract.exe"
    executable.touch()
    monkeypatch.setenv("TESSERACT_CMD", str(executable))
    monkeypatch.setattr(pipeline.shutil, "which", lambda command: None)
    monkeypatch.setattr(
        pipeline.pytesseract,
        "image_to_data",
        lambda image, output_type: {
            "text": ["Invoice"],
            "conf": ["95"],
            "left": [10],
            "top": [20],
            "width": [30],
            "height": [10],
            "block_num": [1],
            "par_num": [1],
            "line_num": [1],
        },
    )

    assert pipeline.has_ocr()
    words = pipeline._ocr(Image.new("RGB", (100, 100)), 1)

    assert words[0]["text"] == "Invoice"
    assert pipeline.pytesseract.pytesseract.tesseract_cmd == str(executable)


def test_ocr_upscales_small_images_and_preserves_original_coordinates(monkeypatch):
    calls = []

    def fake_image_to_data(image, output_type, config=None):
        calls.append((image.size, config))
        if config == "--psm 11":
            return {
                "text": ["R1.375", "noise"],
                "conf": ["25", "25"],
                "left": [400, 800],
                "top": [200, 300],
                "width": [120, 80],
                "height": [40, 30],
                "block_num": [1, 1],
                "par_num": [1, 1],
                "line_num": [1, 1],
            }
        if config is None:
            noise = [
                "~", "(1", "'S", "7%,", "|", "SESH", "<==", "ay", "Wiis",
                "ee", "VA", "=", "Ras!", "�Sr", "ay", "�", "508", "{5.8081",
            ]
            return {
                "text": noise,
                "conf": ["85"] * len(noise),
                "left": list(range(0, len(noise) * 10, 10)),
                "top": [10] * len(noise),
                "width": [8] * len(noise),
                "height": [10] * len(noise),
                "block_num": [1] * len(noise),
                "par_num": [1] * len(noise),
                "line_num": list(range(1, len(noise) + 1)),
            }
        return {
            "text": [],
            "conf": [],
            "left": [],
            "top": [],
            "width": [],
            "height": [],
            "block_num": [],
            "par_num": [],
            "line_num": [],
        }

    monkeypatch.setattr(pipeline, "_find_tesseract", lambda: "tesseract")
    monkeypatch.setattr(
        pipeline.pytesseract, "image_to_data", fake_image_to_data
    )
    warnings = []

    words = pipeline._ocr(Image.new("RGB", (401, 302)), 1, warnings)

    dimension_word = next(word for word in words if word["text"] == "R1.375")
    assert dimension_word["ocr_confidence"] == 0.25
    assert dimension_word["bbox"] == pytest.approx([
        100 / 401,
        50 / 302,
        130 / 401,
        60 / 302,
    ])
    assert calls[:3] == [
        ((401, 302), None),
        ((1604, 1208), "--psm 11"),
        ((1604, 1208), "--psm 6"),
    ]
    assert calls[3:] == [((884, 664), "--psm 11")] * 4
    assert "verify technical dimensions" in warnings[0]


def test_deep_ocr_recovers_text_from_large_page_crops(monkeypatch):
    calls = []

    def fake_image_to_data(image, output_type, config=None):
        calls.append((image.size, config))
        if config is None:
            return {
                "text": [],
                "conf": [],
                "left": [],
                "top": [],
                "width": [],
                "height": [],
                "block_num": [],
                "par_num": [],
                "line_num": [],
            }
        return {
            "text": ["FV-101"],
            "conf": ["92"],
            "left": [100],
            "top": [80],
            "width": [160],
            "height": [30],
            "block_num": [1],
            "par_num": [1],
            "line_num": [1],
        }

    monkeypatch.setattr(pipeline, "_find_tesseract", lambda: "tesseract")
    monkeypatch.setattr(pipeline.pytesseract, "image_to_data", fake_image_to_data)
    warnings = []
    image = Image.new("RGB", (1300, 1300), "white")
    try:
        words = pipeline._ocr(image, 1, warnings, extraction_mode="deep")
        deep_call_count = len(calls)
        calls.clear()
        fast_words = pipeline._ocr(image, 1, extraction_mode="fast")
    finally:
        image.close()

    recovered = next(word for word in words if word["text"] == "FV-101")
    assert recovered["bbox"] == pytest.approx([
        100 / 3 / 1300,
        80 / 3 / 1300,
        (100 + 160) / 3 / 1300,
        (80 + 30) / 3 / 1300,
    ])
    assert deep_call_count == 5
    assert fast_words == []
    assert len(calls) == 1
    assert "detail crops" in warnings[0]


def test_explicit_openrouter_failure_falls_back_to_heuristics(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    with patch(
        "app.pipeline.llm_fields",
        side_effect=llm.LLMExtractionError("OpenRouter unavailable"),
    ):
        result = pipeline.extract_fields(
            pages=[{"page": 1, "image": "page_1.png", "width": 100, "height": 100}],
            words=_words_from_lines(["Invoice Number: INV-42"]),
            out=tmp_path,
            doc_id="openrouter-fallback",
            filename="invoice.pdf",
            provider="openrouter",
            strict=True,
        )

    assert result["engine"] == "heuristic"
    assert result["fields"][0]["value"] == "INV-42"
    assert "OpenRouter unavailable" in result["llm_error"]


@pytest.mark.parametrize(
    "provider,env_key,env_val,mock_payload",
    [
        (
            "gemini",
            "GEMINI_API_KEY",
            "gm-key",
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps({
                                        "document_type": "invoice",
                                        "fields": [
                                            {"key": "Invoice No", "value": "INV-42", "page": 1, "confidence": 0.97},
                                            {"key": "Signature", "value": "Signed", "page": 1, "confidence": 0.88, "bbox": [100, 800, 300, 850]},
                                        ],
                                    })
                                }
                            ]
                        }
                    }
                ]
            },
        ),
        (
            "openrouter",
            "OPENROUTER_API_KEY",
            "or-key",
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps({
                                "document_type": "invoice",
                                "fields": [{"key": "Invoice No", "value": "INV-42", "page": 1, "confidence": 0.93}],
                            })
                        }
                    }
                ]
            },
        ),
    ],
)
def test_extract_with_llm_providers(tmp_path, monkeypatch, provider, env_key, env_val, mock_payload):
    monkeypatch.setenv(env_key, env_val)
    img_path = tmp_path / "page_1.png"
    Image.new("RGB", (200, 300), color="white").save(img_path)

    with patch("app.llm.httpx.post", return_value=_FakeResp(mock_payload)) as mock_post:
        res = llm.extract_with_llm(
            page_texts=[(1, "Invoice No: INV-42")],
            image_paths=[img_path],
            provider=provider,
            schema_fields=["Invoice No"],
            instructions="Extract invoice number",
            vision=True,
        )

    assert mock_post.called
    assert res["provider"] == provider
    assert res["requested_model"] == llm.get_provider_config(provider)["model"]
    assert res["vision_used"] is True
    assert res["document_type"] == "invoice"
    assert res["items"][0]["key"] == "Invoice No"
    assert res["items"][0]["value"] == "INV-42"
    if provider == "gemini":
        request = mock_post.call_args
        assert env_val not in request.args[0]
        assert request.kwargs["headers"]["x-goog-api-key"] == env_val
        # Check 0..1000 bbox was normalized to 0..1
        assert res["items"][1]["bbox"] == [0.1, 0.8, 0.3, 0.85]


def test_openrouter_rate_limit_retry(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    imgs = []
    for i in range(5):
        p = tmp_path / f"page_{i + 1}.png"
        Image.new("RGB", (100, 100), color="white").save(p)
        imgs.append(p)

    ok_resp = _FakeResp({
        "choices": [{
            "message": {
                "content": json.dumps({
                    "document_type": "invoice",
                    "fields": [{"key": "Invoice No", "value": "INV-42", "page": 1, "confidence": 0.9}],
                })
            }
        }]
    })
    rate_resp = _FakeResp({"error": "rate limit"}, status_code=429, headers={"Retry-After": "0.01"})

    with patch("app.llm.time.sleep") as mock_sleep, patch(
        "app.llm.httpx.post", side_effect=[rate_resp, ok_resp]
    ) as mock_post:
        res = llm.extract_with_llm(
            page_texts=[(1, "Invoice No: INV-42")],
            image_paths=imgs,
            provider="openrouter",
            vision=True,
        )

    assert mock_sleep.called
    assert mock_post.call_count == 2
    sent_content = mock_post.call_args.kwargs["json"]["messages"][0]["content"]
    sent_images = [c for c in sent_content if c["type"] == "image_url"]
    assert len(sent_images) == 5
    assert res["items"][0]["value"] == "INV-42"


def test_post_retries_transient_transport_error():
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    connection_reset = httpx.ConnectError(
        "[WinError 10054] An existing connection was forcibly closed",
        request=request,
    )
    response = _FakeResp({"ok": True})

    with patch("app.llm.time.sleep") as mock_sleep, patch(
        "app.llm.httpx.post", side_effect=[connection_reset, response]
    ) as mock_post:
        result = llm._post_with_retry(str(request.url), json_body={"test": True})

    assert result is response
    assert mock_post.call_count == 2
    mock_sleep.assert_called_once_with(1.5)


def test_post_surfaces_transport_error_after_bounded_retries():
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    connection_reset = httpx.ConnectError("connection reset", request=request)
    retry_count = llm.MAX_RETRIES

    with patch("app.llm.time.sleep") as mock_sleep, patch(
        "app.llm.httpx.post", side_effect=connection_reset
    ) as mock_post:
        with pytest.raises(httpx.ConnectError, match="connection reset"):
            llm._post_with_retry(str(request.url), json_body={"test": True})

    assert mock_post.call_count == retry_count + 1
    assert mock_sleep.call_count == retry_count


def test_image_rejection_retries_using_document_text(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    image_path = tmp_path / "page.png"
    Image.new("RGB", (100, 100), color="white").save(image_path)
    rejected = _FakeResp({"error": {"message": "This model does not support image input"}}, status_code=400)
    accepted = _FakeResp({"choices": [{"message": {"content": json.dumps({
        "fields": [{"key": "Invoice Number", "value": "INV-1"}],
    })}}]})
    with patch("app.llm.httpx.post", side_effect=[rejected, accepted]) as post:
        result = llm.extract_with_llm(
            page_texts=[(1, "Invoice Number: INV-1")], image_paths=[image_path], provider="openrouter",
        )
    assert post.call_count == 2
    assert result["vision_used"] is False
    assert "rejected image input" in result["vision_fallback"]
    retry_content = post.call_args_list[1].kwargs["json"]["messages"][0]["content"][0]["text"]
    assert "text-only batch covers original document page(s) 1" in retry_content


def test_openrouter_uses_provider_reported_model(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    payload = {
        "model": "google/gemini-routed-vision",
        "choices": [{"message": {"content": json.dumps({
            "fields": [{"key": "Reference", "value": "REF-1"}],
        })}}],
    }
    with patch("app.llm.httpx.post", return_value=_FakeResp(payload)):
        result = llm.extract_with_llm(page_texts=[(1, "hello")], provider="openrouter", vision=False)
    assert result["model"] == "google/gemini-routed-vision"
    assert result["requested_model"] == llm.get_provider_config("openrouter")["model"]


def test_openrouter_retries_empty_result_with_another_free_model(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    monkeypatch.setattr(
        llm,
        "_list_openrouter_free_models",
        lambda cfg, vision: ["test/first:free", "test/second:free"],
    )
    calls = []

    def fake_caller(cfg, model, prompt, images):
        calls.append(model)
        if model == "test/second:free":
            return json.dumps({
                "fields": [{"key": "Invoice Number", "value": "INV-1"}],
                "symbols": [],
            }), model
        return json.dumps({"fields": [], "symbols": []}), model

    monkeypatch.setitem(llm._DISPATCH, "openrouter", fake_caller)
    result = llm.extract_with_llm(
        page_texts=[(1, "Invoice Number: INV-1")],
        provider="openrouter",
        vision=False,
    )

    assert calls == ["openrouter/free", "test/first:free", "test/second:free"]
    assert result["model"] == "test/second:free"
    assert result["items"][0]["value"] == "INV-1"
    assert "after 3 attempt(s)" in result["vision_fallback"]


def test_openrouter_fails_after_all_free_models_return_empty(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    monkeypatch.setattr(
        llm,
        "_list_openrouter_free_models",
        lambda cfg, vision: ["test/first:free", "test/second:free"],
    )
    calls = []

    def fake_caller(cfg, model, prompt, images):
        calls.append(model)
        return json.dumps({"fields": [], "symbols": []}), model

    monkeypatch.setitem(llm._DISPATCH, "openrouter", fake_caller)
    with pytest.raises(
        llm.LLMExtractionError,
        match="returned no extractable fields or components",
    ):
        llm.extract_with_llm(
            page_texts=[(1, "Invoice Number: INV-1")],
            provider="openrouter",
            vision=False,
        )

    assert calls == ["openrouter/free", "test/first:free", "test/second:free"]


def test_empty_openrouter_responses_fall_back_to_ocr_fields(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    monkeypatch.setattr(
        llm,
        "_list_openrouter_free_models",
        lambda cfg, vision: ["test/first:free", "test/second:free"],
    )
    monkeypatch.setitem(
        llm._DISPATCH,
        "openrouter",
        lambda cfg, model, prompt, images: (
            json.dumps({"fields": [], "symbols": []}),
            model,
        ),
    )

    result = pipeline.extract_fields(
        pages=[{"page": 1, "image": "page_1.png", "width": 100, "height": 100}],
        words=_words_from_lines(["Invoice Number: INV-1"]),
        out=tmp_path,
        doc_id="empty-model-result",
        filename="invoice.pdf",
        provider="openrouter",
        vision=False,
        strict=True,
    )

    assert result["engine"] == "heuristic"
    assert any(field["value"] == "INV-1" for field in result["fields"])
    assert "returned no extractable fields or components" in result["llm_error"]


def test_openrouter_tries_up_to_three_free_vision_models(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    image_path = tmp_path / "page.png"
    Image.new("RGB", (100, 100), color="white").save(image_path)

    def free_vision_model(model_id):
        return {
            "id": model_id,
            "pricing": {"prompt": "0", "completion": "0"},
            "architecture": {
                "input_modalities": ["text", "image"],
                "output_modalities": ["text"],
            },
            "expiration_date": None,
        }

    catalog = _FakeResp({"data": [
        free_vision_model("test/first:free"),
        free_vision_model("test/second:free"),
        free_vision_model("test/third:free"),
        {
            "id": "test/text-only:free",
            "pricing": {"prompt": "0", "completion": "0"},
            "architecture": {
                "input_modalities": ["text"],
                "output_modalities": ["text"],
            },
        },
        {
            "id": "test/paid-vision",
            "pricing": {"prompt": "0.01", "completion": "0.01"},
            "architecture": {
                "input_modalities": ["text", "image"],
                "output_modalities": ["text"],
            },
        },
    ]})
    unavailable = _FakeResp({"error": {"message": "model unavailable"}}, status_code=404)
    successful = _FakeResp({
        "model": "test/second:free",
        "choices": [{"message": {"content": json.dumps({
            "fields": [{"key": "Invoice Number", "value": "INV-1"}],
        })}}],
    })
    with patch("app.llm.httpx.get", return_value=catalog) as mock_get, patch(
        "app.llm.httpx.post",
        side_effect=[unavailable, unavailable, successful],
    ) as mock_post:
        result = llm.extract_with_llm(
            page_texts=[(1, "Invoice Number: INV-1")],
            image_paths=[image_path],
            provider="openrouter",
        )

    assert mock_get.call_count == 1
    assert [
        call.kwargs["json"]["model"] for call in mock_post.call_args_list
    ] == ["openrouter/free", "test/first:free", "test/second:free"]
    assert result["model"] == "test/second:free"
    assert "after 3 attempt(s)" in result["vision_fallback"]


def test_openrouter_reports_failure_after_three_free_model_attempts(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    free_models = _FakeResp({"data": [
        {
            "id": f"test/model-{index}:free",
            "pricing": {"prompt": "0", "completion": "0"},
            "architecture": {
                "input_modalities": ["text", "image"],
                "output_modalities": ["text"],
            },
        }
        for index in range(1, 4)
    ]})
    unavailable = _FakeResp({"error": {"message": "model unavailable"}}, status_code=404)

    with patch("app.llm.httpx.get", return_value=free_models), patch(
        "app.llm.httpx.post",
        side_effect=[unavailable, unavailable, unavailable],
    ) as mock_post:
        with pytest.raises(llm.LLMExtractionError, match="after 3 model attempt"):
            llm.extract_with_llm(
                page_texts=[(1, "Invoice Number: INV-1")],
                provider="openrouter",
                vision=False,
            )

    assert mock_post.call_count == 3


def test_api_upload_reextract_and_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATA", tmp_path)
    repository = main.DocumentRepository(tmp_path, url="sqlite+pysqlite:///:memory:")
    monkeypatch.setattr(main, "repository", repository)
    store = Mock()
    store.enabled = True
    monkeypatch.setattr(main, "object_store", store)
    for var in (
        "LLM_PROVIDER",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    pdf_path = tmp_path / "sample.pdf"
    _make_pdf(pdf_path, ["Invoice Number: INV-2026-01", "Vendor: Acme Corp", "Amount Due: $499.00"])

    # 1. Providers endpoint
    prov = main.get_providers()
    assert [provider["id"] for provider in prov["providers"]] == ["gemini", "openrouter"]

    # 2. Upload with no LLM configured -> heuristic fallback
    up_file = UploadFile(filename="sample.pdf", file=io.BytesIO(pdf_path.read_bytes()))
    response = main.upload(file=up_file, user=TEST_USER)
    accepted, job = _process_accepted_job(response, repository)
    assert job["status"] == "completed"
    doc = repository.load_owned(accepted["document_id"], TEST_USER["sub"])
    assert doc["engine"] == "heuristic"
    assert len(doc["fields"]) == 3
    assert doc["classification"]["selected_profile"] == "invoice"
    assert doc["classification"]["profile_version"] == "1.0.0"
    assert doc["classification"]["auto_fallback_used"] is False
    assert (tmp_path / accepted["document_id"] / "words.json").exists()
    assert (tmp_path / accepted["document_id"] / ".owner").read_text() == TEST_USER["sub"]
    store.sync_directory.assert_called_once_with(
        accepted["document_id"], tmp_path / accepted["document_id"]
    )

    # Empty cached OCR is refreshed from the source document during re-extraction.
    (tmp_path / accepted["document_id"] / "words.json").write_text("[]")
    response = main.reextract_document(
        accepted["document_id"],
        main.ExtractRequest(provider="heuristic"),
        user=TEST_USER,
    )
    _, job = _process_accepted_job(response, repository)
    assert job["status"] == "completed"
    refreshed = repository.load_owned(accepted["document_id"], TEST_USER["sub"])
    assert len(refreshed["fields"]) == 3
    assert json.loads(
        (tmp_path / accepted["document_id"] / "words.json").read_text()
    )

    # 3. Gemini failure tries OpenRouter, then falls back to heuristics
    response = main.reextract_document(
        accepted["document_id"],
        main.ExtractRequest(provider="gemini"),
        user=TEST_USER,
    )
    _, job = _process_accepted_job(response, repository)
    assert job["status"] == "completed"
    failed_over = repository.load_owned(accepted["document_id"], TEST_USER["sub"])
    assert failed_over["engine"] == "heuristic"
    assert "Gemini failed" in failed_over["llm_error"]
    assert "OpenRouter fallback failed" in failed_over["llm_error"]

    # 4. Re-extract with mocked Gemini vision + custom schema
    monkeypatch.setenv("GEMINI_API_KEY", "gm-key")
    gemini_resp = _FakeResp({
        "candidates": [{
            "content": {
                "parts": [{
                    "text": json.dumps({
                        "document_type": "invoice",
                        "fields": [
                            {"key": "Vendor", "value": "Acme Corp", "page": 1, "confidence": 0.99},
                            {"key": "Amount Due", "value": "$499.00", "page": 1, "confidence": 0.98},
                            {"key": "Stamp", "value": "PAID", "page": 1, "confidence": 0.85, "bbox": [0.5, 0.5, 0.7, 0.6]},
                        ],
                    })
                }]
            }
        }]
    })
    with patch("app.llm.httpx.post", return_value=gemini_resp):
        response = main.reextract_document(
            accepted["document_id"],
            main.ExtractRequest(
                provider="gemini",
                schema_fields=["Vendor", "Amount Due", "Stamp"],
                vision=True,
            ),
            user=TEST_USER,
        )
        _, job = _process_accepted_job(response, repository)
    assert job["status"] == "completed"
    updated = repository.load_owned(accepted["document_id"], TEST_USER["sub"])
    assert updated["engine"] == "llm+vision"
    assert updated["provider"] == "gemini"
    assert updated["document_type"] == "invoice"
    assert updated["classification"]["selected_profile"] == "invoice"
    assert updated["requested_document_profile"] == "auto"
    assert updated["fields"][0]["grounding"] == "ocr"
    assert updated["fields"][0]["source"]["page"] == 1
    assert updated["fields"][2]["grounding"] == "vision"
    assert updated["fields"][2]["source"]["bbox"] == [0.5, 0.5, 0.7, 0.6]
    assert store.hydrate_directory.call_count == 3
    assert store.sync_directory.call_count == 4

    # 5. Correction still works
    fid = updated["fields"][0]["id"]
    corr = main.correct_field(
        doc["id"], fid, main.Correction(value="Acme Corporation"), user=TEST_USER
    )
    assert corr["status"] == "corrected"
    assert corr["value"] == "Acme Corporation"

    # 6. Auto upload when configured LLM fails -> heuristic fallback with llm_error surfaced
    with patch("app.llm.httpx.post", return_value=_FakeResp({"error": "bad key"}, status_code=401)):
        fb_file = UploadFile(filename="sample.pdf", file=io.BytesIO(pdf_path.read_bytes()))
        response = main.upload(file=fb_file, user=TEST_USER)
        fb_job, job = _process_accepted_job(response, repository)
    assert job["status"] == "completed"
    fb_doc = repository.load_owned(fb_job["document_id"], TEST_USER["sub"])
    assert fb_doc["engine"] == "heuristic"
    assert "Gemini API error (401)" in fb_doc["llm_error"]


def test_upload_rejects_file_over_configured_limit_and_cleans_partial_data(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATA", tmp_path)
    monkeypatch.setattr(main, "repository", main.DocumentRepository(tmp_path, url="sqlite+pysqlite:///:memory:"))
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 4)
    uploaded = UploadFile(filename="large.pdf", file=io.BytesIO(b"12345"))

    with pytest.raises(HTTPException) as exc_info:
        main.upload(file=uploaded, user=TEST_USER)

    assert exc_info.value.status_code == 413
    assert list(tmp_path.iterdir()) == []


def test_upload_request_limit_rejects_oversized_content_length_before_auth(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 4)
    with TestClient(main.app) as client:
        response = client.post(
            "/api/documents",
            content=b"",
            headers={"Content-Length": str(4 + 1024 * 1024 + 1)},
        )

    assert response.status_code == 413


def test_pdf_page_limit_is_checked_before_rendering(tmp_path, monkeypatch):
    pdf_path = tmp_path / "many-pages.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.new_page()
    doc.save(pdf_path)
    doc.close()
    monkeypatch.setattr(pipeline, "MAX_DOCUMENT_PAGES", 1)

    with pytest.raises(DocumentLimitError, match="maximum is 1"):
        pipeline._render_mupdf(pdf_path, tmp_path)


def test_pdf_page_selection_keeps_original_page_numbers(tmp_path):
    pdf_path = tmp_path / "three-pages.pdf"
    doc = fitz.open()
    for page_number in range(1, 4):
        page = doc.new_page()
        page.insert_text((50, 72), f"Invoice Number: INV-{page_number}", fontsize=12)
    doc.save(pdf_path)
    doc.close()

    assert pipeline.inspect_page_count(pdf_path, tmp_path) == 3
    pages, words = pipeline.normalize(pdf_path, tmp_path, selected_pages=[2])

    assert [page["page"] for page in pages] == [2]
    assert all(word["page"] == 2 for word in words)
    assert (tmp_path / "page_2.png").exists()
    assert not (tmp_path / "page_1.png").exists()


def test_multiframe_image_page_selection_keeps_original_frame_numbers(tmp_path):
    image_path = tmp_path / "three-frames.tiff"
    frames = [Image.new("RGB", (20, 20), color=(index * 50, 0, 0)) for index in range(3)]
    frames[0].save(image_path, save_all=True, append_images=frames[1:])

    assert pipeline.inspect_page_count(image_path, tmp_path) == 3
    pages, words = converters.render_image_pages(
        image_path, tmp_path, selected_pages={2}
    )

    assert [page["page"] for page in pages] == [2]
    assert pages[0]["image"] == "page_2.png"
    assert words == []


def test_staged_upload_processes_only_selected_pages(tmp_path, monkeypatch):
    repository = main.DocumentRepository(
        tmp_path, url="sqlite+pysqlite:///:memory:"
    )
    monkeypatch.setattr(main, "repository", repository)
    monkeypatch.setattr(main, "object_store", Mock())

    pdf_path = tmp_path / "source.pdf"
    doc = fitz.open()
    for page_number in range(1, 4):
        page = doc.new_page()
        page.insert_text((50, 72), f"Invoice Number: INV-{page_number}", fontsize=12)
    doc.save(pdf_path)
    doc.close()

    staged = main.inspect_upload(
        UploadFile(filename="source.pdf", file=io.BytesIO(pdf_path.read_bytes())),
        TEST_USER,
    )
    assert staged["page_count"] == 3

    with pytest.raises(HTTPException) as exc_info:
        main.process_inspected_upload(
            staged["inspection_id"],
            main.ProcessInspectionRequest(selected_pages=[4]),
            TEST_USER,
        )
    assert exc_info.value.status_code == 400

    response = main.process_inspected_upload(
        staged["inspection_id"],
        main.ProcessInspectionRequest(
            provider="heuristic",
            selected_pages=[2],
        ),
        TEST_USER,
    )
    accepted, job = _process_accepted_job(response, repository)
    assert job["status"] == "completed"
    result = repository.load_owned(accepted["document_id"], TEST_USER["sub"])
    assert [page["page"] for page in result["pages"]] == [2]
    assert result["metadata"]["page_count"] == 3
    assert all(word["page"] == 2 for word in json.loads(
        (tmp_path / accepted["document_id"] / "words.json").read_text()
    ))

    staged_all = main.inspect_upload(
        UploadFile(filename="source.pdf", file=io.BytesIO(pdf_path.read_bytes())),
        TEST_USER,
    )
    response_all = main.process_inspected_upload(
        staged_all["inspection_id"],
        main.ProcessInspectionRequest(provider="heuristic"),
        TEST_USER,
    )
    accepted_all, job_all = _process_accepted_job(response_all, repository)
    assert job_all["status"] == "completed"
    result_all = repository.load_owned(accepted_all["document_id"], TEST_USER["sub"])
    assert [page["page"] for page in result_all["pages"]] == [1, 2, 3]
    assert result_all["metadata"]["page_count"] == 3


def test_image_pixel_limit_rejects_large_frame(tmp_path, monkeypatch):
    image_path = tmp_path / "large.png"
    Image.new("RGB", (4, 4), color="white").save(image_path)
    monkeypatch.setattr(converters, "MAX_IMAGE_PIXELS", 15)

    with pytest.raises(DocumentLimitError, match="pixel page limit"):
        converters.render_image_pages(image_path, tmp_path)


def test_document_delete_removes_owned_local_assets_and_refuses_other_owner(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATA", tmp_path)
    doc_id = "abcdef012345"
    doc_dir = tmp_path / doc_id
    doc_dir.mkdir()
    (doc_dir / ".owner").write_text(TEST_USER["sub"])
    (doc_dir / "result.json").write_text(json.dumps({
        "id": doc_id,
        "filename": "sample.pdf",
        "fields": [],
        "pages": [],
    }))
    (doc_dir / "source.pdf").write_bytes(b"source")

    with pytest.raises(HTTPException) as exc_info:
        main.delete_document(doc_id, {"sub": "another-user", "email": "other@example.com"})
    assert exc_info.value.status_code == 404
    assert (doc_dir / "source.pdf").exists()

    assert main.delete_document(doc_id, TEST_USER) == {"ok": True}
    assert not doc_dir.exists()


def test_object_store_delete_removes_all_document_prefix_objects():
    store = main.ObjectStore()
    store.endpoint = "http://minio"
    client = Mock()
    paginator = Mock()
    paginator.paginate.return_value = [{
        "Versions": [
            {"Key": "documents/abcdef012345/source.pdf", "VersionId": "source-v1"},
            {"Key": "documents/abcdef012345/page_1.png", "VersionId": "page-v1"},
        ],
        "DeleteMarkers": [
            {"Key": "documents/abcdef012345/page_1.png", "VersionId": "marker-v1"},
        ],
    }]
    client.get_paginator.return_value = paginator
    client.delete_objects.return_value = {"Errors": []}
    store.client = client

    store.delete_directory("abcdef012345")

    client.get_paginator.assert_called_once_with("list_object_versions")
    paginator.paginate.assert_called_once_with(
        Bucket="idp-documents",
        Prefix="documents/abcdef012345/",
    )
    client.delete_objects.assert_called_once_with(
        Bucket="idp-documents",
        Delete={
            "Objects": [
                {"Key": "documents/abcdef012345/source.pdf", "VersionId": "source-v1"},
                {"Key": "documents/abcdef012345/page_1.png", "VersionId": "page-v1"},
                {"Key": "documents/abcdef012345/page_1.png", "VersionId": "marker-v1"},
            ],
            "Quiet": True,
        },
    )


def test_object_store_can_refresh_regenerated_ocr_cache(tmp_path, monkeypatch):
    store = main.ObjectStore()
    store.endpoint = "http://minio"
    client = Mock()
    store.client = client
    monkeypatch.setattr(store, "has_asset", lambda document_id, path: True)
    (tmp_path / "words.json").write_text("[]")
    (tmp_path / "source.pdf").write_bytes(b"source")

    store.sync_directory(
        "abcdef012345",
        tmp_path,
        only_missing=True,
        overwrite_paths={"words.json"},
    )

    client.upload_file.assert_called_once()
    args, kwargs = client.upload_file.call_args
    assert args[1:] == ("idp-documents", "documents/abcdef012345/words.json")
    assert kwargs["ExtraArgs"]["ContentType"] == "application/json"


def test_database_document_delete_blocks_active_jobs_then_removes_records(tmp_path):
    repository = main.DocumentRepository(
        tmp_path, url=f"sqlite+pysqlite:///{(tmp_path / 'delete.sqlite').as_posix()}"
    )
    result = {
        "id": "abcdef012345",
        "filename": "sample.pdf",
        "fields": [{
            "id": "field-1",
            "key": "Number",
            "value": "A-1",
            "status": "auto",
            "confidence": 0.9,
            "source": {"page": 1, "bbox": [0.1, 0.1, 0.2, 0.2]},
        }],
        "symbols": [],
    }
    repository.save(result, TEST_USER["sub"], TEST_USER["email"])
    repository.enqueue_job(
        "delete-job",
        result["id"],
        TEST_USER["sub"],
        TEST_USER["email"],
        "reextract",
        {},
    )
    with pytest.raises(ValueError, match="queued or in progress"):
        repository.delete_owned(result["id"], TEST_USER["sub"])
    assert repository.load_owned(result["id"], TEST_USER["sub"]) == result

    claimed = repository.claim_job("delete-worker")
    repository.complete_job(claimed["job_id"], "delete-worker")
    before_delete_calls = []
    assert repository.delete_owned(
        result["id"],
        TEST_USER["sub"],
        before_delete=lambda: before_delete_calls.append(result["id"]),
    )
    assert before_delete_calls == [result["id"]]
    assert repository.load_owned(result["id"], TEST_USER["sub"]) is None
    assert repository.load_job("delete-job", TEST_USER["sub"]) is None
    with pytest.raises(FileNotFoundError):
        repository.save(
            result, TEST_USER["sub"], TEST_USER["email"], allow_create=False
        )


def test_image_upload_collects_properties_and_uses_image_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATA", tmp_path)
    repository = main.DocumentRepository(tmp_path, url="sqlite+pysqlite:///:memory:")
    monkeypatch.setattr(main, "repository", repository)
    monkeypatch.setenv("LLM_PROVIDER", "auto")
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    image_bytes = io.BytesIO()
    Image.new("RGB", (64, 32), color="white").save(image_bytes, format="PNG")
    uploaded = UploadFile(filename="scan.unknown-extension", file=io.BytesIO(image_bytes.getvalue()))

    response = main.upload(file=uploaded, provider="heuristic", user=TEST_USER)
    accepted, job = _process_accepted_job(response, repository)
    assert job["status"] == "completed"
    doc = repository.load_owned(accepted["document_id"], TEST_USER["sub"])

    assert doc["pages"][0]["width"] == 64
    assert doc["metadata"]["size_bytes"] > 0
    assert len(doc["metadata"]["sha256"]) == 64
    assert doc["metadata"]["image_properties"]["format"] == "PNG"
    assert doc["metadata"]["image_properties"]["width"] == 64
    assert doc["metadata"]["image_properties"]["height"] == 32
    assert doc["metadata"]["image_properties"]["mode"] == "RGB"
    assert doc["metadata"]["orientation"] == "Landscape"
    assert doc["metadata"]["creation_timestamp"] is None
    assert doc["metadata"]["gps_coordinates"] is None


def test_document_owner_is_required_and_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATA", tmp_path)
    doc_dir = tmp_path / "abcdef012345"
    doc_dir.mkdir()
    (doc_dir / "result.json").write_text(json.dumps({"id": "abcdef012345"}))
    (doc_dir / ".owner").write_text(TEST_USER["sub"])

    assert main._load_owned("abcdef012345", TEST_USER)[1]["id"] == "abcdef012345"
    with pytest.raises(HTTPException) as exc_info:
        main._load_owned("abcdef012345", {"sub": "another-google-user"})
    assert exc_info.value.status_code == 404

    (doc_dir / ".owner").unlink()
    with pytest.raises(HTTPException) as exc_info:
        main._load_owned("abcdef012345", TEST_USER)
    assert exc_info.value.status_code == 404


def test_legacy_page_asset_is_synced_to_s3_before_serving(tmp_path, monkeypatch):
    doc_id = "abcdef012345"
    doc_dir = tmp_path / doc_id
    doc_dir.mkdir()
    (doc_dir / ".owner").write_text(TEST_USER["sub"])
    (doc_dir / "result.json").write_text(json.dumps({
        "id": doc_id,
        "pages": [{"page": 1, "image": "page_1.png"}],
    }))
    (doc_dir / "page_1.png").write_bytes(b"local page")
    store = Mock()
    store.enabled = True
    store.read_bytes.side_effect = [None, b"uploaded page"]
    monkeypatch.setattr(main, "object_store", store)

    response = main.get_page_asset(doc_id, "page_1.png", TEST_USER)

    assert response.body == b"uploaded page"
    store.sync_directory.assert_called_once_with(doc_id, doc_dir, only_missing=True)
    assert store.read_bytes.call_count == 2


def test_document_api_rejects_requests_without_google_session(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("GOOGLE_CLIENT_ID", "client-id")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "client-secret")
    monkeypatch.setenv("GOOGLE_REDIRECT_URI", "http://localhost:3000/api/auth/callback")
    monkeypatch.setattr(main, "SESSION_SECRET", "s" * 48)

    with TestClient(main.app) as client:
        response = client.get("/api/documents/abcdef012345")
        history = client.get("/api/documents")

    assert response.status_code == 401
    assert history.status_code == 401


def test_document_api_fails_closed_when_google_auth_is_unconfigured(monkeypatch):
    from fastapi.testclient import TestClient

    for variable in ("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET", "GOOGLE_REDIRECT_URI"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(main, "SESSION_SECRET", "")

    with TestClient(main.app) as client:
        session = client.get("/api/auth/me")
        document = client.get("/api/documents/abcdef012345")
        history = client.get("/api/documents")

    assert session.json() == {"configured": False, "user": None}
    assert document.status_code == 503
    assert history.status_code == 503


def test_google_callback_session_can_only_read_owned_documents(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(main, "DATA", tmp_path)
    store = Mock()
    store.enabled = True
    store.read_bytes.return_value = b"private S3 page"
    monkeypatch.setattr(main, "object_store", store)
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "client-id")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "client-secret")
    monkeypatch.setenv("GOOGLE_REDIRECT_URI", "http://localhost:3000/api/auth/callback")
    monkeypatch.setattr(main, "SESSION_SECRET", "s" * 48)
    doc_dir = tmp_path / "abcdef012345"
    doc_dir.mkdir()
    (doc_dir / "page_1.png").write_bytes(b"page image")
    (doc_dir / "result.json").write_text(json.dumps({
        "id": "abcdef012345",
        "filename": "sample.pdf",
        "document_type": "Invoice",
        "metadata": {"page_count": 1},
        "pages": [{"page": 1, "image": "page_1.png"}],
    }))
    (doc_dir / ".owner").write_text(TEST_USER["sub"])
    monkeypatch.setattr(
        main.oauth.google,
        "authorize_access_token",
        AsyncMock(return_value={"userinfo": {
            "sub": TEST_USER["sub"],
            "email": TEST_USER["email"],
            "email_verified": True,
            "name": TEST_USER["name"],
        }}),
    )

    with TestClient(main.app) as client:
        callback = client.get(
            "/api/auth/callback?code=mock-code&state=mock-state",
            follow_redirects=False,
        )
        assert callback.status_code == 303
        assert client.get("/api/documents/abcdef012345").status_code == 200
        history = client.get("/api/documents")
        assert history.status_code == 200
        history_item = history.json()[0]
        assert {key: value for key, value in history_item.items() if key != "processed_at"} == {
            "id": "abcdef012345",
            "filename": "sample.pdf",
            "document_type": "Invoice",
            "page_count": 1,
        }
        assert history_item["processed_at"]
        page = client.get("/files/abcdef012345/page_1.png")
        assert page.status_code == 200
        assert page.content == b"private S3 page"
        store.read_bytes.assert_called_once_with("abcdef012345", "page_1.png")
        assert client.get("/files/abcdef012345/result.json").status_code == 404

        (doc_dir / ".owner").write_text("different-google-user")
        assert client.get("/api/documents/abcdef012345").status_code == 404
        assert client.get("/api/documents").json() == []


def test_postgres_repository_persists_users_documents_and_ownership(tmp_path, monkeypatch):
    repository = main.DocumentRepository(tmp_path, url="sqlite+pysqlite:///:memory:")
    result = {
        "id": "abcdef012345",
        "filename": "sample.pdf",
        "fields": [{
            "id": "field-1",
            "key": "Invoice Number",
            "value": "INV-1",
            "status": "auto",
            "confidence": 0.9,
            "source": {"page": 1, "bbox": [0.1, 0.1, 0.2, 0.2]},
        }],
        "symbols": [],
    }

    repository.save_user(TEST_USER["sub"], TEST_USER["email"])
    repository.save(result, TEST_USER["sub"], TEST_USER["email"])
    assert repository.load_owned(result["id"], TEST_USER["sub"]) == result
    assert repository.load_owned(result["id"], "another-google-user") is None
    assert repository.list_owned(TEST_USER["sub"])[0]["id"] == result["id"]
    assert repository.list_owned("another-google-user") == []
    with repository._session() as session:
        assert session.get(UserRecord, TEST_USER["sub"]).email == TEST_USER["email"]
        assert session.get(DocumentOwnerRecord, result["id"]).google_subject == TEST_USER["sub"]

    updated = {**result, "fields": [{**result["fields"][0], "value": "INV-2"}]}
    repository.save(updated, TEST_USER["sub"], TEST_USER["email"])
    assert repository.load_owned(result["id"], TEST_USER["sub"]) == updated
    with pytest.raises(PermissionError):
        repository.save(updated, "another-google-user", "another@example.com")

    monkeypatch.setattr(main, "repository", repository)
    doc_dir = tmp_path / "fedcba543210"
    doc_dir.mkdir()
    (doc_dir / ".owner").write_text(TEST_USER["sub"])
    (doc_dir / "result.json").write_text(json.dumps({
        **result,
        "id": "fedcba543210",
    }))
    _, migrated = main._load_owned("fedcba543210", TEST_USER)
    assert migrated["id"] == "fedcba543210"
    assert repository.load_owned("fedcba543210", TEST_USER["sub"]) == migrated
    assert {
        item["id"] for item in repository.list_owned(TEST_USER["sub"])
    } == {"abcdef012345", "fedcba543210"}


def test_postgres_job_queue_persists_claims_and_recovers_expired_leases(tmp_path):
    repository = main.DocumentRepository(tmp_path, url="sqlite+pysqlite:///:memory:")
    accepted = repository.enqueue_job(
        "job-1",
        "abcdef012345",
        TEST_USER["sub"],
        TEST_USER["email"],
        "upload",
        {"filename": "sample.pdf"},
    )
    assert accepted["status"] == "queued"
    assert repository.load_job("job-1", "another-user") is None

    first_claim = repository.claim_job("worker-1")
    assert first_claim["status"] == "processing"
    assert first_claim["attempts"] == 1
    assert repository.heartbeat_job("job-1", "worker-1")

    recovered_claim = repository.claim_job("worker-2", lease_seconds=-1)
    assert recovered_claim["worker_id"] == "worker-2"
    assert recovered_claim["attempts"] == 2
    assert not repository.heartbeat_job("job-1", "worker-1")
    repository.complete_job("job-1", "worker-2")

    completed = repository.load_job("job-1", TEST_USER["sub"])
    assert completed["status"] == "completed"
    assert completed["error"] is None


def test_enqueue_job_flushes_new_owner_before_job(tmp_path, monkeypatch):
    from sqlalchemy import event

    original_create_engine = persistence.create_engine

    def create_sqlite_engine(*args, **kwargs):
        engine = original_create_engine(*args, **kwargs)

        @event.listens_for(engine, "connect")
        def enable_foreign_keys(connection, _):
            cursor = connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        return engine

    monkeypatch.setattr(persistence, "create_engine", create_sqlite_engine)
    repository = main.DocumentRepository(tmp_path, url="sqlite+pysqlite:///:memory:")
    accepted = repository.enqueue_job(
        "job-new-owner",
        "abcdef012345",
        "new-google-user",
        "new@example.com",
        "upload",
        {"filename": "sample.pdf"},
    )

    assert accepted["status"] == "queued"
    assert repository.load_job("job-new-owner", "new-google-user") is not None


def test_processing_job_api_is_scoped_to_the_signed_in_owner(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    database_path = (tmp_path / "jobs.sqlite").as_posix()
    repository = main.DocumentRepository(
        tmp_path, url=f"sqlite+pysqlite:///{database_path}"
    )
    monkeypatch.setattr(main, "repository", repository)
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "client-id")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "client-secret")
    monkeypatch.setenv("GOOGLE_REDIRECT_URI", "http://localhost:3000/api/auth/callback")
    monkeypatch.setattr(main, "SESSION_SECRET", "s" * 48)
    owner_job = repository.enqueue_job(
        "job-1",
        "abcdef012345",
        TEST_USER["sub"],
        TEST_USER["email"],
        "upload",
        {"instructions": "private job payload"},
    )
    other_user = {"sub": "other-user", "email": "other@example.com"}
    monkeypatch.setattr(
        main.oauth.google,
        "authorize_access_token",
        AsyncMock(side_effect=[
            {"userinfo": {**TEST_USER, "email_verified": True}},
            {"userinfo": {**other_user, "email_verified": True}},
        ]),
    )

    with TestClient(main.app) as client:
        first_login = client.get(
            "/api/auth/callback?code=owner&state=state",
            follow_redirects=False,
        )
        assert first_login.status_code == 303
        response = client.get(f"/api/jobs/{owner_job['job_id']}")
        assert response.status_code == 200
        assert response.json() == {
            "job_id": owner_job["job_id"],
            "document_id": "abcdef012345",
            "job_type": "upload",
            "status": "queued",
            "error": None,
        }
        assert "payload" not in response.json()

        second_login = client.get(
            "/api/auth/callback?code=other&state=state",
            follow_redirects=False,
        )
        assert second_login.status_code == 303
        assert client.get(f"/api/jobs/{owner_job['job_id']}").status_code == 404
