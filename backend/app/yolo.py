from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any


def run_pid_yolo(source: Path) -> dict[str, Any]:
    checkpoint_value = os.getenv("PID_MODEL_CHECKPOINT", "").strip()
    python_value = os.getenv("PID_PYTHON", "").strip()
    if not checkpoint_value or not python_value:
        return {
            "status": "unavailable",
            "detections": [],
            "message": "PID_MODEL_CHECKPOINT and PID_PYTHON must be configured.",
        }

    checkpoint = Path(checkpoint_value).expanduser()
    python_executable = Path(python_value).expanduser()
    if not checkpoint.is_file():
        return {
            "status": "unavailable",
            "detections": [],
            "message": "The configured P&ID model checkpoint is not available.",
        }
    if not python_executable.is_file():
        return {
            "status": "unavailable",
            "detections": [],
            "message": "The configured P&ID model environment is not available.",
        }
    if not source.is_file():
        return {
            "status": "failed",
            "detections": [],
            "message": "A rendered page image is not available to the P&ID detector.",
        }

    confidence = os.getenv("PID_MODEL_CONFIDENCE", "0.25").strip()
    try:
        confidence_value = float(confidence)
    except ValueError:
        return {
            "status": "failed",
            "detections": [],
            "message": "PID_MODEL_CONFIDENCE must be a number from 0 to 1.",
        }
    if not 0 <= confidence_value <= 1:
        return {
            "status": "failed",
            "detections": [],
            "message": "PID_MODEL_CONFIDENCE must be a number from 0 to 1.",
        }

    script = Path(__file__).with_name("yolo_inference.py")
    try:
        completed = subprocess.run(
            [
                str(python_executable),
                str(script),
                "--checkpoint",
                str(checkpoint),
                "--source",
                str(source),
                "--confidence",
                str(confidence_value),
            ],
            cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return {
            "status": "failed",
            "detections": [],
            "message": f"The P&ID detector could not start or timed out: {error}",
        }

    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        return {
            "status": "failed",
            "detections": [],
            "message": detail[-500:] or "The P&ID detector process failed.",
        }

    output_lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    try:
        output = json.loads(output_lines[-1]) if output_lines else None
    except json.JSONDecodeError:
        output = None
    if not isinstance(output, dict) or output.get("status") != "completed":
        return {
            "status": "failed",
            "detections": [],
            "message": "The P&ID detector returned an invalid result.",
        }

    raw_detections = output.get("detections")
    if not isinstance(raw_detections, list):
        return {
            "status": "failed",
            "detections": [],
            "message": "The P&ID detector result did not contain a detections list.",
        }

    detections = []
    for detection in raw_detections:
        if not isinstance(detection, dict):
            return {
                "status": "failed",
                "detections": [],
                "message": "The P&ID detector returned a malformed detection.",
            }
        label = str(detection.get("label") or "").strip()
        bbox = detection.get("bbox")
        try:
            detection_confidence = float(detection.get("confidence"))
            bbox_values = [float(value) for value in bbox]
        except (TypeError, ValueError):
            return {
                "status": "failed",
                "detections": [],
                "message": "The P&ID detector returned invalid confidence or coordinates.",
            }
        if (
            not label
            or len(bbox_values) != 4
            or not 0 <= detection_confidence <= 1
            or any(not 0 <= value <= 1 for value in bbox_values)
            or bbox_values[2] <= bbox_values[0]
            or bbox_values[3] <= bbox_values[1]
        ):
            return {
                "status": "failed",
                "detections": [],
                "message": "The P&ID detector returned an invalid label or bounding box.",
            }
        detections.append({
            "label": label,
            "confidence": detection_confidence,
            "bbox": bbox_values,
        })

    return {"status": "completed", "detections": detections, "message": None}
