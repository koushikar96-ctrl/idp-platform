"""PostgreSQL-backed document processing worker."""
from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
import uuid

from botocore.exceptions import BotoCoreError
from sqlalchemy.exc import SQLAlchemyError

from . import main as api
from .llm import normalize_extraction_mode
from .pipeline import collect_metadata, extract_fields, normalize, process
from .profiles import normalize_document_profile

logger = logging.getLogger(__name__)
LEASE_SECONDS = 120
HEARTBEAT_SECONDS = 20


def _process_upload(job: dict) -> None:
    document_id = job["document_id"]
    payload = job["payload"]
    directory = api.DATA / document_id
    source = directory / payload["filename"]
    if not source.is_file():
        raise FileNotFoundError("Uploaded source document is missing")

    provider = payload["provider"]
    extraction_mode = normalize_extraction_mode(
        payload.get("extraction_mode", "deep")
    )
    result = process(
        source,
        directory,
        document_id,
        provider=provider,
        model=payload["model"],
        schema_fields=payload["schema_fields"],
        instructions=payload["instructions"],
        vision=payload["vision"],
        strict=provider not in ("", "auto", "heuristic"),
        document_profile=payload["document_profile"],
        extraction_mode=extraction_mode,
        selected_pages=payload.get("selected_pages"),
        original_page_count=payload.get("page_count"),
    )
    api.object_store.sync_directory(document_id, directory)
    api._save_document(result, {
        "sub": job["owner_google_subject"],
        "email": job["owner_email"],
    })


def _process_reextract(job: dict) -> None:
    document_id = job["document_id"]
    owner = job["owner_google_subject"]
    payload = job["payload"]
    document = api.repository.load_owned(document_id, owner)
    if document is None:
        raise RuntimeError("Document is no longer available to its owner")

    directory = api.DATA / document_id
    api.object_store.hydrate_directory(document_id, directory)
    extraction_mode = normalize_extraction_mode(
        payload.get("extraction_mode", "deep")
    )
    ocr_extraction_mode = document.get("ocr_extraction_mode", "legacy")
    ocr_was_regenerated = False
    words_path = directory / "words.json"
    if words_path.exists() and not (
        extraction_mode == "deep"
        and document.get("ocr_extraction_mode") != "deep"
    ):
        words = json.loads(words_path.read_text())
        pages = [
            {
                key: page[key]
                for key in ("page", "image", "width", "height", "ocr_warning")
                if key in page
            }
            for page in document.get("pages", [])
        ]
        if not isinstance(words, list):
            raise ValueError("Cached OCR words must be a JSON list")
        if not words:
            source = directory / document["filename"]
            if source.is_file():
                pages, words = normalize(
                    source, directory, extraction_mode=extraction_mode
                )
                words_path.write_text(json.dumps(words))
                ocr_extraction_mode = extraction_mode
                ocr_was_regenerated = True
    elif words_path.exists():
        source = directory / document["filename"]
        if source.is_file():
            pages, words = normalize(
                source, directory, extraction_mode=extraction_mode
            )
            words_path.write_text(json.dumps(words))
            ocr_extraction_mode = extraction_mode
            ocr_was_regenerated = True
        else:
            words = json.loads(words_path.read_text())
            pages = [
                {
                    key: page[key]
                    for key in ("page", "image", "width", "height", "ocr_warning")
                    if key in page
                }
                for page in document.get("pages", [])
            ]
            if not isinstance(words, list):
                raise ValueError("Cached OCR words must be a JSON list")
    else:
        source = directory / document["filename"]
        if not source.is_file():
            raise FileNotFoundError("Original source document missing for re-extraction")
        pages, words = normalize(
            source, directory, extraction_mode=extraction_mode
        )
        words_path.write_text(json.dumps(words))
        ocr_extraction_mode = extraction_mode
        ocr_was_regenerated = True

    metadata = document.get("metadata")
    if not metadata:
        source = directory / document["filename"]
        if source.is_file():
            metadata = collect_metadata(source, pages)

    provider = payload["provider"]
    updated = extract_fields(
        pages=pages,
        words=words,
        out=directory,
        doc_id=document_id,
        filename=document["filename"],
        provider=provider,
        model=payload["model"],
        schema_fields=payload["schema_fields"],
        instructions=payload["instructions"],
        vision=payload["vision"],
        strict=provider not in ("", "auto", "heuristic"),
        metadata=metadata,
        document_profile=normalize_document_profile(payload["document_profile"]),
        extraction_mode=extraction_mode,
        ocr_extraction_mode=ocr_extraction_mode,
    )
    api.object_store.sync_directory(
        document_id,
        directory,
        only_missing=True,
        overwrite_paths={"words.json"} if ocr_was_regenerated else None,
    )
    api._save_document(
        updated,
        {"sub": owner, "email": job["owner_email"]},
        allow_create=False,
    )


def _execute(job: dict) -> None:
    if job["job_type"] == "upload":
        _process_upload(job)
    elif job["job_type"] == "reextract":
        _process_reextract(job)
    else:
        raise ValueError(f"Unknown processing job type: {job['job_type']}")


def _cleanup_failed_upload(job: dict) -> None:
    document_id = job["document_id"]
    try:
        if api.repository.load_owned(document_id, job["owner_google_subject"]) is not None:
            return
    except SQLAlchemyError:
        logger.exception("Could not check whether failed upload %s was saved", document_id)
        return

    try:
        api.object_store.delete_directory(document_id)
        directory = api.DATA / document_id
        if directory.exists():
            shutil.rmtree(directory)
    except (BotoCoreError, OSError, RuntimeError):
        logger.exception("Could not remove failed upload data for document %s", document_id)


def process_claimed_job(job: dict, worker_id: str) -> None:
    stop_heartbeat = threading.Event()

    def heartbeat() -> None:
        while not stop_heartbeat.wait(HEARTBEAT_SECONDS):
            try:
                if not api.repository.heartbeat_job(job["job_id"], worker_id):
                    logger.warning("Lost processing lease for job %s", job["job_id"])
                    return
            except Exception:
                logger.exception("Could not renew processing lease for job %s", job["job_id"])
                return

    heartbeat_thread = threading.Thread(target=heartbeat, daemon=True)
    heartbeat_thread.start()
    try:
        _execute(job)
    except Exception as exc:
        stop_heartbeat.set()
        heartbeat_thread.join()
        logger.exception("Document processing job %s failed", job["job_id"])
        if job["job_type"] == "upload":
            _cleanup_failed_upload(job)
        api.repository.fail_job(
            job["job_id"], worker_id, str(exc) or exc.__class__.__name__
        )
    else:
        stop_heartbeat.set()
        heartbeat_thread.join()
        api.repository.complete_job(job["job_id"], worker_id)


def run_worker() -> None:
    if not api.repository.enabled:
        raise RuntimeError("Set DATABASE_URL before starting the document worker.")
    worker_id = str(uuid.uuid4())
    poll_seconds = max(0.1, float(os.getenv("JOB_POLL_SECONDS", "1")))
    logger.info("Document worker %s started", worker_id)
    while True:
        try:
            job = api.repository.claim_job(worker_id, lease_seconds=LEASE_SECONDS)
        except Exception:
            logger.exception("Could not claim a document processing job")
            time.sleep(poll_seconds)
            continue
        if job is None:
            time.sleep(poll_seconds)
            continue
        try:
            process_claimed_job(job, worker_id)
        except Exception:
            logger.exception("Could not update processing job status")


if __name__ == "__main__":
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
    run_worker()
