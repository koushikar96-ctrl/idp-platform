import json
import logging
import mimetypes
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Annotated

from authlib.integrations.starlette_client import OAuth
from authlib.integrations.base_client.errors import OAuthError
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError
from starlette.middleware.sessions import SessionMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .llm import list_providers, normalize_extraction_mode
from .pipeline import (
    MAX_IMAGE_FRAMES,
    SUPPORTED_EXTENSIONS,
    has_libreoffice,
    has_ocr,
    inspect_page_count,
)
from .profiles import list_document_profiles, normalize_document_profile
from .persistence import DocumentRepository
from .object_store import ObjectStore
from .limits import (
    MAX_DOCUMENT_PAGES,
    MAX_DOCUMENT_PIXELS,
    MAX_IMAGE_PIXELS,
    MAX_UPLOAD_BYTES,
)

DATA = Path("data")
DATA.mkdir(exist_ok=True)
repository = DocumentRepository(DATA)
object_store = ObjectStore()
app = FastAPI(title="Enterprise IDP")
FRONTEND_ORIGINS = {
    origin.strip().rstrip("/")
    for origin in os.getenv(
        "FRONTEND_ORIGINS", "http://localhost:3000,http://localhost:5173"
    ).split(",")
    if origin.strip()
}
SESSION_SECRET = os.getenv("SESSION_SECRET", "")
SESSION_HTTPS_ONLY = os.getenv("SESSION_HTTPS_ONLY", "").strip().lower() in {
    "1", "true", "yes", "on",
}
app.add_middleware(
    SessionMiddleware,
    secret_key=SESSION_SECRET or "authentication-not-configured",
    session_cookie="idp_session",
    max_age=8 * 60 * 60,
    same_site="lax",
    https_only=SESSION_HTTPS_ONLY,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted(FRONTEND_ORIGINS),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type"],
)
oauth = OAuth()
oauth.register(
    name="google",
    client_id=os.getenv("GOOGLE_CLIENT_ID", ""),
    client_secret=os.getenv("GOOGLE_CLIENT_SECRET", ""),
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs={"scope": "openid email profile"},
)
ID = re.compile(r"[a-f0-9]{12}")
STAGED_UPLOAD_ID = re.compile(r"[a-f0-9]{32}")
STAGED_UPLOAD_TTL_SECONDS = 12 * 60 * 60
logger = logging.getLogger(__name__)


class UploadRequestLimitMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or scope.get("path") not in {"/api/documents", "/api/documents/inspect"}
        ):
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        content_length = headers.get(b"content-length")
        request_limit = MAX_UPLOAD_BYTES + 1024 * 1024
        if content_length:
            try:
                request_size = int(content_length)
            except ValueError:
                response = JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)
                await response(scope, receive, send)
                return
            if request_size > request_limit:
                response = JSONResponse(
                    {"detail": f"Upload request exceeds the {MAX_UPLOAD_BYTES}-byte limit"},
                    status_code=413,
                )
                await response(scope, receive, send)
                return

        received_bytes = 0
        response_started = False

        async def limited_receive() -> Message:
            nonlocal received_bytes
            message = await receive()
            if message["type"] == "http.request":
                received_bytes += len(message.get("body", b""))
                if received_bytes > request_limit:
                    raise UploadRequestTooLarge
            return message

        async def track_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, track_send)
        except UploadRequestTooLarge:
            if response_started:
                raise
            response = JSONResponse(
                {"detail": f"Upload request exceeds the {MAX_UPLOAD_BYTES}-byte limit"},
                status_code=413,
            )
            await response(scope, receive, send)


class UploadRequestTooLarge(Exception):
    pass


app.add_middleware(UploadRequestLimitMiddleware)


def _log_queue_error(operation: str, error: SQLAlchemyError) -> None:
    original = getattr(error, "orig", error)
    diagnostic = getattr(original, "diag", None)
    logger.error(
        "Could not queue document %s (driver=%s, SQLSTATE=%s, constraint=%s)",
        operation,
        type(original).__name__,
        getattr(original, "sqlstate", None),
        getattr(diagnostic, "constraint_name", None),
    )


def _auth_configured() -> bool:
    return bool(
        os.getenv("GOOGLE_CLIENT_ID", "").strip()
        and os.getenv("GOOGLE_CLIENT_SECRET", "").strip()
        and os.getenv("GOOGLE_REDIRECT_URI", "").strip()
        and len(SESSION_SECRET) >= 32
    )


def _current_user(request: Request) -> dict[str, str]:
    if not _auth_configured():
        raise HTTPException(503, "Google authentication is not configured")
    user = request.session.get("user")
    if (
        not isinstance(user, dict)
        or not isinstance(user.get("sub"), str)
        or not isinstance(user.get("email"), str)
    ):
        raise HTTPException(401, "Sign in with Google to continue")
    origin = request.headers.get("origin")
    if request.method in {"POST", "PUT", "DELETE"} and origin:
        if origin.rstrip("/") not in FRONTEND_ORIGINS:
            raise HTTPException(403, "Request origin is not allowed")
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "Cross-site requests are not allowed")
    return user


def _load_owned(doc_id: str, user: dict[str, str]):
    if not ID.fullmatch(doc_id):
        raise HTTPException(404, "Document not found") from None
    p = DATA / doc_id / "result.json"
    doc = repository.load_owned(doc_id, user["sub"])
    if doc is not None:
        return p, doc

    if repository.enabled and p.is_file():
        owner_path = DATA / doc_id / ".owner"
        try:
            owner = owner_path.read_text().strip()
        except OSError:
            raise HTTPException(404, "Document not found") from None
        if owner == user["sub"]:
            doc = json.loads(p.read_text())
            try:
                repository.save(doc, user["sub"], user["email"])
            except PermissionError:
                raise HTTPException(404, "Document not found") from None
            return p, doc

    raise HTTPException(404, "Document not found")


def _save_document(
    result: dict, user: dict[str, str], *, allow_create: bool = True
) -> None:
    repository.save(
        result, user["sub"], user["email"], allow_create=allow_create
    )
    if repository.enabled:
        target = DATA / result["id"] / "result.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result))


@app.get("/api/auth/me")
def get_current_session(request: Request):
    user = request.session.get("user") if _auth_configured() else None
    return {"configured": _auth_configured(), "user": user}


@app.get("/api/auth/login")
async def login(request: Request):
    if not _auth_configured():
        raise HTTPException(503, "Set Google OAuth credentials and SESSION_SECRET first")
    request.session.clear()
    return await oauth.google.authorize_redirect(
        request, os.environ["GOOGLE_REDIRECT_URI"].strip()
    )


@app.get("/api/auth/callback")
async def auth_callback(request: Request):
    if not _auth_configured():
        raise HTTPException(503, "Google authentication is not configured")
    try:
        token = await oauth.google.authorize_access_token(request)
    except OAuthError as exc:
        raise HTTPException(400, f"Google sign-in failed: {exc.error}") from exc
    userinfo = token.get("userinfo")
    if not isinstance(userinfo, dict):
        raise HTTPException(401, "Google did not return a verified identity")
    subject = userinfo.get("sub")
    email = userinfo.get("email")
    email_verified = userinfo.get("email_verified")
    if (
        not isinstance(subject, str)
        or not subject
        or not isinstance(email, str)
        or email_verified not in (True, "true")
    ):
        raise HTTPException(401, "A verified Google email is required")
    repository.save_user(subject, email)
    request.session.clear()
    request.session["user"] = {
        "sub": subject,
        "email": email,
    }
    return RedirectResponse("/", status_code=303)


@app.post("/api/auth/logout")
def logout(request: Request):
    origin = request.headers.get("origin")
    if origin and origin.rstrip("/") not in FRONTEND_ORIGINS:
        raise HTTPException(403, "Request origin is not allowed")
    request.session.clear()
    return {"ok": True}


def _parse_schema_fields(raw: str | list[str] | None) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    text = raw.strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            arr = json.loads(text)
            if isinstance(arr, list):
                return [str(x).strip() for x in arr if str(x).strip()]
        except json.JSONDecodeError:
            pass
    return [part.strip() for part in re.split(r"[,;\n]+", text) if part.strip()]


@app.get("/api/providers")
def get_providers():
    return {
        "providers": list_providers(),
        "ocr": has_ocr(),
        "libreoffice": has_libreoffice(),
        "supported_extensions": SUPPORTED_EXTENSIONS,
        "document_profiles": list_document_profiles(),
        "limits": {
            "max_upload_bytes": MAX_UPLOAD_BYTES,
            "max_document_pages": MAX_DOCUMENT_PAGES,
            "max_image_pixels": MAX_IMAGE_PIXELS,
            "max_document_pixels": MAX_DOCUMENT_PIXELS,
            "max_image_frames": MAX_IMAGE_FRAMES,
        },
    }


@app.post("/api/documents")
def upload(
    file: Annotated[UploadFile, File(...)],
    user: Annotated[dict[str, str], Depends(_current_user)],
    provider: Annotated[str, Form()] = "auto",
    model: Annotated[str, Form()] = "",
    schema_fields: Annotated[str, Form()] = "",
    instructions: Annotated[str, Form()] = "",
    vision: Annotated[bool, Form()] = True,
    document_profile: Annotated[str, Form()] = "auto",
    extraction_mode: Annotated[str, Form()] = "fast",
):
    name = Path(file.filename or "").name
    if not name:
        raise HTTPException(400, "Missing file name")
    if not repository.enabled:
        raise HTTPException(503, "PostgreSQL is required for background document processing")
    doc_id = uuid.uuid4().hex[:12]
    d = DATA / doc_id
    d.mkdir()
    src = d / name
    try:
        (d / ".owner").write_text(user["sub"])
        total_bytes = 0
        with src.open("wb") as target:
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        413,
                        f"Uploaded file exceeds the {MAX_UPLOAD_BYTES}-byte limit",
                    )
                target.write(chunk)

        normalized_profile = normalize_document_profile(document_profile)
        normalized_mode = normalize_extraction_mode(extraction_mode)
        job = repository.enqueue_job(
            str(uuid.uuid4()),
            doc_id,
            user["sub"],
            user["email"],
            "upload",
            {
                "filename": name,
                "provider": (provider or "auto").strip().lower(),
                "model": model or None,
                "schema_fields": _parse_schema_fields(schema_fields),
                "instructions": instructions or None,
                "vision": vision,
                "document_profile": normalized_profile,
                "extraction_mode": normalized_mode,
            },
        )
    except HTTPException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    except ValueError as e:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, str(e)) from e
    except SQLAlchemyError as e:
        shutil.rmtree(d, ignore_errors=True)
        _log_queue_error("processing", e)
        raise HTTPException(503, "Could not queue document processing") from e
    except OSError as e:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(500, "Could not store the uploaded document") from e
    return JSONResponse(
        {
            "job_id": job["job_id"],
            "document_id": doc_id,
            "status": job["status"],
        },
        status_code=202,
    )


def _staged_upload_root() -> Path:
    return DATA / ".staged-uploads"


def _cleanup_expired_staged_uploads() -> None:
    root = _staged_upload_root()
    if not root.is_dir():
        return
    now = time.time()
    for directory in root.iterdir():
        if not directory.is_dir():
            continue
        metadata_path = directory / "inspection.json"
        try:
            metadata = json.loads(metadata_path.read_text())
            created_at = float(metadata["created_at"])
        except (OSError, ValueError, KeyError, TypeError):
            created_at = directory.stat().st_mtime
        if now - created_at > STAGED_UPLOAD_TTL_SECONDS:
            shutil.rmtree(directory, ignore_errors=True)


def _load_staged_upload(inspection_id: str, user: dict[str, str]):
    if not STAGED_UPLOAD_ID.fullmatch(inspection_id):
        raise HTTPException(404, "Upload inspection not found")
    directory = _staged_upload_root() / inspection_id
    metadata_path = directory / "inspection.json"
    try:
        metadata = json.loads(metadata_path.read_text())
    except (OSError, ValueError):
        raise HTTPException(404, "Upload inspection not found") from None
    filename = metadata.get("filename")
    if (
        metadata.get("owner") != user["sub"]
        or not isinstance(filename, str)
        or not filename
        or Path(filename).name != filename
    ):
        raise HTTPException(404, "Upload inspection not found")
    return directory, metadata


@app.post("/api/documents/inspect")
def inspect_upload(
    file: Annotated[UploadFile, File(...)],
    user: Annotated[dict[str, str], Depends(_current_user)],
):
    name = Path(file.filename or "").name
    if not name:
        raise HTTPException(400, "Missing file name")
    if not repository.enabled:
        raise HTTPException(503, "PostgreSQL is required for background document processing")

    _cleanup_expired_staged_uploads()
    inspection_id = uuid.uuid4().hex
    directory = _staged_upload_root() / inspection_id
    directory.mkdir(parents=True)
    source = directory / name
    try:
        total_bytes = 0
        with source.open("wb") as target:
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        413,
                        f"Uploaded file exceeds the {MAX_UPLOAD_BYTES}-byte limit",
                    )
                target.write(chunk)
        page_count = inspect_page_count(source, directory)
        metadata = {
            "owner": user["sub"],
            "filename": name,
            "page_count": page_count,
            "created_at": time.time(),
        }
        (directory / "inspection.json").write_text(json.dumps(metadata))
    except HTTPException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    except ValueError as exc:
        shutil.rmtree(directory, ignore_errors=True)
        raise HTTPException(400, str(exc)) from exc
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise

    return {
        "inspection_id": inspection_id,
        "filename": name,
        "page_count": page_count,
    }


class ProcessInspectionRequest(BaseModel):
    provider: str = "auto"
    model: str | None = None
    schema_fields: str | list[str] | None = None
    instructions: str | None = None
    vision: bool = True
    document_profile: str = "auto"
    extraction_mode: str = "fast"
    selected_pages: list[int] | None = None


@app.post("/api/documents/inspect/{inspection_id}/process")
def process_inspected_upload(
    inspection_id: str,
    body: ProcessInspectionRequest,
    user: Annotated[dict[str, str], Depends(_current_user)],
):
    _cleanup_expired_staged_uploads()
    if not repository.enabled:
        raise HTTPException(503, "PostgreSQL is required for background document processing")
    staged_directory, metadata = _load_staged_upload(inspection_id, user)
    page_count = metadata["page_count"]
    selected_pages = body.selected_pages
    if selected_pages is not None:
        selected_pages = sorted(set(selected_pages))
        if not selected_pages or any(
            page < 1 or page > page_count for page in selected_pages
        ):
            raise HTTPException(
                400,
                f"Selected pages must be between 1 and {page_count}.",
            )
    try:
        document_profile = normalize_document_profile(body.document_profile)
        extraction_mode = normalize_extraction_mode(body.extraction_mode)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    name = metadata["filename"]
    staged_source = staged_directory / name
    if not staged_source.is_file():
        raise HTTPException(404, "Staged document is no longer available")

    document_id = uuid.uuid4().hex[:12]
    directory = DATA / document_id
    destination = directory / name
    directory.mkdir()
    try:
        (directory / ".owner").write_text(user["sub"])
        shutil.move(str(staged_source), str(destination))
    except OSError as exc:
        shutil.rmtree(directory, ignore_errors=True)
        raise HTTPException(500, "Could not prepare the uploaded document") from exc

    try:
        job = repository.enqueue_job(
            str(uuid.uuid4()),
            document_id,
            user["sub"],
            user["email"],
            "upload",
            {
                "filename": name,
                "provider": (body.provider or "auto").strip().lower(),
                "model": body.model,
                "schema_fields": _parse_schema_fields(body.schema_fields),
                "instructions": body.instructions,
                "vision": body.vision,
                "document_profile": document_profile,
                "extraction_mode": extraction_mode,
                "selected_pages": selected_pages,
                "page_count": page_count,
            },
        )
    except ValueError as exc:
        shutil.move(str(destination), str(staged_source))
        shutil.rmtree(directory, ignore_errors=True)
        raise HTTPException(400, str(exc)) from exc
    except SQLAlchemyError as exc:
        shutil.move(str(destination), str(staged_source))
        shutil.rmtree(directory, ignore_errors=True)
        _log_queue_error("processing", exc)
        raise HTTPException(503, "Could not queue document processing") from exc
    except Exception:
        if destination.exists() and not staged_source.exists():
            shutil.move(str(destination), str(staged_source))
        shutil.rmtree(directory, ignore_errors=True)
        raise

    shutil.rmtree(staged_directory, ignore_errors=True)
    return JSONResponse(
        {
            "job_id": job["job_id"],
            "document_id": document_id,
            "status": job["status"],
        },
        status_code=202,
    )


@app.delete("/api/documents/inspect/{inspection_id}")
def cancel_inspected_upload(
    inspection_id: str,
    user: Annotated[dict[str, str], Depends(_current_user)],
):
    directory, _ = _load_staged_upload(inspection_id, user)
    try:
        shutil.rmtree(directory)
    except OSError as exc:
        logger.exception("Could not remove staged upload inspection %s", inspection_id)
        raise HTTPException(500, "Could not discard the staged upload") from exc
    return {"ok": True}


@app.get("/api/documents")
def list_documents(
    user: Annotated[dict[str, str], Depends(_current_user)],
):
    return repository.list_owned(user["sub"])


@app.get("/api/documents/{doc_id}")
def get_document(
    doc_id: str, user: Annotated[dict[str, str], Depends(_current_user)]
):
    return _load_owned(doc_id, user)[1]


@app.delete("/api/documents/{doc_id}")
def delete_document(
    doc_id: str,
    user: Annotated[dict[str, str], Depends(_current_user)],
):
    if not ID.fullmatch(doc_id):
        raise HTTPException(404, "Document not found") from None
    _load_owned(doc_id, user)
    try:
        deleted = repository.delete_owned(
            doc_id,
            user["sub"],
            before_delete=lambda: object_store.delete_directory(doc_id),
        )
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    if not deleted:
        raise HTTPException(404, "Document not found")

    directory = DATA / doc_id
    if directory.exists():
        try:
            shutil.rmtree(directory)
        except OSError as exc:
            logger.exception("Could not remove local files for document %s", doc_id)
            raise HTTPException(
                500,
                "Document records were deleted, but local file cleanup failed; contact an administrator",
            ) from exc
    return {"ok": True}


@app.get("/api/jobs/{job_id}")
def get_processing_job(
    job_id: str,
    user: Annotated[dict[str, str], Depends(_current_user)],
):
    job = repository.load_job(job_id, user["sub"])
    if job is None:
        raise HTTPException(404, "Processing job not found")
    return {
        "job_id": job["job_id"],
        "document_id": job["document_id"],
        "job_type": job["job_type"],
        "status": job["status"],
        "error": job["error"],
    }


class ExtractRequest(BaseModel):
    provider: str = "auto"
    model: str | None = None
    schema_fields: list[str] | str | None = None
    instructions: str | None = None
    vision: bool = True
    document_profile: str | None = None
    extraction_mode: str = "fast"


@app.post("/api/documents/{doc_id}/extract")
def reextract_document(
    doc_id: str,
    body: ExtractRequest,
    user: Annotated[dict[str, str], Depends(_current_user)],
):
    _, doc = _load_owned(doc_id, user)
    try:
        document_profile = normalize_document_profile(
            body.document_profile
            or doc.get("requested_document_profile")
            or doc.get("document_profile")
        )
        extraction_mode = normalize_extraction_mode(body.extraction_mode)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    try:
        job = repository.enqueue_job(
            str(uuid.uuid4()),
            doc_id,
            user["sub"],
            user["email"],
            "reextract",
            {
                "provider": (body.provider or "auto").strip().lower(),
                "model": body.model,
                "schema_fields": _parse_schema_fields(body.schema_fields),
                "instructions": body.instructions,
                "vision": body.vision,
                "document_profile": document_profile,
                "extraction_mode": extraction_mode,
            },
        )
    except ValueError as e:
        raise HTTPException(404, str(e)) from e
    except SQLAlchemyError as e:
        _log_queue_error("re-extraction", e)
        raise HTTPException(503, "Could not queue document re-extraction") from e
    return JSONResponse(
        {
            "job_id": job["job_id"],
            "document_id": doc_id,
            "status": job["status"],
        },
        status_code=202,
    )


class Correction(BaseModel):
    value: str


@app.put("/api/documents/{doc_id}/fields/{field_id}")
def correct_field(
    doc_id: str,
    field_id: str,
    body: Correction,
    user: Annotated[dict[str, str], Depends(_current_user)],
):
    _, doc = _load_owned(doc_id, user)
    for f in doc["fields"]:
        if f["id"] == field_id:
            f["value"], f["status"] = body.value, "corrected"
            try:
                _save_document(doc, user, allow_create=False)
            except FileNotFoundError as e:
                raise HTTPException(404, "Document not found") from e
            return f
    raise HTTPException(404, "Field not found")


@app.get("/files/{doc_id}/{asset_name}")
def get_page_asset(
    doc_id: str,
    asset_name: str,
    user: Annotated[dict[str, str], Depends(_current_user)],
):
    _, doc = _load_owned(doc_id, user)
    allowed_assets = {Path(page["image"]).name for page in doc.get("pages", [])}
    if asset_name not in allowed_assets:
        raise HTTPException(404, "Document asset not found")
    asset = DATA / doc_id / asset_name
    if object_store.enabled:
        contents = object_store.read_bytes(doc_id, asset_name)
        if contents is None and asset.is_file():
            object_store.sync_directory(doc_id, asset.parent, only_missing=True)
            contents = object_store.read_bytes(doc_id, asset_name)
        if contents is None:
            raise HTTPException(404, "Document asset not found")
        return Response(
            contents,
            media_type=mimetypes.guess_type(asset_name)[0] or "application/octet-stream",
        )
    if not asset.is_file():
        raise HTTPException(404, "Document asset not found")
    return FileResponse(asset)


@app.get("/api/health")
def health():
    return {"ok": True}
