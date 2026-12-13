"""PostgreSQL metadata repository with a file-based development fallback."""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

from sqlalchemy import DateTime, Float, ForeignKey, JSON, String, Text, and_, create_engine, delete, or_, select, update
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

HISTORY_LIMIT = 50


class Base(DeclarativeBase):
    pass


class UserRecord(Base):
    __tablename__ = "idp_users"

    google_subject: Mapped[str] = mapped_column(String(255), primary_key=True)
    email: Mapped[str] = mapped_column(String(320), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class DocumentRecord(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    result: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    items: Mapped[list["ExtractedItemRecord"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class DocumentOwnerRecord(Base):
    __tablename__ = "document_owners"

    document_id: Mapped[str] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True
    )
    google_subject: Mapped[str] = mapped_column(
        ForeignKey("idp_users.google_subject", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )


class ExtractedItemRecord(Base):
    __tablename__ = "extracted_items"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    item_id: Mapped[str] = mapped_column(String(64), nullable=False)
    item_type: Mapped[str] = mapped_column(String(32), nullable=False)
    name: Mapped[str] = mapped_column(String(512), nullable=False)
    value: Mapped[str | None] = mapped_column(String, nullable=True)
    status: Mapped[str | None] = mapped_column(String(64), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    document: Mapped[DocumentRecord] = relationship(back_populates="items")


class ProcessingJobRecord(Base):
    __tablename__ = "processing_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    document_id: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    owner_google_subject: Mapped[str] = mapped_column(
        ForeignKey("idp_users.google_subject"), nullable=False, index=True
    )
    owner_email: Mapped[str] = mapped_column(String(320), nullable=False)
    job_type: Mapped[str] = mapped_column(String(32), nullable=False)
    payload: Mapped[dict] = mapped_column(JSON, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    attempts: Mapped[int] = mapped_column(default=0, nullable=False)
    worker_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    claimed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class DocumentRepository:
    """Stores queryable documents/items in Postgres or result JSON locally."""

    def __init__(self, data_dir: Path, url: str | None = None):
        self.data_dir = data_dir
        self.url = (url if url is not None else os.getenv("DATABASE_URL", "")).strip()
        self._session_factory: sessionmaker[Session] | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.url)

    def initialize(self) -> None:
        if not self.enabled or self._session_factory:
            return
        engine = create_engine(self.url, pool_pre_ping=True)
        Base.metadata.create_all(engine)
        self._session_factory = sessionmaker(engine, expire_on_commit=False)

    @contextmanager
    def _session(self) -> Iterator[Session]:
        self.initialize()
        if not self._session_factory:
            raise RuntimeError("PostgreSQL repository is not configured")
        with self._session_factory() as session:
            try:
                yield session
                session.commit()
            except Exception:
                session.rollback()
                raise

    def load_owned(self, document_id: str, google_subject: str) -> dict | None:
        if not self.enabled:
            directory = self.data_dir / document_id
            try:
                owner = (directory / ".owner").read_text().strip()
            except OSError:
                return None
            result_path = directory / "result.json"
            if owner != google_subject or not result_path.exists():
                return None
            return json.loads(result_path.read_text())
        with self._session() as session:
            row = session.get(DocumentRecord, document_id)
            owner = session.get(DocumentOwnerRecord, document_id)
            if row is None or owner is None or owner.google_subject != google_subject:
                return None
            return row.result

    @staticmethod
    def _history_item(
        document_id: str,
        filename: str,
        result: dict,
        updated_at: datetime,
    ) -> dict:
        metadata = result.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
        pages = result.get("pages")
        page_count = metadata.get("page_count")
        if not isinstance(page_count, int) or page_count < 0:
            page_count = len(pages) if isinstance(pages, list) else 0
        document_type = result.get("document_type")
        return {
            "id": document_id,
            "filename": filename,
            "document_type": document_type if isinstance(document_type, str) else "",
            "page_count": page_count,
            "processed_at": updated_at.isoformat(),
        }

    def _local_owned_history(
        self, google_subject: str
    ) -> list[tuple[str, datetime, dict]]:
        history = []
        for owner_path in self.data_dir.glob("*/.owner"):
            if owner_path.read_text(encoding="utf-8").strip() != google_subject:
                continue
            result_path = owner_path.parent / "result.json"
            if not result_path.is_file():
                continue
            result = json.loads(result_path.read_text(encoding="utf-8"))
            document_id = owner_path.parent.name
            if not isinstance(result, dict) or result.get("id") != document_id:
                raise ValueError(f"Invalid document result in {result_path}")
            updated_at = datetime.fromtimestamp(result_path.stat().st_mtime, timezone.utc)
            filename = result.get("filename")
            if not isinstance(filename, str):
                filename = document_id
            history.append((
                document_id,
                updated_at,
                self._history_item(document_id, filename, result, updated_at),
            ))
        return history

    def list_owned(self, google_subject: str) -> list[dict]:
        """List the most recently updated documents owned by one Google account."""
        local_history = self._local_owned_history(google_subject)
        if not self.enabled:
            entries = [(updated_at, item) for _, updated_at, item in local_history]
        else:
            local_ids = [document_id for document_id, _, _ in local_history]
            with self._session() as session:
                documents = session.scalars(
                    select(DocumentRecord)
                    .join(
                        DocumentOwnerRecord,
                        DocumentOwnerRecord.document_id == DocumentRecord.id,
                    )
                    .where(DocumentOwnerRecord.google_subject == google_subject)
                    .order_by(DocumentRecord.updated_at.desc())
                    .limit(HISTORY_LIMIT)
                ).all()
                entries = []
                database_ids = set()
                for document in documents:
                    updated_at = document.updated_at
                    if updated_at.tzinfo is None:
                        updated_at = updated_at.replace(tzinfo=timezone.utc)
                    database_ids.add(document.id)
                    entries.append((
                        updated_at,
                        self._history_item(
                            document.id,
                            document.filename,
                            document.result,
                            updated_at,
                        ),
                    ))
                existing_local_ids = set()
                if local_ids:
                    existing_local_ids = set(session.scalars(
                        select(DocumentRecord.id).where(DocumentRecord.id.in_(local_ids))
                    ).all())
            entries.extend(
                (updated_at, item)
                for document_id, updated_at, item in local_history
                if document_id not in database_ids and document_id not in existing_local_ids
            )
        entries.sort(key=lambda entry: entry[0], reverse=True)
        return [item for _, item in entries[:HISTORY_LIMIT]]

    def save_user(self, google_subject: str, email: str) -> None:
        if not self.enabled:
            return
        now = datetime.now(timezone.utc)
        with self._session() as session:
            user = session.get(UserRecord, google_subject)
            if user is None:
                session.add(UserRecord(
                    google_subject=google_subject,
                    email=email,
                    created_at=now,
                    updated_at=now,
                ))
            else:
                user.email = email
                user.updated_at = now

    @staticmethod
    def _job_dict(job: ProcessingJobRecord) -> dict:
        return {
            "job_id": job.id,
            "document_id": job.document_id,
            "owner_google_subject": job.owner_google_subject,
            "owner_email": job.owner_email,
            "job_type": job.job_type,
            "status": job.status,
            "error": job.error,
            "attempts": job.attempts,
            "worker_id": job.worker_id,
            "payload": job.payload,
        }

    def enqueue_job(
        self,
        job_id: str,
        document_id: str,
        google_subject: str,
        email: str,
        job_type: str,
        payload: dict,
    ) -> dict:
        if not self.enabled:
            raise RuntimeError("Durable background processing requires DATABASE_URL.")
        now = datetime.now(timezone.utc)
        with self._session() as session:
            if job_type == "reextract":
                document = session.scalar(
                    select(DocumentRecord)
                    .where(DocumentRecord.id == document_id)
                    .with_for_update()
                )
                owner = session.get(DocumentOwnerRecord, document_id)
                if (
                    document is None
                    or owner is None
                    or owner.google_subject != google_subject
                ):
                    raise ValueError("Document not found")
            user = session.get(UserRecord, google_subject)
            if user is None:
                session.add(UserRecord(
                    google_subject=google_subject,
                    email=email,
                    created_at=now,
                    updated_at=now,
                ))
            else:
                user.email = email
                user.updated_at = now
            session.flush()
            job = ProcessingJobRecord(
                id=job_id,
                document_id=document_id,
                owner_google_subject=google_subject,
                owner_email=email,
                job_type=job_type,
                payload=payload,
                status="queued",
                created_at=now,
                updated_at=now,
            )
            session.add(job)
            session.flush()
            return self._job_dict(job)

    def delete_owned(
        self,
        document_id: str,
        google_subject: str,
        *,
        before_delete: Callable[[], None] | None = None,
    ) -> bool:
        if not self.enabled:
            directory = self.data_dir / document_id
            try:
                owner = (directory / ".owner").read_text().strip()
            except OSError:
                return False
            if owner != google_subject:
                return False
            if before_delete is not None:
                before_delete()
            return True

        with self._session() as session:
            document = session.scalar(
                select(DocumentRecord)
                .where(DocumentRecord.id == document_id)
                .with_for_update()
            )
            owner = session.get(DocumentOwnerRecord, document_id)
            if (
                document is None
                or owner is None
                or owner.google_subject != google_subject
            ):
                return False

            active_job_id = session.scalar(
                select(ProcessingJobRecord.id)
                .where(
                    ProcessingJobRecord.document_id == document_id,
                    ProcessingJobRecord.status.in_(("queued", "processing")),
                )
                .with_for_update()
                .limit(1)
            )
            if active_job_id is not None:
                raise ValueError(
                    "This document cannot be deleted while processing is queued or in progress"
                )

            if before_delete is not None:
                before_delete()

            session.execute(
                delete(ProcessingJobRecord).where(
                    ProcessingJobRecord.document_id == document_id
                )
            )
            session.execute(
                delete(ExtractedItemRecord).where(
                    ExtractedItemRecord.document_id == document_id
                )
            )
            session.execute(
                delete(DocumentOwnerRecord).where(
                    DocumentOwnerRecord.document_id == document_id
                )
            )
            session.delete(document)
            return True

    def load_job(self, job_id: str, google_subject: str) -> dict | None:
        if not self.enabled:
            return None
        with self._session() as session:
            job = session.get(ProcessingJobRecord, job_id)
            if job is None or job.owner_google_subject != google_subject:
                return None
            return self._job_dict(job)

    def claim_job(self, worker_id: str, *, lease_seconds: int = 120) -> dict | None:
        if not self.enabled:
            raise RuntimeError("Durable background processing requires DATABASE_URL.")
        now = datetime.now(timezone.utc)
        stale_before = now - timedelta(seconds=lease_seconds)
        with self._session() as session:
            job = session.scalar(
                select(ProcessingJobRecord)
                .where(
                    or_(
                        ProcessingJobRecord.status == "queued",
                        and_(
                            ProcessingJobRecord.status == "processing",
                            ProcessingJobRecord.claimed_at < stale_before,
                        ),
                    )
                )
                .order_by(ProcessingJobRecord.created_at)
                .with_for_update(skip_locked=True)
                .limit(1)
            )
            if job is None:
                return None
            job.status = "processing"
            job.worker_id = worker_id
            job.claimed_at = now
            job.updated_at = now
            job.error = None
            job.attempts += 1
            session.flush()
            return self._job_dict(job)

    def heartbeat_job(self, job_id: str, worker_id: str) -> bool:
        if not self.enabled:
            return False
        now = datetime.now(timezone.utc)
        with self._session() as session:
            result = session.execute(
                update(ProcessingJobRecord)
                .where(
                    ProcessingJobRecord.id == job_id,
                    ProcessingJobRecord.status == "processing",
                    ProcessingJobRecord.worker_id == worker_id,
                )
                .values(claimed_at=now, updated_at=now)
            )
            return result.rowcount == 1

    def complete_job(self, job_id: str, worker_id: str) -> None:
        self._finish_job(job_id, worker_id, status="completed", error=None)

    def fail_job(self, job_id: str, worker_id: str, error: str) -> None:
        self._finish_job(job_id, worker_id, status="failed", error=error)

    def _finish_job(
        self, job_id: str, worker_id: str, *, status: str, error: str | None
    ) -> None:
        now = datetime.now(timezone.utc)
        with self._session() as session:
            result = session.execute(
                update(ProcessingJobRecord)
                .where(
                    ProcessingJobRecord.id == job_id,
                    ProcessingJobRecord.status == "processing",
                    ProcessingJobRecord.worker_id == worker_id,
                )
                .values(
                    status=status,
                    worker_id=None,
                    claimed_at=None,
                    error=error,
                    updated_at=now,
                )
            )
            if result.rowcount != 1:
                raise RuntimeError("Processing job is no longer owned by this worker.")

    def save(
        self,
        result: dict,
        google_subject: str,
        email: str,
        *,
        allow_create: bool = True,
    ) -> None:
        if not self.enabled:
            target = self.data_dir / result["id"] / "result.json"
            if not allow_create and not target.exists():
                raise FileNotFoundError("Document no longer exists")
            target.parent.mkdir(parents=True, exist_ok=True)
            owner_path = target.parent / ".owner"
            if owner_path.exists():
                if owner_path.read_text().strip() != google_subject:
                    raise PermissionError("Document belongs to another user")
            elif target.exists():
                raise PermissionError("Cannot assign an owner to an existing document")
            owner_path.write_text(google_subject)
            target.write_text(json.dumps(result))
            return

        now = datetime.now(timezone.utc)
        with self._session() as session:
            row = session.get(DocumentRecord, result["id"])
            owner = session.get(DocumentOwnerRecord, result["id"])
            user = session.get(UserRecord, google_subject)
            if user is None:
                user = UserRecord(
                    google_subject=google_subject,
                    email=email,
                    created_at=now,
                    updated_at=now,
                )
                session.add(user)
                session.flush()
            else:
                user.email = email
                user.updated_at = now

            if row is None:
                if not allow_create:
                    raise FileNotFoundError("Document no longer exists")
                if owner is not None:
                    raise RuntimeError("Document ownership exists without its document")
                row = DocumentRecord(
                    id=result["id"], filename=result["filename"], result=result,
                    created_at=now, updated_at=now,
                )
                session.add(row)
                session.flush()
                session.add(DocumentOwnerRecord(
                    document_id=result["id"], google_subject=google_subject
                ))
            else:
                if owner is None or owner.google_subject != google_subject:
                    raise PermissionError("Document belongs to another user or has no owner")
                row.filename, row.result, row.updated_at = result["filename"], result, now
                session.execute(delete(ExtractedItemRecord).where(ExtractedItemRecord.document_id == row.id))

            for field in result.get("fields", []):
                session.add(ExtractedItemRecord(
                    document_id=result["id"], item_id=field["id"], item_type="field",
                    name=field.get("key", "field"), value=field.get("value"), status=field.get("status"),
                    confidence=field.get("confidence"), source=field.get("source"),
                ))
            for symbol in result.get("symbols", []):
                session.add(ExtractedItemRecord(
                    document_id=result["id"], item_id=symbol["id"], item_type="component",
                    name=symbol.get("component_name") or symbol.get("symbol_type") or "component",
                    value=symbol.get("tag_number"), status=symbol.get("status"),
                    confidence=symbol.get("confidence"), source=symbol.get("source"),
                ))