"""Private S3-compatible document asset storage."""
from __future__ import annotations

import mimetypes
import os
import re
from pathlib import Path, PurePosixPath
from threading import Lock

from botocore.exceptions import ClientError


class ObjectStore:
    def __init__(self) -> None:
        self.endpoint = os.getenv("S3_ENDPOINT_URL", "").strip()
        self.bucket = os.getenv("S3_BUCKET", "idp-documents").strip()
        self.access_key = os.getenv("S3_ACCESS_KEY", "").strip()
        self.secret_key = os.getenv("S3_SECRET_KEY", "").strip()
        self.region = os.getenv("S3_REGION", "us-east-1").strip()
        self.server_side_encryption = os.getenv("S3_SERVER_SIDE_ENCRYPTION", "").strip()
        self.client = None
        self._initialization_lock = Lock()

    @property
    def enabled(self) -> bool:
        return bool(self.endpoint)

    def initialize(self) -> None:
        if not self.enabled or self.client is not None:
            return
        with self._initialization_lock:
            if self.client is not None:
                return
            if not self.access_key or not self.secret_key:
                raise RuntimeError("S3_ACCESS_KEY and S3_SECRET_KEY are required when S3_ENDPOINT_URL is configured.")
            if not self.bucket:
                raise RuntimeError("S3_BUCKET must be set when S3_ENDPOINT_URL is configured.")
            import boto3

            client = boto3.client(
                "s3",
                endpoint_url=self.endpoint,
                aws_access_key_id=self.access_key,
                aws_secret_access_key=self.secret_key,
                region_name=self.region,
            )
            try:
                client.head_bucket(Bucket=self.bucket)
            except ClientError as exc:
                code = str(exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", ""))
                error_code = exc.response.get("Error", {}).get("Code", "")
                if code == "404" or error_code in {"404", "NoSuchBucket", "NotFound"}:
                    client.create_bucket(Bucket=self.bucket)
                else:
                    raise
            self.client = client

    @staticmethod
    def key(document_id: str, relative_path: str) -> str:
        if not re.fullmatch(r"(?:[a-f0-9]{12}|[a-f0-9]{32})", document_id):
            raise ValueError("Invalid document ID")
        normalized = relative_path.replace("\\", "/")
        path = PurePosixPath(normalized)
        if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
            raise ValueError("Invalid document asset path")
        return f"documents/{document_id}/{path.as_posix()}"

    def _client(self):
        self.initialize()
        if self.client is None:
            raise RuntimeError("S3 object storage is not configured.")
        return self.client

    def sync_directory(
        self,
        document_id: str,
        directory: Path,
        *,
        only_missing: bool = False,
        overwrite_paths: set[str] | None = None,
    ) -> None:
        if not self.enabled:
            return
        client = self._client()
        overwrite = overwrite_paths or set()
        for path in directory.rglob("*"):
            if path.is_symlink():
                raise ValueError("Symbolic links are not allowed in document workspaces")
            if not path.is_file() or path.name in {".owner", ".object-store-synced", "result.json"}:
                continue
            relative = path.relative_to(directory).as_posix()
            if (
                only_missing
                and relative not in overwrite
                and self.has_asset(document_id, relative)
            ):
                continue
            extra_args = {
                "ContentType": mimetypes.guess_type(path.name)[0] or "application/octet-stream",
            }
            if self.server_side_encryption:
                extra_args["ServerSideEncryption"] = self.server_side_encryption
            client.upload_file(
                str(path),
                self.bucket,
                self.key(document_id, relative),
                ExtraArgs=extra_args,
            )

    def delete_directory(self, document_id: str) -> None:
        if not self.enabled:
            return
        self.key(document_id, "validation")
        client = self._client()
        paginator = client.get_paginator("list_object_versions")
        for page in paginator.paginate(
            Bucket=self.bucket,
            Prefix=f"documents/{document_id}/",
        ):
            keys = []
            for entry_type in ("Versions", "DeleteMarkers"):
                keys.extend(
                    {
                        "Key": item["Key"],
                        "VersionId": item["VersionId"],
                    }
                    for item in page.get(entry_type, [])
                    if item.get("Key") and item.get("VersionId")
                )
            for start in range(0, len(keys), 1000):
                response = client.delete_objects(
                    Bucket=self.bucket,
                    Delete={"Objects": keys[start:start + 1000], "Quiet": True},
                )
                if response.get("Errors"):
                    raise RuntimeError(
                        f"Could not remove {len(response['Errors'])} document assets from object storage"
                    )

    def has_asset(self, document_id: str, relative_path: str) -> bool:
        if not self.enabled:
            return False
        try:
            self._client().head_object(
                Bucket=self.bucket,
                Key=self.key(document_id, relative_path),
            )
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            status_code = str(exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", ""))
            if code in {"404", "NoSuchKey", "NotFound"} or status_code == "404":
                return False
            raise
        return True

    def hydrate_directory(self, document_id: str, directory: Path) -> None:
        """Restore a processed document workspace for an API request or worker."""
        if not self.enabled:
            return
        self.key(document_id, "validation")
        client = self._client()
        prefix = f"documents/{document_id}/"
        request = {"Bucket": self.bucket, "Prefix": prefix}
        while True:
            response = client.list_objects_v2(**request)
            for item in response.get("Contents", []):
                key = item["Key"]
                relative = key.removeprefix(prefix)
                if not relative or relative in {".owner", ".object-store-synced", "result.json"}:
                    continue
                relative_path = PurePosixPath(relative)
                if (
                    "\\" in relative
                    or relative_path.is_absolute()
                    or any(part in {"", ".", ".."} for part in relative_path.parts)
                ):
                    raise ValueError("Object storage returned an invalid document asset path")
                target = directory.joinpath(*relative_path.parts)
                if not target.resolve().is_relative_to(directory.resolve()):
                    raise ValueError("Object storage returned an invalid document asset path")
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    client.download_file(self.bucket, key, str(target))
            if not response.get("IsTruncated"):
                break
            request["ContinuationToken"] = response["NextContinuationToken"]

    def read_bytes(self, document_id: str, relative_path: str) -> bytes | None:
        if not self.enabled:
            return None
        try:
            response = self._client().get_object(
                Bucket=self.bucket,
                Key=self.key(document_id, relative_path),
            )
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            status_code = str(exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", ""))
            if code in {"404", "NoSuchKey", "NotFound"} or status_code == "404":
                return None
            raise
        return response["Body"].read()
