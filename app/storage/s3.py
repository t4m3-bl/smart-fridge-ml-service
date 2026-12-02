import asyncio
from urllib.parse import unquote, urlsplit

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from app.config import StorageConfig
from app.errors import ServiceError


def resolve_key(reference: str, config: StorageConfig) -> str:
    """Accept raw keys, s3://bucket/key and endpoint URLs, only for configured bucket.

    URLs are parsed as object identifiers; all downloads use the SDK credentials.
    """
    if not reference or not reference.strip():
        raise ServiceError("invalid_argument", "Empty image reference")
    if "://" not in reference:
        return reference  # Raw keys are literal, including spaces and percent signs.
    try:
        url = urlsplit(reference)
        endpoint = urlsplit(config.endpoint_url)
        if url.username or url.password or url.fragment:
            raise ValueError
        if url.scheme == "s3":
            if url.netloc != config.bucket or url.query:
                raise ValueError
            key = unquote(url.path[1:])
        elif url.scheme in {"http", "https"} and url.scheme == endpoint.scheme:
            if url.netloc == endpoint.netloc:
                bucket, separator, path = url.path[1:].partition("/")
                if unquote(bucket) != config.bucket or not separator:
                    raise ValueError
                key = unquote(path)
            elif url.netloc == f"{config.bucket}.{endpoint.netloc}":
                key = unquote(url.path[1:])
            else:
                raise ValueError
        else:
            raise ValueError
        if not key:
            raise ValueError
        return key
    except ValueError as exc:
        raise ServiceError("invalid_argument", "Invalid URL or unconfigured bucket/host") from exc


class S3Storage:
    def __init__(self, config: StorageConfig, client=None):
        self.config = config
        self.client = (
            client
            if client is not None
            else boto3.session.Session().client(
                "s3",
                endpoint_url=config.endpoint_url,
                region_name=config.region,
                aws_access_key_id=(
                    config.access_key_id.get_secret_value() if config.access_key_id else None
                ),
                aws_secret_access_key=(
                    config.secret_access_key.get_secret_value()
                    if config.secret_access_key
                    else None
                ),
                config=Config(
                    signature_version="s3v4",
                    connect_timeout=config.connect_timeout,
                    read_timeout=config.read_timeout,
                    retries={"total_max_attempts": config.max_attempts, "mode": "standard"},
                ),
            )
        )

    async def download(self, reference: str) -> bytes:
        key = resolve_key(reference, self.config)
        return await asyncio.to_thread(self._download, key)

    def _download(self, key: str) -> bytes:
        try:
            response = self.client.get_object(Bucket=self.config.bucket, Key=key)
            body = response["Body"]
            try:
                limit = self.config.max_file_bytes
                if response.get("ContentLength", 0) > limit:
                    raise ServiceError("resource_exhausted", "Image exceeds download size limit")
                data = body.read(limit + 1)
                if len(data) > limit:
                    raise ServiceError("resource_exhausted", "Image exceeds download size limit")
                if not data:
                    raise ServiceError("invalid_argument", "Image object is empty")
                return data
            finally:
                body.close()
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in {"NoSuchKey", "404", "NotFound"}:
                raise ServiceError("not_found", "Image object not found") from exc
            if code in {
                "AccessDenied",
                "InvalidAccessKeyId",
                "SignatureDoesNotMatch",
                "NoSuchBucket",
            }:
                raise ServiceError(
                    "failed_precondition", "Object storage configuration/access error"
                ) from exc
            raise ServiceError("unavailable", "Object storage request failed") from exc
        except BotoCoreError as exc:
            raise ServiceError("unavailable", "Object storage unavailable") from exc

    async def aclose(self) -> None:
        await asyncio.to_thread(self.client.close)
