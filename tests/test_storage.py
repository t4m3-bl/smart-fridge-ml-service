from io import BytesIO
from unittest.mock import Mock

import boto3
import pytest
from botocore.response import StreamingBody
from botocore.stub import Stubber

from app.config import StorageConfig
from app.errors import ServiceError
from app.storage.s3 import S3Storage, resolve_key


@pytest.mark.parametrize(
    "reference,expected",
    [
        ("folder/a%20b.jpg", "folder/a%20b.jpg"),
        ("s3://products/folder/a%20b.jpg", "folder/a b.jpg"),
        ("https://storage.yandexcloud.net/products/a.jpg?signature=x", "a.jpg"),
        ("https://products.storage.yandexcloud.net/a.jpg", "a.jpg"),
    ],
)
def test_reference_formats(reference, expected):
    assert resolve_key(reference, StorageConfig()) == expected


@pytest.mark.parametrize(
    "reference",
    [
        "",
        " ",
        "s3://other/a.jpg",
        "https://example.com/a.jpg",
        "https://storage.yandexcloud.net/products/",
        "https://products.storage.yandexcloud.net.evil.test/a.jpg",
    ],
)
def test_reject_invalid_references(reference):
    with pytest.raises(ServiceError, match="Empty|Invalid"):
        resolve_key(reference, StorageConfig())


async def test_download_with_sdk():
    client = boto3.client(
        "s3", region_name="ru-central1", aws_access_key_id="test", aws_secret_access_key="test"
    )
    stream = BytesIO(b"image-data")
    with Stubber(client) as stub:
        stub.add_response(
            "get_object",
            {"Body": StreamingBody(stream, 10), "ContentLength": 10},
            {"Bucket": "products", "Key": "a.jpg"},
        )
        assert await S3Storage(StorageConfig(), client).download("a.jpg") == b"image-data"
        stub.assert_no_pending_responses()
    assert stream.closed
    client.close()


@pytest.mark.parametrize(
    "error,expected",
    [
        ("NoSuchKey", "not_found"),
        ("AccessDenied", "failed_precondition"),
        ("SlowDown", "unavailable"),
    ],
)
async def test_sdk_errors(error, expected):
    client = boto3.client(
        "s3", region_name="ru-central1", aws_access_key_id="test", aws_secret_access_key="test"
    )
    with Stubber(client) as stub:
        stub.add_client_error("get_object", service_error_code=error)
        with pytest.raises(ServiceError) as exc:
            await S3Storage(StorageConfig(), client).download("a.jpg")
        assert exc.value.code == expected
    client.close()


async def test_size_limit_without_content_length():
    body = BytesIO(b"12345")
    client = Mock()
    client.get_object.return_value = {"Body": body}
    with pytest.raises(ServiceError) as exc:
        await S3Storage(StorageConfig(max_file_bytes=4), client).download("a.jpg")
    assert exc.value.code == "resource_exhausted"
    assert body.closed
