import asyncio
import json
from io import BytesIO
from unittest.mock import AsyncMock
from uuid import UUID

import grpc
import httpx
import pytest
from openai import AsyncOpenAI
from PIL import Image

from app.config import LLMConfig, Settings
from app.errors import ServiceError
from app.generated import product_pb2, product_pb2_grpc
from app.llm.client import LLMClient, parse_product
from app.llm.logging import logger as inference_logger
from app.service import RecognitionService
from main import ProductRecognitionService

PRODUCT = {
    "name": "ребрышки свиные",
    "category": "мясо",
    "production_date": "05.11.2026",
    "expiry_date": "10.12.2026",
}


def completion(product=PRODUCT, finish_reason="stop"):
    return {
        "id": "test",
        "object": "chat.completion",
        "created": 0,
        "model": "test",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": json.dumps(product)},
            }
        ],
    }


def model_client(handler, config=None):
    client = AsyncOpenAI(
        api_key="test",
        base_url="https://model.test/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return LLMClient(config or LLMConfig(), client)


@pytest.mark.parametrize("with_usage", [True, False])
async def test_inference_logs_redact_images_and_report_usage(caplog, monkeypatch, with_usage):
    monkeypatch.setattr(inference_logger, "handlers", [])
    monkeypatch.setattr(inference_logger, "propagate", True)
    caplog.set_level("INFO", logger=inference_logger.name)
    image = "data:image/jpeg;base64," + "A" * 400
    prompt = "Начало промпта. " * 30

    def handler(request):
        body = json.loads(request.content)
        assert body["messages"][0]["content"] == prompt
        assert body["messages"][1]["content"][0]["text"] == prompt
        assert body["messages"][1]["content"][1]["image_url"]["url"] == image
        result = completion()
        if with_usage:
            result["usage"] = {
                "prompt_tokens": 100,
                "completion_tokens": 40,
                "total_tokens": 140,
                "completion_tokens_details": {"reasoning_tokens": 20},
            }
        return httpx.Response(200, json=result)

    model = model_client(
        handler,
        LLMConfig(
            extra_headers={"Authorization": "Bearer secret"},
            system_prompt=prompt,
            user_prompt=prompt,
        ),
    )
    try:
        await model.recognize([image])
    finally:
        await model.aclose()
    records = [
        json.loads(record.message)
        for record in caplog.records
        if record.name == inference_logger.name
    ]
    request, response = records
    assert request["event"] == "llm.request"
    messages = request["params"]["messages"]
    assert messages[0]["content"] == prompt[:200] + "...[truncated]"
    assert messages[1]["content"][0]["text"] == prompt[:200] + "...[truncated]"
    assert response["event"] == "llm.response"
    assert request["request_id"] == response["request_id"]
    assert "A" * 400 not in caplog.text
    assert "Bearer secret" not in caplog.text
    assert "[truncated]" in caplog.text
    assert response["model"] == "test"
    assert json.loads(response["choices"][0]["content"]) == PRODUCT
    for name, expected in {
        "input_tokens": 100,
        "output_tokens": 40,
        "total_tokens": 140,
        "reasoning_tokens": 20,
    }.items():
        assert response[name] == (expected if with_usage else None)


async def test_inference_error_log(caplog, monkeypatch):
    monkeypatch.setattr(inference_logger, "handlers", [])
    monkeypatch.setattr(inference_logger, "propagate", True)
    caplog.set_level("INFO", logger=inference_logger.name)
    model = model_client(
        lambda request: httpx.Response(429, json={"error": {"message": "private upstream body"}})
    )
    try:
        with pytest.raises(ServiceError):
            await model.recognize([])
    finally:
        await model.aclose()
    records = [
        json.loads(record.message)
        for record in caplog.records
        if record.name == inference_logger.name
    ]
    assert records[-1]["event"] == "llm.error"
    assert records[-1]["status_code"] == 429
    assert records[-1]["request_id"] == records[0]["request_id"]
    assert "private upstream body" not in caplog.text


async def test_session_headers_are_isolated_between_concurrent_recognitions():
    requests = []

    async def handler(request):
        requests.append(request)
        await asyncio.sleep(0)
        return httpx.Response(200, json=completion())

    config = LLMConfig(
        extra_headers={"User-Agent": "smart-fridge-test/1.0", "X-OpenCode-Session": "stale"},
        session_header_name="x-opencode-session",
    )
    model = model_client(handler, config)
    try:
        await asyncio.gather(model.recognize([]), model.recognize([]))
        sessions = [request.headers["x-opencode-session"] for request in requests]
        assert len(set(sessions)) == 2
        assert all(UUID(session).version == 4 for session in sessions)
        assert all(len(request.headers.get_list("x-opencode-session")) == 1 for request in requests)
        assert all(request.headers["user-agent"] == "smart-fridge-test/1.0" for request in requests)
        assert config.extra_headers["X-OpenCode-Session"] == "stale"
    finally:
        await model.aclose()


async def test_session_header_survives_sdk_retry():
    sessions = []

    def handler(request):
        sessions.append(request.headers["x-opencode-session"])
        if len(sessions) == 1:
            return httpx.Response(503, headers={"retry-after-ms": "1"}, json={"error": "retry"})
        return httpx.Response(200, json=completion())

    client = AsyncOpenAI(
        api_key="test",
        base_url="https://model.test/v1",
        max_retries=1,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    model = LLMClient(LLMConfig(session_header_name="x-opencode-session"), client)
    try:
        await model.recognize([])
        assert len(sessions) == 2
        assert sessions[0] == sessions[1]
    finally:
        await model.aclose()


@pytest.mark.parametrize("headers", [{}, {"User-Agent": "custom-service/1.0"}])
async def test_session_header_disabled(headers):
    def handler(request):
        assert "x-opencode-session" not in request.headers
        for name, value in headers.items():
            assert request.headers[name] == value
        return httpx.Response(200, json=completion())

    model = model_client(handler, LLMConfig(extra_headers=headers))
    try:
        await model.recognize([])
    finally:
        await model.aclose()


@pytest.mark.parametrize("dates", [("05.11.2026", "10.12.2026"), (None, None)])
async def test_grpc_to_openai_pipeline(dates):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(
            200, json=completion({**PRODUCT, "production_date": dates[0], "expiry_date": dates[1]})
        )

    model = model_client(handler, LLMConfig(model="configured-model"))
    storage = AsyncMock()
    buffer = BytesIO()
    Image.new("RGB", (20, 10)).save(buffer, "PNG")
    storage.download.return_value = buffer.getvalue()
    service = RecognitionService(storage, model, Settings(_env_file=None))
    server = grpc.aio.server()
    product_pb2_grpc.add_ProductRecognitionServiceServicer_to_server(
        ProductRecognitionService(service, 10), server
    )
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    try:
        async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
            stub = product_pb2_grpc.ProductRecognitionServiceStub(channel)
            response = await stub.RecognizeProduct(
                product_pb2.RecognizeProductRequest(image_keys=["front.jpg", "back.jpg"]), timeout=5
            )
            assert response.name == PRODUCT["name"]
            assert response.production_date == (dates[0] or "")
            assert response.expiry_date == (dates[1] or "")
            assert storage.download.await_count == 2
            assert requests[0]["model"] == "configured-model"
            content = requests[0]["messages"][1]["content"]
            assert len(content) == 3
            assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
            with pytest.raises(grpc.aio.AioRpcError) as exc:
                await stub.RecognizeProduct(product_pb2.RecognizeProductRequest(), timeout=5)
            assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
            assert len(requests) == 1
    finally:
        await server.stop(0)
        await model.aclose()


@pytest.mark.parametrize(
    "status,code",
    [
        (429, "resource_exhausted"),
        (503, "unavailable"),
        (401, "failed_precondition"),
        (400, "failed_precondition"),
    ],
)
async def test_upstream_status_errors(status, code):
    model = model_client(
        lambda request: httpx.Response(status, json={"error": {"message": "test"}})
    )
    try:
        with pytest.raises(ServiceError) as exc:
            await model.recognize(["data:image/png;base64,AA=="])
        assert exc.value.code == code
    finally:
        await model.aclose()


@pytest.mark.parametrize(
    "error,code", [(httpx.ReadTimeout, "deadline_exceeded"), (httpx.ConnectError, "unavailable")]
)
async def test_upstream_network_errors(error, code):
    def handler(request):
        raise error("test", request=request)

    model = model_client(handler)
    try:
        with pytest.raises(ServiceError) as exc:
            await model.recognize([])
        assert exc.value.code == code
    finally:
        await model.aclose()


@pytest.mark.parametrize(
    "product", [{**PRODUCT, "expiry_date": "31.02.2026"}, {**PRODUCT, "name": 42}, {"name": "milk"}]
)
def test_invalid_model_product(product):
    with pytest.raises(ServiceError):
        parse_product(json.dumps(product))


def test_unknown_dates_and_fenced_json():
    product = parse_product("```json\n" + json.dumps({**PRODUCT, "expiry_date": None}) + "\n```")
    response = product_pb2.RecognizeProductResponse(**product.model_dump(exclude_none=True))
    assert response.expiry_date == ""


async def test_rendered_file_prompts_sent_to_model(tmp_path):
    path = tmp_path / "system.txt"
    path.write_text("Категории: {{categories}}", encoding="utf-8")

    def handler(request):
        messages = json.loads(request.content)["messages"]
        assert messages[0]["content"] == "Категории: мясо, другое"
        assert messages[1]["content"][0]["text"] == "Язык: русский"
        return httpx.Response(200, json=completion())

    model = model_client(
        handler,
        LLMConfig(
            system_prompt_file=path,
            user_prompt="Язык: {{language}}",
            prompt_variables={"categories": ["мясо", "другое"], "language": "русский"},
        ),
    )
    try:
        assert (await model.recognize([])).name == PRODUCT["name"]
    finally:
        await model.aclose()


async def test_truncated_model_response():
    model = model_client(
        lambda request: httpx.Response(200, json=completion(finish_reason="length"))
    )
    try:
        with pytest.raises(ServiceError, match="incomplete"):
            await model.recognize([])
    finally:
        await model.aclose()


async def test_grpc_service_deadline():
    service = AsyncMock()

    async def slow(keys):
        await asyncio.sleep(1)

    service.recognize.side_effect = slow
    server = grpc.aio.server()
    product_pb2_grpc.add_ProductRecognitionServiceServicer_to_server(
        ProductRecognitionService(service, 0.01), server
    )
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    try:
        async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
            with pytest.raises(grpc.aio.AioRpcError) as exc:
                await product_pb2_grpc.ProductRecognitionServiceStub(channel).RecognizeProduct(
                    product_pb2.RecognizeProductRequest(image_keys=["a.jpg"]), timeout=5
                )
            assert exc.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
    finally:
        await server.stop(0)


@pytest.mark.parametrize("keys", [["a"] * 9, [" "], ["a" * 4097]])
async def test_request_limits_before_download(keys):
    storage, model = AsyncMock(), AsyncMock()
    service = RecognitionService(storage, model, Settings(_env_file=None))
    with pytest.raises(ServiceError) as exc:
        await service.recognize(keys)
    assert exc.value.code == "invalid_argument"
    storage.download.assert_not_awaited()
    model.recognize.assert_not_awaited()
