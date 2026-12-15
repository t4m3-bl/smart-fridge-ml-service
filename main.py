"""FastAPI lifecycle and the single gRPC endpoint."""

import asyncio
import logging
from contextlib import AsyncExitStack, asynccontextmanager

import grpc
from fastapi import FastAPI

from app.config import Settings
from app.errors import ServiceError
from app.generated import product_pb2, product_pb2_grpc
from app.llm.client import LLMClient
from app.llm.logging import configure_inference_logging
from app.service import RecognitionService
from app.storage.s3 import S3Storage

logger = logging.getLogger(__name__)
STATUS_CODES = {
    "invalid_argument": grpc.StatusCode.INVALID_ARGUMENT,
    "not_found": grpc.StatusCode.NOT_FOUND,
    "resource_exhausted": grpc.StatusCode.RESOURCE_EXHAUSTED,
    "unavailable": grpc.StatusCode.UNAVAILABLE,
    "deadline_exceeded": grpc.StatusCode.DEADLINE_EXCEEDED,
    "failed_precondition": grpc.StatusCode.FAILED_PRECONDITION,
    "internal": grpc.StatusCode.INTERNAL,
}


class ProductRecognitionService(product_pb2_grpc.ProductRecognitionServiceServicer):
    def __init__(self, service: RecognitionService, timeout: float):
        self.service = service
        self.timeout = timeout

    async def RecognizeProduct(self, request, context):
        timeout = self.timeout
        remaining = context.time_remaining()
        if remaining is not None:
            timeout = min(timeout, remaining)
        try:
            product = await asyncio.wait_for(
                self.service.recognize(list(request.image_keys)), timeout=timeout
            )
            return product_pb2.RecognizeProductResponse(**product.model_dump(exclude_none=True))
        except asyncio.TimeoutError:
            await context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "Recognition timed out")
        except ServiceError as exc:
            await context.abort(STATUS_CODES[exc.code], exc.message)
        except Exception:
            logger.exception("Unexpected recognition failure")
            await context.abort(grpc.StatusCode.INTERNAL, "Internal recognition error")


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_inference_logging()
        config = settings or Settings()
        async with AsyncExitStack() as stack:
            storage = await asyncio.to_thread(S3Storage, config.storage)
            stack.push_async_callback(storage.aclose)
            llm = LLMClient(config.llm)
            stack.push_async_callback(llm.aclose)
            service = RecognitionService(storage, llm, config)
            server = grpc.aio.server(
                maximum_concurrent_rpcs=config.max_concurrent_requests,
                options=[("grpc.so_reuseport", 0), ("grpc.max_receive_message_length", 65536)],
            )
            stack.push_async_callback(server.stop, config.shutdown_grace_seconds)
            product_pb2_grpc.add_ProductRecognitionServiceServicer_to_server(
                ProductRecognitionService(service, config.request_timeout_seconds), server
            )
            if not server.add_insecure_port(config.grpc_bind):
                raise RuntimeError(f"Cannot bind gRPC server to {config.grpc_bind}")
            await server.start()
            app.state.grpc_server = server
            logger.info("gRPC listening on %s", config.grpc_bind)
            yield

    return FastAPI(
        title="Smart Fridge ML Proxy",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )


app = create_app()
