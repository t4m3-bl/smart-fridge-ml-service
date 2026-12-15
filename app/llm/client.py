import asyncio
import logging
import re
from time import perf_counter
from typing import Protocol
from uuid import uuid4

from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError, AsyncOpenAI
from pydantic import ValidationError

from app.config import LLMConfig
from app.errors import ServiceError
from app.llm.logging import log_event
from app.llm.prompts import PromptTemplates
from app.schemas import ProductInfo


class ProductModel(Protocol):
    async def recognize(self, images: list[str]) -> ProductInfo: ...


def parse_product(text: str) -> ProductInfo:
    text = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1)
    try:
        return ProductInfo.model_validate_json(text)
    except ValidationError as exc:
        raise ServiceError("internal", "Model returned invalid product JSON") from exc


class LLMClient:
    def __init__(self, config: LLMConfig, client: AsyncOpenAI | None = None):
        self.config = config
        self.prompts = PromptTemplates(config)
        self.client = (
            client
            if client is not None
            else AsyncOpenAI(
                api_key=config.api_key.get_secret_value(),
                base_url=config.base_url,
                timeout=config.timeout_seconds,
                max_retries=config.max_retries,
            )
        )

    async def recognize(self, images: list[str]) -> ProductInfo:
        config = self.config
        system_prompt, user_prompt = self.prompts.render()
        content = [{"type": "text", "text": user_prompt}]
        for image in images:
            image_url = {"url": image}
            if config.image_detail is not None:
                image_url["detail"] = config.image_detail
            content.append({"type": "image_url", "image_url": image_url})
        params = {
            "model": config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            config.token_parameter: config.max_output_tokens,
        }
        for field in ("temperature", "top_p", "reasoning_effort"):
            value = getattr(config, field)
            if value is not None:
                params[field] = value
        if config.output_mode == "json":
            params["response_format"] = {"type": "json_object"}
        elif config.output_mode in {"strict", "schema"}:
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "ProductInfo",
                    "strict": config.output_mode == "strict",
                    "schema": ProductInfo.model_json_schema(),
                },
            }
        if config.extra_body:
            params["extra_body"] = config.extra_body
        headers = dict(config.extra_headers)
        if config.session_header_name:
            header_name = config.session_header_name
            headers = {
                name: value
                for name, value in headers.items()
                if name.lower() != header_name.lower()
            }
            # One recognition is one session, including automatic SDK retries.
            headers[header_name] = str(uuid4())
        if headers:
            params["extra_headers"] = headers
        request_id = str(uuid4())
        started = perf_counter()
        log_event("llm.request", request_id=request_id, params=params)

        def log_error(exc: Exception) -> None:
            # Exception text can contain provider response bodies or credentials.
            log_event(
                "llm.error",
                level=logging.ERROR,
                request_id=request_id,
                model=config.model,
                error_type=type(exc).__name__,
                status_code=getattr(exc, "status_code", None),
                duration_seconds=round(perf_counter() - started, 3),
            )

        try:
            response = await self.client.chat.completions.create(**params)
        except asyncio.CancelledError:
            log_event(
                "llm.cancelled",
                request_id=request_id,
                model=config.model,
                duration_seconds=round(perf_counter() - started, 3),
            )
            raise
        except APITimeoutError as exc:
            log_error(exc)
            raise ServiceError("deadline_exceeded", "Model request timed out") from exc
        except APIConnectionError as exc:
            log_error(exc)
            raise ServiceError("unavailable", "Model endpoint unavailable") from exc
        except APIStatusError as exc:
            log_error(exc)
            if exc.status_code == 429:
                raise ServiceError("resource_exhausted", "Model rate limit exceeded") from exc
            if exc.status_code >= 500:
                raise ServiceError("unavailable", "Model server error") from exc
            raise ServiceError("failed_precondition", "Model rejected configured request") from exc
        except APIError as exc:
            log_error(exc)
            raise ServiceError("internal", "Invalid model API response") from exc
        usage = response.usage
        details = getattr(usage, "completion_tokens_details", None)
        log_event(
            "llm.response",
            request_id=request_id,
            response_id=response.id,
            model=response.model,
            requested_model=config.model,
            duration_seconds=round(perf_counter() - started, 3),
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
            reasoning_tokens=getattr(details, "reasoning_tokens", None),
            total_tokens=getattr(usage, "total_tokens", None),
            choices=[
                {
                    "index": item.index,
                    "finish_reason": item.finish_reason,
                    "content": item.message.content,
                    "refusal": item.message.refusal,
                    "reasoning_content": getattr(item.message, "reasoning_content", None),
                }
                for item in response.choices
            ],
        )
        if not response.choices:
            raise ServiceError("internal", "Model returned no choices")
        choice = response.choices[0]
        if choice.finish_reason != "stop" or choice.message.refusal or not choice.message.content:
            raise ServiceError("internal", "Model response is incomplete, empty or refused")
        return parse_product(choice.message.content)

    async def aclose(self) -> None:
        await self.client.close()
