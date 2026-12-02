import re
from typing import Protocol

from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError, AsyncOpenAI
from pydantic import ValidationError

from app.config import LLMConfig
from app.errors import ServiceError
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
        try:
            print("PARAMS")
            print(params)
            response = await self.client.chat.completions.create(**params)
            print("\n\n\n RESPONSE")
            print(response)
        except APITimeoutError as exc:
            raise ServiceError("deadline_exceeded", "Model request timed out") from exc
        except APIConnectionError as exc:
            raise ServiceError("unavailable", "Model endpoint unavailable") from exc
        except APIStatusError as exc:
            if exc.status_code == 429:
                raise ServiceError("resource_exhausted", "Model rate limit exceeded") from exc
            if exc.status_code >= 500:
                raise ServiceError("unavailable", "Model server error") from exc
            raise ServiceError("failed_precondition", "Model rejected configured request") from exc
        except APIError as exc:
            raise ServiceError("internal", "Invalid model API response") from exc
        if not response.choices:
            raise ServiceError("internal", "Model returned no choices")
        choice = response.choices[0]
        if choice.finish_reason != "stop" or choice.message.refusal or not choice.message.content:
            raise ServiceError("internal", "Model response is incomplete, empty or refused")
        return parse_product(choice.message.content)

    async def aclose(self) -> None:
        await self.client.close()
