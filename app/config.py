"""Service defaults and prompts. Override using .env, e.g. LLM__MODEL or IMAGE__SIZE."""

import re
from pathlib import Path
from typing import Annotated, Any, Literal

from PIL import ImageColor
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PositiveInt = Annotated[int, Field(strict=True, gt=0)]


class ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ImageConfig(ConfigModel):
    size: tuple[PositiveInt, PositiveInt] | None = (1024, 1024)
    mode: Literal["fit", "stretch", "pad"] = "fit"
    resample: Literal["nearest", "bilinear", "bicubic", "lanczos"] = "lanczos"
    allow_upscale: bool = False
    format: Literal["JPEG", "PNG", "WEBP"] = "JPEG"
    quality: int = Field(default=90, ge=1, le=100)
    background: str = "white"
    max_pixels: int = Field(default=25_000_000, gt=0)

    @field_validator("background")
    @classmethod
    def validate_color(cls, value: str) -> str:
        ImageColor.getrgb(value)
        return value


class StorageConfig(ConfigModel):
    endpoint_url: str = "https://storage.yandexcloud.net"
    region: str = "ru-central1"
    bucket: str = Field(default="products", min_length=1)
    access_key_id: SecretStr | None = None
    secret_access_key: SecretStr | None = None
    max_file_bytes: int = Field(default=20 * 1024 * 1024, gt=0)
    connect_timeout: float = Field(default=5, gt=0)
    read_timeout: float = Field(default=30, gt=0)
    max_attempts: int = Field(default=3, ge=1)


class CurrentDate(ConfigModel):
    source: Literal["current_date"] = "current_date"
    format: str = "%d.%m.%Y"


class LLMConfig(ConfigModel):
    base_url: str = "http://127.0.0.1:8001/v1"
    model: str = Field(default="gemma4_26b_gguf", min_length=1)
    api_key: SecretStr = SecretStr("local-only")
    system_prompt: str = (
        "Определи один продукт по всем приложенным фотографиям. "
        "Верни ровно один JSON-объект с полями name, category, production_date, expiry_date. "
        "name — краткое конкретное название на русском; category — категория на русском. "
        "Даты — строки dd.mm.yyyy или null. Используй только видимые даты; дату окончания "
        "срока годности можно вычислить из явно указанного срока хранения и даты изготовления. "
        "Если дату нельзя установить, верни null. Не угадывай надписи. "
        "Все фотографии относятся к одному продукту. Без рассуждений и Markdown."
    )
    user_prompt: str = "Прочитай информацию о продукте на всех фотографиях и верни JSON."
    system_prompt_file: Path | None = None
    user_prompt_file: Path | None = None
    prompt_variables: dict[str, str | list[str] | int | float | bool | CurrentDate] = Field(
        default_factory=dict
    )

    @field_validator("prompt_variables")
    @classmethod
    def validate_variable_names(cls, values: dict) -> dict:
        if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) for name in values):
            raise ValueError("Prompt variable names must match [A-Za-z_][A-Za-z0-9_]*")
        return values

    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    max_output_tokens: int = Field(default=None, gt=0)
    token_parameter: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    image_detail: Literal["auto", "low", "high"] | None = "auto"
    output_mode: Literal["strict", "schema", "json", "text"] = "json"
    reasoning_effort: str | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)
    extra_headers: dict[str, str] = Field(default_factory=dict)
    session_header_name: str | None = None
    timeout_seconds: float = Field(default=120, gt=0)
    max_retries: int = Field(default=1, ge=0, le=5)

    @field_validator("session_header_name", mode="before")
    @classmethod
    def validate_session_header_name(cls, value: str | None) -> str | None:
        # .env values are strings; allow explicit disabling without changing code.
        if value is None or value == "null":
            return None
        if not isinstance(value, str) or not re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", value):
            raise ValueError("session_header_name must be an HTTP header name or null")
        return value

    @field_validator("extra_body")
    @classmethod
    def validate_extra_body(cls, value: dict) -> dict:
        reserved = {
            "model",
            "messages",
            "stream",
            "n",
            "response_format",
            "temperature",
            "top_p",
            "max_tokens",
            "max_completion_tokens",
            "reasoning_effort",
        }
        if reserved.intersection(value):
            raise ValueError("extra_body must not override configured request fields")
        return value


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", env_nested_delimiter="__", extra="ignore"
    )
    grpc_bind: str = "0.0.0.0:50051"
    max_images: int = Field(default=8, ge=1)
    max_key_length: int = Field(default=4096, ge=1)
    max_concurrent_requests: int = Field(default=4, ge=1)
    request_timeout_seconds: float = Field(default=180, gt=0)
    shutdown_grace_seconds: float = Field(default=10, ge=0)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    image: ImageConfig = Field(default_factory=ImageConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
