"""Structured inference logs, without image payloads or request headers."""

import json
import logging
import re
import sys
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger("smart_fridge.inference")
PROMPT_PREVIEW_CHARS = 200
_IMAGE_DATA = re.compile(r"(data:image/[^;,\s]+;base64,)([A-Za-z0-9+/=_-]+)")


def configure_inference_logging() -> None:
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: "[REDACTED]"
            if key.lower() in {"extra_headers", "authorization", "api_key", "cookie", "password"}
            else sanitize(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    if isinstance(value, str):
        return _IMAGE_DATA.sub(lambda match: match[1] + match[2][:16] + "...[truncated]", value)
    return value


def log_event(event: str, *, level: int = logging.INFO, **fields: Any) -> None:
    payload = sanitize(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": logging.getLevelName(level),
            "event": event,
            **fields,
        }
    )
    if event == "llm.request":
        # sanitize creates a copy; the actual API request keeps complete prompts.
        for message in payload.get("params", {}).get("messages", []):
            content = message.get("content")
            if isinstance(content, str):
                message["content"] = prompt_preview(content)
            elif isinstance(content, list):
                for part in content:
                    if part.get("type") == "text" and isinstance(part.get("text"), str):
                        part["text"] = prompt_preview(part["text"])
    logger.log(
        level,
        json.dumps(payload, ensure_ascii=False, default=str),
    )


def prompt_preview(text: str) -> str:
    if len(text) <= PROMPT_PREVIEW_CHARS:
        return text
    return text[:PROMPT_PREVIEW_CHARS] + "...[truncated]"
