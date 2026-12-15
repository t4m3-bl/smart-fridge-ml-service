from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

import main
from app.config import LLMConfig, Settings


def test_environment_overrides(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text("LLM__MODEL=from-file\nIMAGE__SIZE=[640,480]\n", encoding="utf-8")
    monkeypatch.setenv("LLM__MODEL", "from-environment")
    monkeypatch.setenv("LLM__BASE_URL", "http://localhost:9000/v1")
    config = Settings(_env_file=env)
    assert config.llm.model == "from-environment"
    assert config.llm.base_url == "http://localhost:9000/v1"
    assert config.image.size == (640, 480)


def test_extra_body_cannot_override_model():
    with pytest.raises(ValidationError):
        LLMConfig(extra_body={"model": "unexpected"})


@pytest.mark.parametrize("name,expected", [("x-opencode-session", "x-opencode-session"), ("null", None)])
def test_header_settings_from_dotenv(tmp_path, name, expected):
    env = tmp_path / ".env"
    env.write_text(
        'LLM__EXTRA_HEADERS=\'{"User-Agent":"smart-fridge-ml-service/1.0"}\'\n'
        f"LLM__SESSION_HEADER_NAME={name}\n",
        encoding="utf-8",
    )
    config = Settings(_env_file=env)
    assert config.llm.extra_headers == {"User-Agent": "smart-fridge-ml-service/1.0"}
    assert config.llm.session_header_name == expected


async def test_fastapi_lifecycle_closes_clients(monkeypatch):
    storage, llm = AsyncMock(), AsyncMock()
    monkeypatch.setattr(main, "S3Storage", lambda config: storage)
    monkeypatch.setattr(main, "LLMClient", lambda config: llm)
    app = main.create_app(Settings(_env_file=None, grpc_bind="127.0.0.1:0"))
    async with app.router.lifespan_context(app):
        assert app.state.grpc_server is not None
        storage.aclose.assert_not_awaited()
    storage.aclose.assert_awaited_once()
    llm.aclose.assert_awaited_once()
