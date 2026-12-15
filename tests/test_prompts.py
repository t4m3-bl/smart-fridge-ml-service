from datetime import date

import pytest

from app.config import LLMConfig, Settings
from app.llm.prompts import PromptTemplates


def test_files_variables_json_and_dynamic_date(tmp_path):
    system = tmp_path / "system.txt"
    user = tmp_path / "user.txt"
    system.write_text("Дата: {{run_date}}; {{ categories }}", encoding="utf-8-sig")
    user.write_text('{{run_date}} {"name":null} {{language}} {{count}}', encoding="utf-8")
    prompts = PromptTemplates(
        LLMConfig(
            system_prompt_file=system,
            user_prompt_file=user,
            prompt_variables={
                "run_date": {"source": "current_date"},
                "categories": ["мясо", "овощи"],
                "language": "русский",
                "count": 2,
            },
        )
    )
    assert prompts.render(date(2026, 12, 2)) == (
        "Дата: 02.12.2026; мясо, овощи",
        '02.12.2026 {"name":null} русский 2',
    )
    assert prompts.render(date(2026, 12, 3))[0].startswith("Дата: 03.12.2026")
    system.unlink()  # Templates are cached until restart.
    assert prompts.render(date(2026, 12, 3))[0].startswith("Дата: 03.12.2026")


def test_inline_and_non_recursive_replacement():
    prompts = PromptTemplates(
        LLMConfig(
            system_prompt="{{literal}} {{day}}",
            user_prompt='{"name": "example"}',
            prompt_variables={
                "literal": "{{not_a_variable}}",
                "day": {"source": "current_date", "format": "%Y-%m-%d"},
            },
        )
    )
    assert prompts.render(date(2026, 12, 2)) == (
        "{{not_a_variable}} 2026-12-02",
        '{"name": "example"}',
    )


@pytest.mark.parametrize("template", ["{{missing}}", "{{ bad-name }}"])
def test_missing_variables_fail_at_initialization(template):
    with pytest.raises(ValueError, match="Undefined system prompt variables"):
        PromptTemplates(LLMConfig(system_prompt=template))


def test_missing_or_empty_file_does_not_fall_back(tmp_path):
    path = tmp_path / "missing.txt"
    with pytest.raises(ValueError, match="Cannot read system prompt file"):
        PromptTemplates(LLMConfig(system_prompt_file=path))
    path.write_text("  ", encoding="utf-8")
    with pytest.raises(ValueError, match="Empty system prompt"):
        PromptTemplates(LLMConfig(system_prompt_file=path))


def test_env_configuration(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "LLM__SYSTEM_PROMPT_FILE=prompts/example/SYSTEM_PROMPT.txt\n"
        "LLM__USER_PROMPT_FILE=prompts/example/USER_PROMPT.txt\n"
        'LLM__PROMPT_VARIABLES={"today":{"source":"current_date"},'
        '"categories":["мясо","другое"],"language":"русский"}\n',
        encoding="utf-8",
    )
    config = Settings(_env_file=env)
    system, user = PromptTemplates(config.llm).render(date(2026, 12, 2))
    assert "02.12.2026" in system
    assert "мясо, другое" in system
    assert '"name"' in user
