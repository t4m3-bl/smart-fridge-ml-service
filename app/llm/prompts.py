"""Load templates once; render named placeholders for every inference request."""

import re
from datetime import date
from pathlib import Path

from app.config import CurrentDate, LLMConfig

PLACEHOLDER = re.compile(r"\{\{\s*([^{}]+?)\s*\}\}")


def load_template(path: Path | None, inline: str, label: str) -> str:
    if path is None:
        text = inline
    else:
        try:
            text = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            raise ValueError(f"Cannot read {label} prompt file: {path}") from exc
    if not text.strip():
        raise ValueError(f"Empty {label} prompt")
    return text


class PromptTemplates:
    def __init__(self, config: LLMConfig):
        self.templates = (
            load_template(config.system_prompt_file, config.system_prompt, "system"),
            load_template(config.user_prompt_file, config.user_prompt, "user"),
        )
        self.variables = config.model_copy(deep=True).prompt_variables
        for label, template in zip(("system", "user"), self.templates):
            names = {match.group(1).strip() for match in PLACEHOLDER.finditer(template)}
            missing = names - self.variables.keys()
            if missing:
                raise ValueError(
                    f"Undefined {label} prompt variables: {', '.join(sorted(missing))}"
                )

    def render(self, today: date | None = None) -> tuple[str, str]:
        # One date per request, shared by both prompts, in the server's local timezone.
        today = today if today is not None else date.today()
        replacements = {}
        for name, value in self.variables.items():
            if isinstance(value, CurrentDate):
                replacements[name] = today.strftime(value.format)
            elif isinstance(value, list):
                replacements[name] = ", ".join(value)
            else:
                replacements[name] = str(value)
        # One pass: values containing template-like text are never evaluated again.
        # Literal JSON braces are untouched; this is not str.format or executable code.
        system, user = (
            PLACEHOLDER.sub(lambda match: replacements[match.group(1).strip()], template)
            for template in self.templates
        )
        return system, user
