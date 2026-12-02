import re
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ProductInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str = Field(min_length=1)
    category: str = Field(min_length=1)
    production_date: str | None
    expiry_date: str | None

    @field_validator("production_date", "expiry_date")
    @classmethod
    def validate_date(cls, value: str | None) -> str | None:
        if value is not None:
            if not re.fullmatch(r"[0-9]{2}\.[0-9]{2}\.[0-9]{4}", value):
                raise ValueError("Expected dd.mm.yyyy or null")
            datetime.strptime(value, "%d.%m.%Y")
        return value
