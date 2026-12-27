"""Server-only limits and trusted destinations. No settings come from request URLs."""

import os
import re
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from ..answer import strict_json
from ..models import KEY_ENV, ModelConfig, sensitive

ALIAS = r"^[a-z][a-z0-9_-]{0,39}$"


class Provider(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    endpoint: str = Field(max_length=512)

    def config(self) -> ModelConfig:
        # An attempt is the unit of the service budget. No automatic retries.
        return ModelConfig(
            name=self.name, endpoint=self.endpoint, max_response_bytes=16384
        )


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)
    database: Path = Path("data/echoshift.sqlite3")
    workers: int = Field(2, ge=1, le=8)
    max_pending: int = Field(16, ge=1, le=256)
    max_samples: int = Field(100, ge=2, le=500)
    max_turns: int = Field(48, ge=6, le=128)
    max_calls: int = Field(500, ge=1, le=5000)
    providers: dict[str, Provider] = Field(default_factory=dict)
    paid_token: Optional[SecretStr] = None

    @model_validator(mode="after")
    def check_providers(self):
        token = self.paid_token.get_secret_value() if self.paid_token else ""
        if self.paid_token is not None and (
            len(token) < 32
            or not token.isascii()
            or not token.isprintable()
            or " " in token
            or token == os.getenv(KEY_ENV)
        ):
            raise ValueError("invalid paid authorization")
        for alias, provider in self.providers.items():
            provider.config()  # M4 enforces HTTPS and forbids URL credentials.
            if (
                alias == "mock"
                or not re.fullmatch(ALIAS, alias)
                or sensitive(alias)
                or token
                and any(token in s for s in (alias, provider.name, provider.endpoint))
            ):
                raise ValueError("invalid provider configuration")
        return self

    @classmethod
    def from_env(cls):
        try:
            options = {}
            for key in cls.model_fields:
                value = os.getenv("ECHOSHIFT_" + key.upper())
                if value is not None:
                    options[key] = strict_json(value) if key == "providers" else value
            return cls(**options)
        except (TypeError, ValueError, RecursionError):
            raise ValueError("invalid EchoShift configuration") from None
