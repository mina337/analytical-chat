from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = PROJECT_ROOT / "config.toml"
PROVIDERS = ("anthropic", "openai", "offline")
DEFAULT_MODELS = {"anthropic": "claude-sonnet-5-5", "openai": "gpt-4.1", "offline": ""}


@dataclass(frozen=True)
class LLMConfig:
    provider: str = "offline"
    model: str = ""
    api_key: str = ""
    base_url: str | None = None

    @property
    def usable(self) -> bool:
        return self.provider == "offline" or bool(self.api_key)


@dataclass(frozen=True)
class AppConfig:
    passcode: str = ""


def load_app_config(path: Path = CONFIG_FILE) -> AppConfig:
    """Reads the [app] section of config.toml; an empty passcode leaves the app open."""
    return AppConfig(passcode=str(_read(path).get("app", {}).get("passcode", "")))


def load_llm_config(path: Path = CONFIG_FILE) -> LLMConfig:
    """Reads the [llm] section of config.toml; a missing file or missing key means the offline planner."""
    section = _read(path).get("llm", {})
    provider = section.get("provider", "offline")
    if provider not in PROVIDERS:
        raise ValueError(f"config.toml: llm.provider must be one of {', '.join(PROVIDERS)}, got '{provider}'")
    config = LLMConfig(
        provider=provider,
        model=section.get("model") or DEFAULT_MODELS[provider],
        api_key=section.get("api_key", ""),
        base_url=section.get("base_url") or None,
    )
    return config if config.usable else LLMConfig()


def read_config(path: Path = CONFIG_FILE) -> dict:
    """Any TOML file as a dict; a missing file is empty."""
    return _read(path)


def _read(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("rb") as handle:
        return tomllib.load(handle)
