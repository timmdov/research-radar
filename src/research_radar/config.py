"""Explicit configuration for the small, local research demo."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

CATEGORIES = ("cs.AI", "cs.LG", "cs.CL")
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
# Default Gemini text model. The catalogue changes over time, so this is only a
# default: set LLM_MODEL to any current generateContent model. Verified against the
# live models list on 2026-12-07; the retired "gemini-2.5-flash" now returns 404.
DEFAULT_LLM_MODEL = "gemini-3.5-flash"


@dataclass(frozen=True)
class Settings:
    """Recorded demo settings; CPU execution keeps the lab setup portable."""

    sample_size: int = 75
    model: str = DEFAULT_MODEL
    revision: str = DEFAULT_REVISION
    seed: int = 42
    min_topic_size: int = 5
    data_dir: Path = Path("data")

    def __post_init__(self) -> None:
        if not 50 <= self.sample_size <= 100:
            raise ValueError("Sample size must be between 50 and 100 papers.")
        if not self.model.strip() or not self.revision.strip():
            raise ValueError("An embedding model and explicit revision are required.")
        if not 2 <= self.min_topic_size <= self.sample_size:
            raise ValueError("Minimum topic size must be between 2 and sample size.")
        if not 0 <= self.seed < 2**32:
            raise ValueError("Random seed must be a nonnegative 32-bit integer.")

    def parameters(self) -> dict:
        """Return replayable settings without machine-specific output paths."""
        return {
            "sample_size": self.sample_size,
            "model": self.model,
            "revision": self.revision,
            "seed": self.seed,
            "min_topic_size": self.min_topic_size,
        }

    @property
    def database_path(self) -> Path:
        """Local SQLite file; ignored by Git like the rest of ``data/``."""
        return self.data_dir / "research_radar.sqlite3"


@dataclass(frozen=True)
class LLMSettings:
    """LLM provider configuration for the weekly digest (Increment 4).

    The key is read from the environment and never stored in artifacts or logs.
    ``LLM_API_KEY`` is accepted as an alias for ``GEMINI_API_KEY`` because the
    local ``.env`` for this project uses ``LLM_API_KEY``.
    """

    provider: str = "gemini"
    model: str = DEFAULT_LLM_MODEL
    api_key: str | None = None
    base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    timeout_seconds: float = 60.0
    prompt_version: str = "digest-v1"

    def __post_init__(self) -> None:
        if self.provider != "gemini":
            raise ValueError("Only the 'gemini' provider is implemented.")
        if not self.model.strip():
            raise ValueError("An LLM model name is required.")
        if not self.base_url.strip():
            raise ValueError("An LLM base URL is required.")
        if self.timeout_seconds <= 0:
            raise ValueError("LLM timeout must be positive.")

    @property
    def configured(self) -> bool:
        """True when a nonempty credential is available."""
        return bool(self.api_key and self.api_key.strip())

    def metadata(self) -> dict:
        """Provenance for a digest; deliberately excludes the credential."""
        return {
            "provider": self.provider,
            "model": self.model,
            "prompt_version": self.prompt_version,
        }


def load_settings() -> Settings:
    """Read the local .env only when the application is explicitly started."""
    load_dotenv(Path(".env"), override=False)
    return Settings(
        sample_size=int(os.getenv("RESEARCH_RADAR_SAMPLE_SIZE", "75")),
        model=os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL),
        revision=os.getenv("EMBEDDING_REVISION", DEFAULT_REVISION),
        seed=int(os.getenv("RESEARCH_RADAR_SEED", "42")),
        min_topic_size=int(os.getenv("RESEARCH_RADAR_MIN_TOPIC_SIZE", "5")),
        data_dir=Path(os.getenv("RESEARCH_RADAR_DATA_DIR", "data")),
    )


def load_llm_settings() -> LLMSettings:
    """Build LLM settings from the environment; GEMINI_API_KEY wins over the alias."""
    load_dotenv(Path(".env"), override=False)
    key = os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY")
    return LLMSettings(
        provider=os.getenv("LLM_PROVIDER", "gemini").strip() or "gemini",
        model=os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL).strip() or DEFAULT_LLM_MODEL,
        api_key=key.strip() if key and key.strip() else None,
        base_url=os.getenv(
            "LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"
        ).strip()
        or "https://generativelanguage.googleapis.com/v1beta",
    )
