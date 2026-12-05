"""Central configuration using Pydantic Settings."""

from pathlib import Path
from typing import Optional

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with deterministic defaults and env overrides."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Reproducibility & artifacts
    random_seed: int = Field(default=42, ge=0)
    artifact_dir: Path = Field(
        default=Path("artifacts"),
        validation_alias=AliasChoices("MODEL_ARTIFACT_DIR", "ARTIFACT_DIR"),
    )
    model_filename: str = "cqr_valuation_engine.joblib"
    benchmark_report_filename: str = "benchmark_report.json"

    # Valuation & Conformal Calibration defaults
    default_confidence_level: float = Field(default=0.90, gt=0.0, lt=1.0)
    min_mondrian_group_samples: int = Field(default=30, ge=5)

    # Dataset sizes
    n_synthetic_bonds: int = Field(default=12000, ge=500)
    n_stress_bonds: int = Field(default=2000, ge=100)

    # Caching (optional Redis with automatic in-memory fallback)
    redis_url: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("REDIS_URL", "YUBI_REDIS_URL"),
    )
    cache_ttl_seconds: int = Field(default=300, ge=1)
    cache_max_size: int = Field(default=10000, ge=1)

    # Async micro-batching
    batch_window_ms: float = Field(default=8.0, gt=0.0)
    max_batch_size: int = Field(default=64, ge=1)
    max_api_batch_items: int = Field(default=5000, ge=1)

    log_level: str = "INFO"

    @property
    def model_path(self) -> Path:
        """Full path to serialized CQR valuation model artifact."""
        return self.artifact_dir / self.model_filename

    @property
    def benchmark_report_path(self) -> Path:
        """Full path to JSON evaluation and benchmark report."""
        return self.artifact_dir / self.benchmark_report_filename


settings = Settings()
