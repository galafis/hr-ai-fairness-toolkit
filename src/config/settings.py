"""Application settings with Pydantic BaseSettings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings


class DataSettings(BaseSettings):
    """Data generation settings."""

    seed: int = 42
    num_employees: int = 5000
    bias_gender_boost: float = 0.15
    bias_ethnicity_boost: float = 0.10
    bias_referral_boost: float = 0.08

    model_config = {"env_prefix": "DATA_"}


class FairnessSettings(BaseSettings):
    """Fairness audit thresholds."""

    disparate_impact_threshold: float = 0.80
    demographic_parity_threshold: float = 0.10
    equal_opportunity_threshold: float = 0.10
    equalized_odds_threshold: float = 0.10
    predictive_parity_threshold: float = 0.10

    model_config = {"env_prefix": "FAIRNESS_"}


class APISettings(BaseSettings):
    """API configuration."""

    host: str = "0.0.0.0"
    port: int = 8000
    title: str = "HR AI Fairness Toolkit"

    model_config = {"env_prefix": "API_"}


class AppSettings(BaseSettings):
    """Root application settings."""

    project_root: Path = Path(__file__).resolve().parent.parent.parent
    data: DataSettings = DataSettings()
    fairness: FairnessSettings = FairnessSettings()
    api: APISettings = APISettings()

    model_config = {"env_prefix": "APP_"}


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached singleton settings."""
    return AppSettings()
