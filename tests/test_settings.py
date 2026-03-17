"""Tests for application settings."""

from __future__ import annotations

from src.config.settings import AppSettings, DataSettings, FairnessSettings, get_settings


class TestSettings:

    def test_get_settings_returns_app(self) -> None:
        settings = get_settings()
        assert isinstance(settings, AppSettings)

    def test_data_defaults(self) -> None:
        data = DataSettings()
        assert data.seed == 42
        assert data.num_employees == 5000
        assert data.bias_gender_boost == 0.15

    def test_fairness_defaults(self) -> None:
        f = FairnessSettings()
        assert f.disparate_impact_threshold == 0.80
        assert f.demographic_parity_threshold == 0.10

    def test_project_root_exists(self) -> None:
        settings = get_settings()
        assert settings.project_root.exists()

    def test_settings_singleton(self) -> None:
        s1 = get_settings()
        s2 = get_settings()
        assert s1 is s2

    def test_nested_settings(self) -> None:
        settings = get_settings()
        assert isinstance(settings.data, DataSettings)
        assert isinstance(settings.fairness, FairnessSettings)
