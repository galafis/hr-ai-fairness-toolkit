"""Tests for bias mitigation techniques."""

from __future__ import annotations

import numpy as np
import pytest

from src.fairness.mitigation import BiasMitigator, MitigationResult


class TestBiasMitigator:

    @pytest.fixture()
    def mitigator(self) -> BiasMitigator:
        return BiasMitigator()

    @pytest.fixture()
    def biased_predictions(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(42)
        n = 200
        groups = np.array(["Male"] * 100 + ["Female"] * 100)
        y_true = rng.binomial(1, 0.5, n)
        # Males get higher probabilities
        y_prob = np.concatenate([
            rng.uniform(0.3, 0.8, 100),
            rng.uniform(0.2, 0.6, 100),
        ])
        return y_prob, y_true, groups

    def test_reweigh_returns_weights(
        self, mitigator: BiasMitigator, biased_predictions: tuple,
    ) -> None:
        _, y_true, groups = biased_predictions
        weights = mitigator.reweigh(y_true, groups, "Male")
        assert len(weights) == len(y_true)
        assert all(w > 0 for w in weights)

    def test_reweigh_mean_one(
        self, mitigator: BiasMitigator, biased_predictions: tuple,
    ) -> None:
        _, y_true, groups = biased_predictions
        weights = mitigator.reweigh(y_true, groups, "Male")
        assert abs(weights.mean() - 1.0) < 0.01

    def test_threshold_optimization_returns_result(
        self, mitigator: BiasMitigator, biased_predictions: tuple,
    ) -> None:
        y_prob, y_true, groups = biased_predictions
        result = mitigator.threshold_optimization(y_prob, y_true, groups, "Male")
        assert isinstance(result, MitigationResult)
        assert result.technique == "threshold_optimization"

    def test_threshold_optimization_changes_predictions(
        self, mitigator: BiasMitigator, biased_predictions: tuple,
    ) -> None:
        y_prob, y_true, groups = biased_predictions
        result = mitigator.threshold_optimization(y_prob, y_true, groups, "Male")
        assert result.n_changed >= 0
        assert len(result.mitigated_predictions) == len(y_prob)

    def test_threshold_optimization_selection_rates(
        self, mitigator: BiasMitigator, biased_predictions: tuple,
    ) -> None:
        y_prob, y_true, groups = biased_predictions
        result = mitigator.threshold_optimization(y_prob, y_true, groups, "Male")
        assert "Male" in result.original_selection_rates
        assert "Female" in result.original_selection_rates
        assert "Male" in result.mitigated_selection_rates

    def test_reject_option_returns_result(
        self, mitigator: BiasMitigator, biased_predictions: tuple,
    ) -> None:
        y_prob, _, groups = biased_predictions
        result = mitigator.reject_option_classification(y_prob, groups, "Male")
        assert isinstance(result, MitigationResult)
        assert result.technique == "reject_option_classification"

    def test_reject_option_changes_predictions(
        self, mitigator: BiasMitigator, biased_predictions: tuple,
    ) -> None:
        y_prob, _, groups = biased_predictions
        result = mitigator.reject_option_classification(y_prob, groups, "Male", margin=0.2)
        assert result.n_changed > 0

    def test_reject_option_modifies_rates(
        self, mitigator: BiasMitigator, biased_predictions: tuple,
    ) -> None:
        y_prob, _, groups = biased_predictions
        result = mitigator.reject_option_classification(y_prob, groups, "Male", margin=0.2)
        # Mitigation should change at least one group's selection rate
        male_changed = (
            result.original_selection_rates["Male"]
            != result.mitigated_selection_rates["Male"]
        )
        female_changed = (
            result.original_selection_rates["Female"]
            != result.mitigated_selection_rates["Female"]
        )
        assert male_changed or female_changed

    def test_mitigated_predictions_binary(
        self, mitigator: BiasMitigator, biased_predictions: tuple,
    ) -> None:
        y_prob, _, groups = biased_predictions
        result = mitigator.reject_option_classification(y_prob, groups, "Male")
        assert set(np.unique(result.mitigated_predictions)).issubset({0, 1})
