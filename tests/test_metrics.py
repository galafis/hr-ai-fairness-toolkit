"""Tests for fairness metrics."""

from __future__ import annotations

import numpy as np
import pytest

from src.fairness.metrics import FairnessAuditor, FairnessReport, FairnessStatus


class TestFairnessAuditor:

    @pytest.fixture()
    def auditor(self) -> FairnessAuditor:
        return FairnessAuditor()

    @pytest.fixture()
    def fair_data(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Data with equal selection rates across groups."""
        rng = np.random.default_rng(42)
        n = 200
        y_true = rng.binomial(1, 0.5, n)
        y_pred = y_true.copy()
        # Introduce small noise
        flip = rng.choice(n, size=10, replace=False)
        y_pred[flip] = 1 - y_pred[flip]
        groups = np.array(["A"] * 100 + ["B"] * 100)
        return y_true, y_pred, groups

    @pytest.fixture()
    def biased_data(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Data with significantly different selection rates."""
        y_true = np.array([1] * 50 + [0] * 50 + [1] * 50 + [0] * 50)
        y_pred = np.array([1] * 45 + [0] * 55 + [1] * 25 + [0] * 75)
        groups = np.array(["Privileged"] * 100 + ["Unprivileged"] * 100)
        return y_true, y_pred, groups

    def test_audit_returns_report(
        self, auditor: FairnessAuditor, fair_data: tuple,
    ) -> None:
        y_true, y_pred, groups = fair_data
        report = auditor.audit(y_true, y_pred, groups, "A")
        assert isinstance(report, FairnessReport)
        assert len(report.metrics) > 0

    def test_fair_data_passes(
        self, auditor: FairnessAuditor, fair_data: tuple,
    ) -> None:
        y_true, y_pred, groups = fair_data
        report = auditor.audit(y_true, y_pred, groups, "A")
        # Most metrics should pass for fair data
        assert report.n_passed > 0

    def test_biased_data_fails(
        self, auditor: FairnessAuditor, biased_data: tuple,
    ) -> None:
        y_true, y_pred, groups = biased_data
        report = auditor.audit(y_true, y_pred, groups, "Privileged")
        assert report.n_failed > 0
        assert report.overall_pass is False

    def test_disparate_impact_computed(
        self, auditor: FairnessAuditor, biased_data: tuple,
    ) -> None:
        y_true, y_pred, groups = biased_data
        report = auditor.audit(y_true, y_pred, groups, "Privileged")
        di_metrics = [m for m in report.metrics if m.metric_name == "disparate_impact"]
        assert len(di_metrics) > 0
        assert di_metrics[0].value < 0.80  # biased → fails 80% rule

    def test_equal_opportunity_computed(
        self, auditor: FairnessAuditor, biased_data: tuple,
    ) -> None:
        y_true, y_pred, groups = biased_data
        report = auditor.audit(y_true, y_pred, groups, "Privileged")
        eo_metrics = [m for m in report.metrics if m.metric_name == "equal_opportunity_difference"]
        assert len(eo_metrics) > 0

    def test_group_stats_populated(
        self, auditor: FairnessAuditor, biased_data: tuple,
    ) -> None:
        y_true, y_pred, groups = biased_data
        report = auditor.audit(y_true, y_pred, groups, "Privileged")
        assert len(report.group_stats) == 2
        for g in report.group_stats:
            assert g.n_total > 0
            assert 0.0 <= g.selection_rate <= 1.0

    def test_multiple_groups(self, auditor: FairnessAuditor) -> None:
        y_true = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
        y_pred = np.array([1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0])
        groups = np.array(["A", "A", "A", "A", "B", "B", "B", "B", "C", "C", "C", "C"])
        report = auditor.audit(y_true, y_pred, groups, "A")
        # Should have metrics for B vs A and C vs A
        assert len(report.metrics) == 10  # 5 metrics × 2 unprivileged groups

    def test_calibration(self, auditor: FairnessAuditor) -> None:
        rng = np.random.default_rng(42)
        y_true = rng.binomial(1, 0.5, 200)
        y_prob = rng.uniform(0, 1, 200)
        groups = np.array(["A"] * 100 + ["B"] * 100)
        cal = auditor.compute_calibration(y_true, y_prob, groups)
        assert "A" in cal
        assert "B" in cal
        assert len(cal["A"]) > 0

    def test_metric_status_types(
        self, auditor: FairnessAuditor, biased_data: tuple,
    ) -> None:
        y_true, y_pred, groups = biased_data
        report = auditor.audit(y_true, y_pred, groups, "Privileged")
        for m in report.metrics:
            assert m.status in (FairnessStatus.PASS, FairnessStatus.FAIL, FairnessStatus.WARNING)

    def test_n_passed_n_failed_sum(
        self, auditor: FairnessAuditor, biased_data: tuple,
    ) -> None:
        y_true, y_pred, groups = biased_data
        report = auditor.audit(y_true, y_pred, groups, "Privileged")
        assert report.n_passed + report.n_failed == len(report.metrics)
