"""Fairness metrics computation for HR model auditing."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from loguru import logger


class FairnessStatus(str, Enum):
    """Pass/fail status for a fairness metric."""

    PASS = "pass"
    FAIL = "fail"
    WARNING = "warning"


@dataclass
class MetricResult:
    """Result for a single fairness metric."""

    metric_name: str
    value: float
    threshold: float
    status: FairnessStatus
    privileged_group: str
    unprivileged_group: str
    privileged_value: float
    unprivileged_value: float


@dataclass
class GroupStats:
    """Statistics for a demographic group."""

    group_name: str
    n_total: int
    n_positive: int
    selection_rate: float
    true_positive_rate: float
    false_positive_rate: float
    positive_predictive_value: float


@dataclass
class FairnessReport:
    """Complete fairness audit report."""

    protected_attribute: str
    metrics: list[MetricResult] = field(default_factory=list)
    group_stats: list[GroupStats] = field(default_factory=list)
    overall_pass: bool = True
    n_passed: int = 0
    n_failed: int = 0


class FairnessAuditor:
    """Compute fairness metrics for binary classification models."""

    def __init__(
        self,
        disparate_impact_threshold: float = 0.80,
        demographic_parity_threshold: float = 0.10,
        equal_opportunity_threshold: float = 0.10,
        equalized_odds_threshold: float = 0.10,
        predictive_parity_threshold: float = 0.10,
    ) -> None:
        self.di_threshold = disparate_impact_threshold
        self.dp_threshold = demographic_parity_threshold
        self.eo_threshold = equal_opportunity_threshold
        self.eod_threshold = equalized_odds_threshold
        self.pp_threshold = predictive_parity_threshold

    def _compute_group_stats(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        group_name: str,
    ) -> GroupStats:
        """Compute classification stats for a single group."""
        n = len(y_true)
        n_pos = int(y_pred.sum())
        sel_rate = float(n_pos / n) if n > 0 else 0.0

        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())

        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0

        return GroupStats(
            group_name=group_name,
            n_total=n,
            n_positive=n_pos,
            selection_rate=round(sel_rate, 4),
            true_positive_rate=round(tpr, 4),
            false_positive_rate=round(fpr, 4),
            positive_predictive_value=round(ppv, 4),
        )

    def audit(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        protected_attr: np.ndarray,
        privileged_group: str,
    ) -> FairnessReport:
        """Run complete fairness audit across all metrics."""
        groups = np.unique(protected_attr)
        logger.info(
            "Running fairness audit: privileged={}, groups={}",
            privileged_group, list(groups),
        )

        priv_mask = protected_attr == privileged_group
        priv_true = y_true[priv_mask]
        priv_pred = y_pred[priv_mask]
        priv_stats = self._compute_group_stats(priv_true, priv_pred, privileged_group)

        report = FairnessReport(protected_attribute=str(privileged_group))
        report.group_stats.append(priv_stats)

        for group in groups:
            if group == privileged_group:
                continue

            unpriv_mask = protected_attr == group
            unpriv_true = y_true[unpriv_mask]
            unpriv_pred = y_pred[unpriv_mask]
            unpriv_stats = self._compute_group_stats(unpriv_true, unpriv_pred, str(group))
            report.group_stats.append(unpriv_stats)

            # 1. Disparate Impact Ratio
            di = (
                unpriv_stats.selection_rate / priv_stats.selection_rate
                if priv_stats.selection_rate > 0 else 0.0
            )
            di_status = FairnessStatus.PASS if di >= self.di_threshold else FairnessStatus.FAIL
            report.metrics.append(MetricResult(
                metric_name="disparate_impact",
                value=round(di, 4),
                threshold=self.di_threshold,
                status=di_status,
                privileged_group=privileged_group,
                unprivileged_group=str(group),
                privileged_value=priv_stats.selection_rate,
                unprivileged_value=unpriv_stats.selection_rate,
            ))

            # 2. Demographic Parity Difference
            dp_diff = abs(priv_stats.selection_rate - unpriv_stats.selection_rate)
            dp_status = (
                FairnessStatus.PASS if dp_diff <= self.dp_threshold
                else FairnessStatus.FAIL
            )
            report.metrics.append(MetricResult(
                metric_name="demographic_parity_difference",
                value=round(dp_diff, 4),
                threshold=self.dp_threshold,
                status=dp_status,
                privileged_group=privileged_group,
                unprivileged_group=str(group),
                privileged_value=priv_stats.selection_rate,
                unprivileged_value=unpriv_stats.selection_rate,
            ))

            # 3. Equal Opportunity Difference
            eo_diff = abs(priv_stats.true_positive_rate - unpriv_stats.true_positive_rate)
            eo_status = (
                FairnessStatus.PASS if eo_diff <= self.eo_threshold
                else FairnessStatus.FAIL
            )
            report.metrics.append(MetricResult(
                metric_name="equal_opportunity_difference",
                value=round(eo_diff, 4),
                threshold=self.eo_threshold,
                status=eo_status,
                privileged_group=privileged_group,
                unprivileged_group=str(group),
                privileged_value=priv_stats.true_positive_rate,
                unprivileged_value=unpriv_stats.true_positive_rate,
            ))

            # 4. Equalized Odds Difference
            fpr_diff = abs(priv_stats.false_positive_rate - unpriv_stats.false_positive_rate)
            tpr_diff = eo_diff
            eod = max(fpr_diff, tpr_diff)
            eod_status = (
                FairnessStatus.PASS if eod <= self.eod_threshold
                else FairnessStatus.FAIL
            )
            report.metrics.append(MetricResult(
                metric_name="equalized_odds_difference",
                value=round(eod, 4),
                threshold=self.eod_threshold,
                status=eod_status,
                privileged_group=privileged_group,
                unprivileged_group=str(group),
                privileged_value=priv_stats.true_positive_rate,
                unprivileged_value=unpriv_stats.true_positive_rate,
            ))

            # 5. Predictive Parity Difference
            pp_diff = abs(
                priv_stats.positive_predictive_value - unpriv_stats.positive_predictive_value
            )
            pp_status = (
                FairnessStatus.PASS if pp_diff <= self.pp_threshold
                else FairnessStatus.FAIL
            )
            report.metrics.append(MetricResult(
                metric_name="predictive_parity_difference",
                value=round(pp_diff, 4),
                threshold=self.pp_threshold,
                status=pp_status,
                privileged_group=privileged_group,
                unprivileged_group=str(group),
                privileged_value=priv_stats.positive_predictive_value,
                unprivileged_value=unpriv_stats.positive_predictive_value,
            ))

        report.n_passed = sum(1 for m in report.metrics if m.status == FairnessStatus.PASS)
        report.n_failed = sum(1 for m in report.metrics if m.status == FairnessStatus.FAIL)
        report.overall_pass = report.n_failed == 0
        logger.info(
            "Fairness audit complete: {}/{} passed",
            report.n_passed, len(report.metrics),
        )
        return report

    def compute_calibration(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        protected_attr: np.ndarray,
        n_bins: int = 10,
    ) -> dict[str, list[dict[str, float]]]:
        """Compute calibration curves per demographic group."""
        result: dict[str, list[dict[str, float]]] = {}
        for group in np.unique(protected_attr):
            mask = protected_attr == group
            g_true = y_true[mask]
            g_prob = y_prob[mask]
            bins = np.linspace(0, 1, n_bins + 1)
            calibration: list[dict[str, float]] = []
            for i in range(n_bins):
                in_bin = (g_prob >= bins[i]) & (g_prob < bins[i + 1])
                if in_bin.sum() > 0:
                    calibration.append({
                        "bin_center": round((bins[i] + bins[i + 1]) / 2, 2),
                        "mean_predicted": round(float(g_prob[in_bin].mean()), 4),
                        "mean_actual": round(float(g_true[in_bin].mean()), 4),
                        "count": int(in_bin.sum()),
                    })
            result[str(group)] = calibration
        return result
