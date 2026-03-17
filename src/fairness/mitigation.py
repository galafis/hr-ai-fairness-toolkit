"""Bias mitigation techniques for HR models."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from loguru import logger


@dataclass
class MitigationResult:
    """Result of applying a bias mitigation technique."""

    technique: str
    original_predictions: np.ndarray
    mitigated_predictions: np.ndarray
    original_selection_rates: dict[str, float] = field(default_factory=dict)
    mitigated_selection_rates: dict[str, float] = field(default_factory=dict)
    n_changed: int = 0


class BiasMitigator:
    """Apply bias mitigation techniques to model predictions."""

    def reweigh(
        self,
        y_true: np.ndarray,
        protected_attr: np.ndarray,
        privileged_group: str,
    ) -> np.ndarray:
        """Compute sample weights to equalize selection rates across groups.

        Pre-processing technique: adjusts training sample weights so that
        P(Y=1|A=a) is equal for all groups a.
        """
        logger.info("Computing reweighing sample weights")
        n = len(y_true)
        groups = np.unique(protected_attr)
        weights = np.ones(n, dtype=float)

        overall_pos_rate = y_true.mean()
        overall_neg_rate = 1 - overall_pos_rate

        for group in groups:
            mask = protected_attr == group
            group_size = mask.sum()
            group_fraction = group_size / n

            pos_mask = mask & (y_true == 1)
            neg_mask = mask & (y_true == 0)

            pos_count = pos_mask.sum()
            neg_count = neg_mask.sum()

            if pos_count > 0:
                w_pos = (overall_pos_rate * group_fraction) / (pos_count / n)
                weights[pos_mask] = w_pos
            if neg_count > 0:
                w_neg = (overall_neg_rate * group_fraction) / (neg_count / n)
                weights[neg_mask] = w_neg

        # Normalize to mean 1
        result: np.ndarray = weights / weights.mean()
        logger.info(
            "Reweighing complete: weight range [{:.3f}, {:.3f}]",
            result.min(), result.max(),
        )
        return result

    def threshold_optimization(
        self,
        y_prob: np.ndarray,
        y_true: np.ndarray,
        protected_attr: np.ndarray,
        privileged_group: str,
    ) -> MitigationResult:
        """Find per-group thresholds that equalize true positive rates.

        Post-processing technique: adjusts decision thresholds per group
        to achieve equal opportunity.
        """
        logger.info("Running threshold optimization")
        groups = np.unique(protected_attr)

        # Compute target TPR (privileged group's TPR at 0.5)
        priv_mask = protected_attr == privileged_group
        priv_pred = (y_prob[priv_mask] >= 0.5).astype(int)
        priv_tp = ((y_true[priv_mask] == 1) & (priv_pred == 1)).sum()
        priv_pos = (y_true[priv_mask] == 1).sum()
        target_tpr = priv_tp / priv_pos if priv_pos > 0 else 0.5

        original_preds = (y_prob >= 0.5).astype(int)
        mitigated_preds = original_preds.copy()

        for group in groups:
            if group == privileged_group:
                continue

            mask = protected_attr == group
            best_threshold = 0.5
            best_tpr_diff = float("inf")

            for t in np.arange(0.1, 0.9, 0.01):
                g_pred = (y_prob[mask] >= t).astype(int)
                g_tp = ((y_true[mask] == 1) & (g_pred == 1)).sum()
                g_pos = (y_true[mask] == 1).sum()
                g_tpr = g_tp / g_pos if g_pos > 0 else 0.0
                diff = abs(g_tpr - target_tpr)
                if diff < best_tpr_diff:
                    best_tpr_diff = diff
                    best_threshold = t

            mitigated_preds[mask] = (y_prob[mask] >= best_threshold).astype(int)
            logger.debug("Group {}: optimal threshold={:.2f}", group, best_threshold)

        # Compute selection rates
        orig_rates: dict[str, float] = {}
        mit_rates: dict[str, float] = {}
        for group in groups:
            mask = protected_attr == group
            orig_rates[str(group)] = round(float(original_preds[mask].mean()), 4)
            mit_rates[str(group)] = round(float(mitigated_preds[mask].mean()), 4)

        n_changed = int((original_preds != mitigated_preds).sum())
        logger.info("Threshold optimization: {} predictions changed", n_changed)

        return MitigationResult(
            technique="threshold_optimization",
            original_predictions=original_preds,
            mitigated_predictions=mitigated_preds,
            original_selection_rates=orig_rates,
            mitigated_selection_rates=mit_rates,
            n_changed=n_changed,
        )

    def reject_option_classification(
        self,
        y_prob: np.ndarray,
        protected_attr: np.ndarray,
        privileged_group: str,
        margin: float = 0.15,
    ) -> MitigationResult:
        """Flip predictions near the decision boundary for disadvantaged groups.

        Post-processing technique: in the uncertainty region [0.5-margin, 0.5+margin],
        flip negative predictions for unprivileged groups and positive predictions
        for privileged groups.
        """
        logger.info("Running reject option classification (margin={:.2f})", margin)
        original_preds = (y_prob >= 0.5).astype(int)
        mitigated_preds = original_preds.copy()

        uncertain = (y_prob >= (0.5 - margin)) & (y_prob <= (0.5 + margin))

        for i in range(len(y_prob)):
            if not uncertain[i]:
                continue
            if protected_attr[i] != privileged_group and original_preds[i] == 0:
                mitigated_preds[i] = 1
            elif protected_attr[i] == privileged_group and original_preds[i] == 1:
                mitigated_preds[i] = 0

        groups = np.unique(protected_attr)
        orig_rates: dict[str, float] = {}
        mit_rates: dict[str, float] = {}
        for group in groups:
            mask = protected_attr == group
            orig_rates[str(group)] = round(float(original_preds[mask].mean()), 4)
            mit_rates[str(group)] = round(float(mitigated_preds[mask].mean()), 4)

        n_changed = int((original_preds != mitigated_preds).sum())
        logger.info("Reject option: {} predictions changed", n_changed)

        return MitigationResult(
            technique="reject_option_classification",
            original_predictions=original_preds,
            mitigated_predictions=mitigated_preds,
            original_selection_rates=orig_rates,
            mitigated_selection_rates=mit_rates,
            n_changed=n_changed,
        )
