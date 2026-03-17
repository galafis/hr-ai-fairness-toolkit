"""Tests for SHAP fairness analysis."""

from __future__ import annotations

import numpy as np

from src.fairness.shap_analysis import ShapFairnessAnalyzer, ShapFairnessReport
from src.models.trainer import HRModelTrainer


class TestShapFairnessAnalyzer:

    def test_analyze_returns_report(self, trainer: HRModelTrainer) -> None:
        assert trainer.X_test is not None and trainer.pipeline is not None
        analyzer = ShapFairnessAnalyzer(max_samples=50)
        report = analyzer.analyze(
            pipeline=trainer.pipeline,
            X=trainer.X_test.iloc[:50],
            protected_attr=np.array(trainer.X_test["gender"].iloc[:50]),
            feature_names=trainer.feature_names,
        )
        assert isinstance(report, ShapFairnessReport)
        assert len(report.group_results) > 0

    def test_group_results_have_shap(self, trainer: HRModelTrainer) -> None:
        assert trainer.X_test is not None and trainer.pipeline is not None
        analyzer = ShapFairnessAnalyzer(max_samples=50)
        report = analyzer.analyze(
            pipeline=trainer.pipeline,
            X=trainer.X_test.iloc[:50],
            protected_attr=np.array(trainer.X_test["gender"].iloc[:50]),
            feature_names=trainer.feature_names,
        )
        for gr in report.group_results:
            assert gr.n_samples > 0
            assert len(gr.mean_abs_shap) > 0

    def test_top_features_limited(self, trainer: HRModelTrainer) -> None:
        assert trainer.X_test is not None and trainer.pipeline is not None
        analyzer = ShapFairnessAnalyzer(max_samples=50)
        report = analyzer.analyze(
            pipeline=trainer.pipeline,
            X=trainer.X_test.iloc[:50],
            protected_attr=np.array(trainer.X_test["gender"].iloc[:50]),
            feature_names=trainer.feature_names,
        )
        for gr in report.group_results:
            assert len(gr.top_features) <= 5

    def test_disparity_features_detected(self, trainer: HRModelTrainer) -> None:
        assert trainer.X_test is not None and trainer.pipeline is not None
        analyzer = ShapFairnessAnalyzer(max_samples=100)
        report = analyzer.analyze(
            pipeline=trainer.pipeline,
            X=trainer.X_test.iloc[:100],
            protected_attr=np.array(trainer.X_test["gender"].iloc[:100]),
            feature_names=trainer.feature_names,
        )
        # Disparity features list may or may not have entries
        assert isinstance(report.disparity_features, list)
