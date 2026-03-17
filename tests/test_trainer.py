"""Tests for the model trainer."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.trainer import HRModelTrainer


class TestHRModelTrainer:

    def test_train_returns_result(self, hiring_df: pd.DataFrame) -> None:
        t = HRModelTrainer(seed=42)
        result = t.train(hiring_df, target_col="hired")
        assert result.model_name == "random_forest"
        assert 0.0 < result.accuracy <= 1.0
        assert 0.0 < result.roc_auc <= 1.0

    def test_logistic_regression(self, hiring_df: pd.DataFrame) -> None:
        t = HRModelTrainer(seed=42)
        result = t.train(hiring_df, target_col="hired", model_type="logistic_regression")
        assert result.model_name == "logistic_regression"
        assert result.accuracy > 0.0

    def test_predict_returns_probabilities(self, trainer: HRModelTrainer) -> None:
        assert trainer.X_test is not None
        probs = trainer.predict(trainer.X_test)
        assert len(probs) == len(trainer.X_test)
        assert all(0.0 <= p <= 1.0 for p in probs)

    def test_predict_labels(self, trainer: HRModelTrainer) -> None:
        assert trainer.X_test is not None
        labels = trainer.predict_labels(trainer.X_test)
        assert set(np.unique(labels)).issubset({0, 1})

    def test_save_and_load(self, trainer: HRModelTrainer) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.joblib"
            trainer.save(path)
            assert path.exists()

            new_trainer = HRModelTrainer()
            new_trainer.load(path)
            assert new_trainer.pipeline is not None

    def test_unknown_model_type_raises(self, hiring_df: pd.DataFrame) -> None:
        t = HRModelTrainer()
        with pytest.raises(ValueError, match="Unknown model_type"):
            t.train(hiring_df, target_col="hired", model_type="unknown")

    def test_predict_without_training_raises(self) -> None:
        t = HRModelTrainer()
        with pytest.raises(RuntimeError, match="not trained"):
            t.predict(pd.DataFrame({"a": [1]}))

    def test_feature_names_populated(self, trainer: HRModelTrainer) -> None:
        assert len(trainer.feature_names) > 0
