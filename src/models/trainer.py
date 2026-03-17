"""Model training for HR hiring/promotion prediction."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "age", "years_experience", "performance_score", "interview_score",
    "technical_score", "leadership_score",
]
CATEGORICAL_FEATURES = ["gender", "ethnicity", "department", "education_level"]
BINARY_FEATURES = ["referral", "internal_candidate"]


@dataclass
class TrainingResult:
    """Result of a model training run."""

    model_name: str
    accuracy: float
    f1: float
    roc_auc: float
    feature_names: list[str] = field(default_factory=list)


class HRModelTrainer:
    """Train classification models for HR decisions."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.pipeline: Pipeline | None = None
        self.feature_names: list[str] = []
        self.target_col: str = ""
        self.X_train: pd.DataFrame | None = None
        self.X_test: pd.DataFrame | None = None
        self.y_train: pd.Series | None = None
        self.y_test: pd.Series | None = None

    def _build_preprocessor(
        self,
        numeric_cols: list[str],
        categorical_cols: list[str],
        binary_cols: list[str],
    ) -> ColumnTransformer:
        """Build column transformer for feature preprocessing."""
        transformers = [
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(drop="if_binary", sparse_output=False, handle_unknown="ignore"),
             categorical_cols),
        ]
        if binary_cols:
            transformers.append(("bin", "passthrough", binary_cols))
        return ColumnTransformer(transformers, remainder="drop")

    def train(
        self,
        df: pd.DataFrame,
        target_col: str,
        model_type: str = "random_forest",
        numeric_cols: list[str] | None = None,
        categorical_cols: list[str] | None = None,
        binary_cols: list[str] | None = None,
    ) -> TrainingResult:
        """Train a model on the given dataset."""
        self.target_col = target_col
        num_cols = numeric_cols or [c for c in NUMERIC_FEATURES if c in df.columns]
        cat_cols = categorical_cols or [c for c in CATEGORICAL_FEATURES if c in df.columns]
        bin_cols = binary_cols or [c for c in BINARY_FEATURES if c in df.columns]

        feature_cols = num_cols + cat_cols + bin_cols
        self.feature_names = feature_cols

        X = df[feature_cols]
        y = df[target_col]

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.25, random_state=self.seed, stratify=y,
        )

        preprocessor = self._build_preprocessor(num_cols, cat_cols, bin_cols)

        if model_type == "logistic_regression":
            model = LogisticRegression(
                max_iter=1000, random_state=self.seed, class_weight="balanced",
            )
        elif model_type == "random_forest":
            model = RandomForestClassifier(
                n_estimators=100, max_depth=10, random_state=self.seed,
                class_weight="balanced", n_jobs=-1,
            )
        else:
            msg = f"Unknown model_type: {model_type}"
            raise ValueError(msg)

        self.pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", model),
        ])

        logger.info("Training {} on {} samples", model_type, len(self.X_train))
        self.pipeline.fit(self.X_train, self.y_train)

        y_pred = self.pipeline.predict(self.X_test)
        y_prob = self.pipeline.predict_proba(self.X_test)[:, 1]

        result = TrainingResult(
            model_name=model_type,
            accuracy=round(float(accuracy_score(self.y_test, y_pred)), 4),
            f1=round(float(f1_score(self.y_test, y_pred, zero_division=0)), 4),
            roc_auc=round(float(roc_auc_score(self.y_test, y_prob)), 4),
            feature_names=feature_cols,
        )
        logger.info(
            "Model trained: acc={}, f1={}, auc={}",
            result.accuracy, result.f1, result.roc_auc,
        )
        return result

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return predicted probabilities."""
        if self.pipeline is None:
            msg = "Model not trained yet"
            raise RuntimeError(msg)
        result: np.ndarray = self.pipeline.predict_proba(X)[:, 1]
        return result

    def predict_labels(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Return binary predictions at given threshold."""
        probs = self.predict(X)
        return (probs >= threshold).astype(int)

    def save(self, path: Path) -> None:
        """Save trained pipeline to disk."""
        if self.pipeline is None:
            msg = "No model to save"
            raise RuntimeError(msg)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path)
        logger.info("Model saved to {}", path)

    def load(self, path: Path) -> None:
        """Load trained pipeline from disk."""
        self.pipeline = joblib.load(path)
        logger.info("Model loaded from {}", path)
