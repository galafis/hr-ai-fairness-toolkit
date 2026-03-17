"""SHAP-based fairness analysis by demographic group."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import shap
from loguru import logger
from sklearn.pipeline import Pipeline


@dataclass
class GroupShapResult:
    """SHAP analysis result for a demographic group."""

    group_name: str
    n_samples: int
    mean_abs_shap: dict[str, float] = field(default_factory=dict)
    top_features: list[str] = field(default_factory=list)


@dataclass
class ShapFairnessReport:
    """Report of SHAP disparities across groups."""

    protected_attribute: str
    group_results: list[GroupShapResult] = field(default_factory=list)
    disparity_features: list[dict[str, object]] = field(default_factory=list)


class ShapFairnessAnalyzer:
    """Analyze SHAP value disparities across demographic groups."""

    def __init__(self, max_samples: int = 500) -> None:
        self.max_samples = max_samples

    def analyze(
        self,
        pipeline: Pipeline,
        X: pd.DataFrame,
        protected_attr: np.ndarray,
        feature_names: list[str],
    ) -> ShapFairnessReport:
        """Compute SHAP values and compare across demographic groups."""
        logger.info("Running SHAP fairness analysis")

        preprocessor = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["classifier"]

        # Transform data
        n_samples = min(self.max_samples, len(X))
        X_sample = X.iloc[:n_samples]
        attr_sample = protected_attr[:n_samples]
        X_transformed = preprocessor.transform(X_sample)

        # Get transformed feature names
        transformed_names = self._get_transformed_names(preprocessor, feature_names)

        # Compute SHAP values
        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_transformed)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # positive class
        except Exception:
            logger.warning("TreeExplainer failed, using LinearExplainer or KernelExplainer")
            try:
                explainer = shap.LinearExplainer(model, X_transformed)
                shap_values = explainer.shap_values(X_transformed)
            except Exception:
                bg = shap.sample(X_transformed, min(50, len(X_transformed)))
                explainer = shap.KernelExplainer(model.predict_proba, bg)
                raw_values = explainer.shap_values(X_transformed)
                shap_values = raw_values[1] if isinstance(raw_values, list) else raw_values

        # Ensure 2D array
        if shap_values.ndim == 1:
            shap_values = shap_values.reshape(1, -1)

        # Truncate feature names to match SHAP columns
        n_cols = shap_values.shape[1]
        if len(transformed_names) > n_cols:
            transformed_names = transformed_names[:n_cols]
        elif len(transformed_names) < n_cols:
            transformed_names.extend(
                [f"feature_{i}" for i in range(len(transformed_names), n_cols)]
            )

        report = ShapFairnessReport(protected_attribute="demographic_group")

        groups = np.unique(attr_sample)
        group_mean_shap: dict[str, dict[str, float]] = {}

        for group in groups:
            mask = attr_sample == group
            group_shap = np.abs(shap_values[mask])
            mean_abs = np.array(group_shap.mean(axis=0)).flatten()

            mean_dict: dict[str, float] = {}
            for i, name in enumerate(transformed_names):
                if i < len(mean_abs):
                    mean_dict[name] = round(float(mean_abs[i]), 6)

            sorted_features = sorted(mean_dict, key=mean_dict.get, reverse=True)  # type: ignore[arg-type]
            top_5 = sorted_features[:5]

            result = GroupShapResult(
                group_name=str(group),
                n_samples=int(mask.sum()),
                mean_abs_shap=mean_dict,
                top_features=top_5,
            )
            report.group_results.append(result)
            group_mean_shap[str(group)] = mean_dict

        # Find features with large SHAP disparity across groups
        report.disparity_features = self._find_disparities(group_mean_shap, transformed_names)

        logger.info(
            "SHAP fairness analysis complete: {} groups, {} disparity features",
            len(groups), len(report.disparity_features),
        )
        return report

    def _get_transformed_names(
        self,
        preprocessor: object,
        original_names: list[str],
    ) -> list[str]:
        """Extract feature names from fitted ColumnTransformer."""
        try:
            get_names = getattr(preprocessor, "get_feature_names_out", None)
            if get_names is not None:
                names: list[str] = list(get_names())
                return names
            return original_names
        except Exception:
            return original_names

    def _find_disparities(
        self,
        group_shap: dict[str, dict[str, float]],
        feature_names: list[str],
    ) -> list[dict[str, object]]:
        """Identify features with significant SHAP value differences across groups."""
        disparities: list[dict[str, object]] = []
        groups = list(group_shap.keys())

        for feat in feature_names:
            values = [group_shap[g].get(feat, 0.0) for g in groups]
            if max(values) == 0:
                continue
            spread = max(values) - min(values)
            mean_val = np.mean(values)
            if float(mean_val) > 0 and spread / float(mean_val) > 0.3:
                disparities.append({
                    "feature": feat,
                    "spread": round(spread, 6),
                    "relative_spread": round(spread / mean_val, 4),
                    "max_group": groups[int(np.argmax(values))],
                    "min_group": groups[int(np.argmin(values))],
                })

        disparities.sort(key=lambda x: float(str(x.get("spread", 0))), reverse=True)
        return disparities[:10]
