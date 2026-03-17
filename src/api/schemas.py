"""Pydantic v2 schemas for the API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "ok"
    model_loaded: bool = False
    audit_ready: bool = False


class MetricOut(BaseModel):
    """Single fairness metric output."""

    metric_name: str
    value: float
    threshold: float
    status: str
    privileged_group: str
    unprivileged_group: str


class GroupStatsOut(BaseModel):
    """Group statistics output."""

    group_name: str
    n_total: int
    selection_rate: float
    true_positive_rate: float
    false_positive_rate: float


class AuditResponse(BaseModel):
    """Fairness audit response."""

    protected_attribute: str
    overall_pass: bool
    n_passed: int
    n_failed: int
    metrics: list[MetricOut] = Field(default_factory=list)
    group_stats: list[GroupStatsOut] = Field(default_factory=list)


class ModelInfoResponse(BaseModel):
    """Model information response."""

    model_name: str
    accuracy: float
    f1_score: float
    roc_auc: float
    n_features: int
    feature_names: list[str] = Field(default_factory=list)
