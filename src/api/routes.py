"""FastAPI route definitions."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from src.api.schemas import (
    AuditResponse,
    GroupStatsOut,
    HealthResponse,
    MetricOut,
    ModelInfoResponse,
)

router = APIRouter(prefix="/api/v1")


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> dict[str, Any]:
    """Health check endpoint."""
    state = request.app.state
    return {
        "status": "ok",
        "model_loaded": hasattr(state, "trainer") and state.trainer is not None,
        "audit_ready": hasattr(state, "audit_report") and state.audit_report is not None,
    }


@router.get("/audit", response_model=AuditResponse)
def get_audit(request: Request) -> dict[str, Any]:
    """Return latest fairness audit results."""
    state = request.app.state
    if not hasattr(state, "audit_report") or state.audit_report is None:
        raise HTTPException(status_code=503, detail="Audit not yet run")

    report = state.audit_report
    metrics_out = [
        MetricOut(
            metric_name=m.metric_name,
            value=m.value,
            threshold=m.threshold,
            status=m.status.value,
            privileged_group=m.privileged_group,
            unprivileged_group=m.unprivileged_group,
        )
        for m in report.metrics
    ]
    group_stats_out = [
        GroupStatsOut(
            group_name=g.group_name,
            n_total=g.n_total,
            selection_rate=g.selection_rate,
            true_positive_rate=g.true_positive_rate,
            false_positive_rate=g.false_positive_rate,
        )
        for g in report.group_stats
    ]
    return {
        "protected_attribute": report.protected_attribute,
        "overall_pass": report.overall_pass,
        "n_passed": report.n_passed,
        "n_failed": report.n_failed,
        "metrics": metrics_out,
        "group_stats": group_stats_out,
    }


@router.get("/model/info", response_model=ModelInfoResponse)
def model_info(request: Request) -> dict[str, Any]:
    """Return model training info."""
    state = request.app.state
    if not hasattr(state, "training_result") or state.training_result is None:
        raise HTTPException(status_code=503, detail="Model not yet trained")

    result = state.training_result
    return {
        "model_name": result.model_name,
        "accuracy": result.accuracy,
        "f1_score": result.f1,
        "roc_auc": result.roc_auc,
        "n_features": len(result.feature_names),
        "feature_names": result.feature_names,
    }
