"""Streamlit dashboard for HR AI Fairness Toolkit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config.settings import get_settings
from src.data.generator import BiasedHRDataGenerator
from src.fairness.metrics import FairnessAuditor, FairnessReport
from src.fairness.mitigation import BiasMitigator
from src.models.trainer import HRModelTrainer

st.set_page_config(page_title="HR AI Fairness Toolkit", layout="wide")


@st.cache_resource
def load_data_and_model() -> tuple[pd.DataFrame, HRModelTrainer, dict[str, object]]:
    """Generate data and train model."""
    settings = get_settings()
    gen = BiasedHRDataGenerator(
        n_employees=settings.data.num_employees,
        seed=settings.data.seed,
    )
    df = gen.generate_hiring_dataset()
    trainer = HRModelTrainer(seed=settings.data.seed)
    result = trainer.train(df, target_col="hired", model_type="random_forest")
    return df, trainer, {"result": result}


def main() -> None:
    """Main dashboard entrypoint."""
    st.title("HR AI Fairness Toolkit")
    st.markdown("**Auditing ML Models for Demographic Bias in HR Decisions**")

    df, trainer, model_info = load_data_and_model()

    # Sidebar
    st.sidebar.header("Audit Configuration")
    protected_attr = st.sidebar.selectbox(
        "Protected Attribute", ["gender", "ethnicity"]
    )
    privileged_group = st.sidebar.selectbox(
        "Privileged Group",
        sorted(df[protected_attr].unique().tolist()),
    )

    page = st.sidebar.radio(
        "Page",
        ["Overview", "Detailed Metrics", "Mitigation", "Group Analysis"],
    )

    # Run audit
    X_test = trainer.X_test
    y_test = trainer.y_test
    if X_test is None or y_test is None:
        st.error("Model not properly trained")
        return

    y_pred = trainer.predict_labels(X_test)
    y_prob = trainer.predict(X_test)

    auditor = FairnessAuditor()
    report = auditor.audit(
        y_true=np.array(y_test),
        y_pred=y_pred,
        protected_attr=np.array(X_test[protected_attr]),
        privileged_group=privileged_group,
    )

    if page == "Overview":
        _render_overview(report)
    elif page == "Detailed Metrics":
        _render_detailed(report)
    elif page == "Mitigation":
        _render_mitigation(y_prob, np.array(y_test), np.array(X_test[protected_attr]),
                           privileged_group)
    elif page == "Group Analysis":
        _render_group_analysis(report, df, protected_attr)


def _render_overview(report: FairnessReport) -> None:
    """Render overview page."""
    st.header("Fairness Scorecard")

    col1, col2, col3 = st.columns(3)
    with col1:
        status = "PASS" if report.overall_pass else "FAIL"
        color = "green" if report.overall_pass else "red"
        st.markdown(f"### Overall: :{color}[{status}]")
    with col2:
        st.metric("Metrics Passed", f"{report.n_passed}/{len(report.metrics)}")
    with col3:
        st.metric("Metrics Failed", report.n_failed)

    # Selection rates chart
    st.subheader("Selection Rates by Group")
    rates_data = []
    for g in report.group_stats:
        rates_data.append({"Group": g.group_name, "Selection Rate": g.selection_rate})
    if rates_data:
        fig = px.bar(
            pd.DataFrame(rates_data), x="Group", y="Selection Rate",
            color="Group", title="Selection Rate by Demographic Group",
        )
        st.plotly_chart(fig, use_container_width=True)


def _render_detailed(report: FairnessReport) -> None:
    """Render detailed metrics page."""
    st.header("Detailed Fairness Metrics")
    rows = []
    for m in report.metrics:
        rows.append({
            "Metric": m.metric_name.replace("_", " ").title(),
            "Group": m.unprivileged_group,
            "Value": m.value,
            "Threshold": m.threshold,
            "Status": m.status.value.upper(),
        })
    if rows:
        metrics_df = pd.DataFrame(rows)
        st.dataframe(metrics_df, use_container_width=True)


def _render_mitigation(
    y_prob: np.ndarray,
    y_true: np.ndarray,
    protected_attr: np.ndarray,
    privileged_group: str,
) -> None:
    """Render mitigation comparison page."""
    st.header("Bias Mitigation")
    technique = st.selectbox(
        "Mitigation Technique",
        ["Threshold Optimization", "Reject Option Classification"],
    )

    mitigator = BiasMitigator()
    if technique == "Threshold Optimization":
        result = mitigator.threshold_optimization(y_prob, y_true, protected_attr, privileged_group)
    else:
        result = mitigator.reject_option_classification(y_prob, protected_attr, privileged_group)

    st.metric("Predictions Changed", result.n_changed)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Rates")
        st.json(result.original_selection_rates)
    with col2:
        st.subheader("Mitigated Rates")
        st.json(result.mitigated_selection_rates)


def _render_group_analysis(
    report: FairnessReport, df: pd.DataFrame, protected_attr: str,
) -> None:
    """Render group analysis page."""
    st.header("Group Analysis")

    st.subheader("Dataset Demographics")
    demo = df[protected_attr].value_counts().reset_index()
    demo.columns = ["Group", "Count"]
    fig = px.pie(demo, names="Group", values="Count", title=f"Distribution by {protected_attr}")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Hiring Rate by Group")
    hire_rates = df.groupby(protected_attr)["hired"].mean().reset_index()
    hire_rates.columns = ["Group", "Hire Rate"]
    fig2 = px.bar(hire_rates, x="Group", y="Hire Rate", color="Group")
    st.plotly_chart(fig2, use_container_width=True)


if __name__ == "__main__":
    main()
