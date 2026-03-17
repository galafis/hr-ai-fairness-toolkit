"""HTML fairness report generator using Jinja2."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from loguru import logger

from src.fairness.metrics import FairnessReport, FairnessStatus
from src.fairness.mitigation import MitigationResult


class FairnessReportGenerator:
    """Generate HTML fairness audit reports."""

    def __init__(self) -> None:
        template_dir = Path(__file__).parent / "templates"
        self.env = Environment(
            loader=FileSystemLoader(str(template_dir)),
            autoescape=True,
        )

    def generate(
        self,
        report: FairnessReport,
        mitigation: MitigationResult | None = None,
        output_path: Path | None = None,
    ) -> str:
        """Render the fairness report as HTML."""
        logger.info("Generating HTML fairness report")

        template = self.env.get_template("fairness_report.html")

        # Compute summary stats
        di_metrics = [m for m in report.metrics if m.metric_name == "disparate_impact"]
        eo_metrics = [
            m for m in report.metrics if m.metric_name == "equal_opportunity_difference"
        ]

        di_min = min((m.value for m in di_metrics), default=0.0)
        eo_max = max((m.value for m in eo_metrics), default=0.0)

        di_pass = all(m.status == FairnessStatus.PASS for m in di_metrics)
        eo_pass = all(m.status == FairnessStatus.PASS for m in eo_metrics)

        metrics_data = []
        for m in report.metrics:
            metrics_data.append({
                "metric_name": m.metric_name.replace("_", " ").title(),
                "unprivileged_group": m.unprivileged_group,
                "value": m.value,
                "threshold": m.threshold,
                "status": m.status.value,
            })

        group_stats_data = [asdict(g) for g in report.group_stats]

        mitigation_data = None
        if mitigation is not None:
            mitigation_data = {
                "technique": mitigation.technique.replace("_", " ").title(),
                "n_changed": mitigation.n_changed,
                "original_selection_rates": mitigation.original_selection_rates,
                "mitigated_selection_rates": mitigation.mitigated_selection_rates,
            }

        html = template.render(
            protected_attribute=report.protected_attribute,
            overall_pass=report.overall_pass,
            n_passed=report.n_passed,
            n_failed=report.n_failed,
            n_metrics=len(report.metrics),
            di_min=round(di_min, 4),
            eo_max=round(eo_max, 4),
            di_pass=di_pass,
            eo_pass=eo_pass,
            metrics=metrics_data,
            group_stats=group_stats_data,
            mitigation=mitigation_data,
            timestamp=datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        )

        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(html, encoding="utf-8")
            logger.info("HTML report saved to {}", output_path)

        return html
