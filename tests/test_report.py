"""Tests for HTML report generation."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.fairness.metrics import FairnessAuditor
from src.fairness.mitigation import BiasMitigator
from src.reporting.html_report import FairnessReportGenerator


class TestFairnessReportGenerator:

    @pytest.fixture()
    def report_data(self) -> dict:
        rng = np.random.default_rng(42)
        n = 200
        y_true = rng.binomial(1, 0.5, n)
        y_pred = np.array([1] * 45 + [0] * 55 + [1] * 25 + [0] * 75)
        groups = np.array(["Male"] * 100 + ["Female"] * 100)
        auditor = FairnessAuditor()
        report = auditor.audit(y_true, y_pred, groups, "Male")
        return {"report": report, "y_pred": y_pred, "groups": groups}

    def test_generate_returns_html(self, report_data: dict) -> None:
        gen = FairnessReportGenerator()
        html = gen.generate(report_data["report"])
        assert "<html" in html
        assert "Fairness Audit Report" in html

    def test_generate_has_metrics(self, report_data: dict) -> None:
        gen = FairnessReportGenerator()
        html = gen.generate(report_data["report"])
        assert "Disparate Impact" in html or "disparate" in html.lower()

    def test_generate_saves_to_file(self, report_data: dict) -> None:
        gen = FairnessReportGenerator()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.html"
            gen.generate(report_data["report"], output_path=path)
            assert path.exists()
            content = path.read_text()
            assert len(content) > 100

    def test_generate_with_mitigation(self, report_data: dict) -> None:
        gen = FairnessReportGenerator()
        rng = np.random.default_rng(42)
        y_prob = rng.uniform(0, 1, 200)
        mitigator = BiasMitigator()
        mitigation = mitigator.reject_option_classification(
            y_prob, report_data["groups"], "Male",
        )
        html = gen.generate(report_data["report"], mitigation=mitigation)
        assert "Mitigation" in html or "mitigation" in html.lower()

    def test_generate_has_group_stats(self, report_data: dict) -> None:
        gen = FairnessReportGenerator()
        html = gen.generate(report_data["report"])
        assert "Group Statistics" in html
        assert "Male" in html
