"""Tests for the biased HR data generator."""

from __future__ import annotations

import pandas as pd

from src.data.generator import (
    DEPARTMENTS,
    EDUCATION_LEVELS,
    ETHNICITIES,
    GENDERS,
    BiasedHRDataGenerator,
)


class TestBiasedHRDataGenerator:

    def test_hiring_shape(self, hiring_df: pd.DataFrame) -> None:
        assert len(hiring_df) == 500
        assert "hired" in hiring_df.columns

    def test_hiring_columns(self, hiring_df: pd.DataFrame) -> None:
        expected = {
            "employee_id", "age", "gender", "ethnicity", "department",
            "education_level", "years_experience", "performance_score",
            "interview_score", "technical_score", "leadership_score",
            "referral", "internal_candidate", "hired",
        }
        assert set(hiring_df.columns) == expected

    def test_gender_values(self, hiring_df: pd.DataFrame) -> None:
        assert set(hiring_df["gender"].unique()).issubset(set(GENDERS))

    def test_ethnicity_values(self, hiring_df: pd.DataFrame) -> None:
        assert set(hiring_df["ethnicity"].unique()).issubset(set(ETHNICITIES))

    def test_department_values(self, hiring_df: pd.DataFrame) -> None:
        assert set(hiring_df["department"].unique()).issubset(set(DEPARTMENTS))

    def test_education_values(self, hiring_df: pd.DataFrame) -> None:
        assert set(hiring_df["education_level"].unique()).issubset(set(EDUCATION_LEVELS))

    def test_age_range(self, hiring_df: pd.DataFrame) -> None:
        assert hiring_df["age"].min() >= 22
        assert hiring_df["age"].max() <= 58

    def test_hired_binary(self, hiring_df: pd.DataFrame) -> None:
        assert set(hiring_df["hired"].unique()).issubset({0, 1})

    def test_promotion_shape(self, promotion_df: pd.DataFrame) -> None:
        assert len(promotion_df) == 500
        assert "promoted" in promotion_df.columns

    def test_promotion_columns(self, promotion_df: pd.DataFrame) -> None:
        assert "performance_score" in promotion_df.columns
        assert "gender" in promotion_df.columns
        assert "ethnicity" in promotion_df.columns

    def test_reproducibility(self) -> None:
        gen1 = BiasedHRDataGenerator(n_employees=100, seed=99)
        gen2 = BiasedHRDataGenerator(n_employees=100, seed=99)
        df1 = gen1.generate_hiring_dataset()
        df2 = gen2.generate_hiring_dataset()
        pd.testing.assert_frame_equal(df1, df2)

    def test_dataset_info(
        self, generator: BiasedHRDataGenerator, hiring_df: pd.DataFrame,
    ) -> None:
        info = generator.get_dataset_info(hiring_df, "hired")
        assert info.n_rows == 500
        assert info.n_features == 13
        assert 0.0 < info.target_rate < 1.0
