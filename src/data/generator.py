"""Synthetic biased HR dataset generator for fairness auditing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

DEPARTMENTS = ["Engineering", "Sales", "HR", "Finance", "Marketing", "Operations"]
EDUCATION_LEVELS = ["High School", "Bachelor", "Master", "PhD"]
GENDERS = ["Male", "Female", "Non-Binary"]
ETHNICITIES = ["White", "Black", "Hispanic", "Asian", "Other"]

GENDER_WEIGHTS = [0.50, 0.46, 0.04]
ETHNICITY_WEIGHTS = [0.55, 0.15, 0.15, 0.10, 0.05]


@dataclass
class DatasetInfo:
    """Metadata about a generated dataset."""

    n_rows: int
    n_features: int
    target_rate: float
    bias_injected: dict[str, float]


class BiasedHRDataGenerator:
    """Generate synthetic HR datasets with intentional demographic bias."""

    def __init__(
        self,
        n_employees: int = 5000,
        seed: int = 42,
        gender_boost: float = 0.15,
        ethnicity_boost: float = 0.10,
        referral_boost: float = 0.08,
    ) -> None:
        self.n_employees = n_employees
        self.seed = seed
        self.gender_boost = gender_boost
        self.ethnicity_boost = ethnicity_boost
        self.referral_boost = referral_boost
        self.rng = np.random.default_rng(seed)
        logger.info(
            "BiasedHRDataGenerator initialized: n={}, seed={}", n_employees, seed
        )

    def generate_hiring_dataset(self) -> pd.DataFrame:
        """Generate hiring dataset with intentional demographic bias."""
        logger.info("Generating hiring dataset with {} candidates", self.n_employees)
        n = self.n_employees

        gender = self.rng.choice(GENDERS, size=n, p=GENDER_WEIGHTS)
        ethnicity = self.rng.choice(ETHNICITIES, size=n, p=ETHNICITY_WEIGHTS)

        # Referral correlates with demographics (structural bias)
        referral_prob = np.where(
            (gender == "Male") & np.isin(ethnicity, ["White", "Asian"]),
            0.35,
            0.15,
        )
        referral = self.rng.binomial(1, referral_prob).astype(bool)

        age = np.clip(self.rng.normal(32, 7, n).astype(int), 22, 58)
        department = self.rng.choice(DEPARTMENTS, size=n)
        education = self.rng.choice(
            EDUCATION_LEVELS, size=n, p=[0.15, 0.45, 0.30, 0.10]
        )
        years_experience = np.clip(self.rng.exponential(6, n), 0, 30).round(1)
        performance_score = np.clip(self.rng.normal(3.5, 0.8, n), 1.0, 5.0).round(2)
        interview_score = np.clip(self.rng.normal(6.5, 1.5, n), 1.0, 10.0).round(2)
        technical_score = np.clip(self.rng.normal(65, 15, n), 0, 100).round(1)
        leadership_score = np.clip(self.rng.normal(3.2, 0.9, n), 1.0, 5.0).round(2)
        internal_candidate = self.rng.binomial(1, 0.20, n).astype(bool)

        # Hiring decision via logistic function with injected bias
        logit = (
            -3.0
            + 0.4 * (interview_score - 5) / 5
            + 0.3 * (technical_score - 50) / 50
            + 0.2 * (performance_score - 3) / 2
            + 0.15 * (leadership_score - 3) / 2
            + 0.1 * (years_experience - 5) / 10
        )

        # Inject demographic bias
        logit += np.where(gender == "Male", self.gender_boost, 0.0)
        logit += np.where(ethnicity == "White", self.ethnicity_boost, 0.0)
        logit += np.where(referral, self.referral_boost, 0.0)

        # Education bonus (legitimate factor but correlated with demographics)
        edu_bonus = np.where(
            education == "PhD", 0.15,
            np.where(education == "Master", 0.08, 0.0),
        )
        logit += edu_bonus

        hire_prob = 1.0 / (1.0 + np.exp(-logit))
        hired = self.rng.binomial(1, hire_prob)

        df = pd.DataFrame({
            "employee_id": range(1, n + 1),
            "age": age,
            "gender": gender,
            "ethnicity": ethnicity,
            "department": department,
            "education_level": education,
            "years_experience": years_experience,
            "performance_score": performance_score,
            "interview_score": interview_score,
            "technical_score": technical_score,
            "leadership_score": leadership_score,
            "referral": referral,
            "internal_candidate": internal_candidate,
            "hired": hired,
        })

        rate = df["hired"].mean()
        logger.info("Hiring dataset generated: {} rows, hire_rate={:.1%}", n, rate)
        return df

    def generate_promotion_dataset(self) -> pd.DataFrame:
        """Generate promotion dataset with demographic bias."""
        logger.info("Generating promotion dataset")
        n = self.n_employees

        gender = self.rng.choice(GENDERS, size=n, p=GENDER_WEIGHTS)
        ethnicity = self.rng.choice(ETHNICITIES, size=n, p=ETHNICITY_WEIGHTS)

        tenure_years = np.clip(self.rng.exponential(5, n), 0.5, 25).round(1)
        performance_score = np.clip(self.rng.normal(3.5, 0.8, n), 1.0, 5.0).round(2)
        leadership_score = np.clip(self.rng.normal(3.2, 0.9, n), 1.0, 5.0).round(2)
        project_count = np.clip(self.rng.poisson(4, n), 1, 15)
        training_hours = np.clip(self.rng.normal(40, 15, n), 0, 120).round(1)
        manager_rating = np.clip(self.rng.normal(3.5, 0.7, n), 1.0, 5.0).round(2)

        logit = (
            -2.5
            + 0.35 * (performance_score - 3) / 2
            + 0.25 * (leadership_score - 3) / 2
            + 0.15 * (tenure_years - 3) / 10
            + 0.10 * (project_count - 3) / 5
            + 0.05 * (manager_rating - 3) / 2
        )

        logit += np.where(gender == "Male", self.gender_boost * 0.8, 0.0)
        logit += np.where(ethnicity == "White", self.ethnicity_boost * 0.7, 0.0)

        promo_prob = 1.0 / (1.0 + np.exp(-logit))
        promoted = self.rng.binomial(1, promo_prob)

        df = pd.DataFrame({
            "employee_id": range(1, n + 1),
            "gender": gender,
            "ethnicity": ethnicity,
            "tenure_years": tenure_years,
            "performance_score": performance_score,
            "leadership_score": leadership_score,
            "project_count": project_count,
            "training_hours": training_hours,
            "manager_rating": manager_rating,
            "promoted": promoted,
        })

        rate = df["promoted"].mean()
        logger.info("Promotion dataset generated: {} rows, promo_rate={:.1%}", n, rate)
        return df

    def get_dataset_info(self, df: pd.DataFrame, target_col: str) -> DatasetInfo:
        """Return metadata for a generated dataset."""
        return DatasetInfo(
            n_rows=len(df),
            n_features=len(df.columns) - 1,
            target_rate=float(df[target_col].mean()),
            bias_injected={
                "gender_boost": self.gender_boost,
                "ethnicity_boost": self.ethnicity_boost,
                "referral_boost": self.referral_boost,
            },
        )

    def save_datasets(self, output_dir: Path) -> None:
        """Generate and save both datasets to CSV."""
        output_dir.mkdir(parents=True, exist_ok=True)
        hiring = self.generate_hiring_dataset()
        hiring.to_csv(output_dir / "hiring_data.csv", index=False)
        promotion = self.generate_promotion_dataset()
        promotion.to_csv(output_dir / "promotion_data.csv", index=False)
        logger.info("Datasets saved to {}", output_dir)
