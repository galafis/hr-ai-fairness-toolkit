"""Shared test fixtures."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.generator import BiasedHRDataGenerator
from src.models.trainer import HRModelTrainer


@pytest.fixture(scope="session")
def generator() -> BiasedHRDataGenerator:
    return BiasedHRDataGenerator(n_employees=500, seed=42)


@pytest.fixture(scope="session")
def hiring_df(generator: BiasedHRDataGenerator) -> pd.DataFrame:
    return generator.generate_hiring_dataset()


@pytest.fixture(scope="session")
def promotion_df(generator: BiasedHRDataGenerator) -> pd.DataFrame:
    return generator.generate_promotion_dataset()


@pytest.fixture(scope="session")
def trainer(hiring_df: pd.DataFrame) -> HRModelTrainer:
    t = HRModelTrainer(seed=42)
    t.train(hiring_df, target_col="hired", model_type="random_forest")
    return t
