"""FastAPI application with lifespan for model training and fairness audit."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI
from loguru import logger

from src.api.routes import router
from src.config.settings import get_settings
from src.data.generator import BiasedHRDataGenerator
from src.fairness.metrics import FairnessAuditor
from src.models.trainer import HRModelTrainer


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize data, model, and audit on startup."""
    settings = get_settings()
    logger.info("Starting HR AI Fairness Toolkit API")

    # Generate data
    generator = BiasedHRDataGenerator(
        n_employees=settings.data.num_employees,
        seed=settings.data.seed,
        gender_boost=settings.data.bias_gender_boost,
        ethnicity_boost=settings.data.bias_ethnicity_boost,
    )
    hiring_df = generator.generate_hiring_dataset()
    app.state.hiring_df = hiring_df

    # Train model
    trainer = HRModelTrainer(seed=settings.data.seed)
    training_result = trainer.train(hiring_df, target_col="hired", model_type="random_forest")
    app.state.trainer = trainer
    app.state.training_result = training_result

    # Run fairness audit
    X_test = trainer.X_test
    y_test = trainer.y_test
    if X_test is not None and y_test is not None:
        y_pred = trainer.predict_labels(X_test)
        auditor = FairnessAuditor(
            disparate_impact_threshold=settings.fairness.disparate_impact_threshold,
            demographic_parity_threshold=settings.fairness.demographic_parity_threshold,
            equal_opportunity_threshold=settings.fairness.equal_opportunity_threshold,
        )
        audit_report = auditor.audit(
            y_true=np.array(y_test),
            y_pred=y_pred,
            protected_attr=np.array(X_test["gender"]),
            privileged_group="Male",
        )
        app.state.audit_report = audit_report
    else:
        app.state.audit_report = None

    logger.info("API startup complete")
    yield
    logger.info("API shutting down")


app = FastAPI(
    title="HR AI Fairness Toolkit",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router)
