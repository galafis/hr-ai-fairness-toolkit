# Architecture Overview

## System Architecture

The HR AI Fairness Toolkit follows a modular pipeline architecture:

```
Synthetic Data → Model Training → Fairness Audit → SHAP Analysis → Mitigation → Report
                                                                                    ↓
                                                              FastAPI (/health, /audit, /model/info)
                                                                                    ↓
                                                              Streamlit Dashboard (scorecard + charts)
```

## Module Responsibilities

### Data Layer (`src/data/`)
- **generator.py**: Creates synthetic HR datasets with intentional demographic bias for auditing purposes
- Generates both hiring and promotion datasets
- Configurable bias parameters (gender boost, ethnicity boost, referral correlation)

### Model Layer (`src/models/`)
- **trainer.py**: Trains binary classification models (Logistic Regression, Random Forest)
- Handles preprocessing: StandardScaler (numeric) + OneHotEncoder (categorical)
- Returns training metrics and stores train/test splits for evaluation

### Fairness Layer (`src/fairness/`)
- **metrics.py**: Computes 5 fairness metrics per unprivileged group (disparate impact, demographic parity, equal opportunity, equalized odds, predictive parity)
- **shap_analysis.py**: SHAP values per demographic group, identifies features with disparate impact
- **mitigation.py**: Three bias mitigation techniques (reweighing, threshold optimization, reject option)

### Reporting Layer (`src/reporting/`)
- **html_report.py**: Jinja2-based HTML report with scorecard, metrics tables, group stats

### API Layer (`src/api/`)
- **main.py**: FastAPI with lifespan (generates data → trains model → runs audit on startup)
- **routes.py**: REST endpoints for health, audit results, model info
- **schemas.py**: Pydantic v2 request/response models

### Dashboard (`src/dashboard/`)
- **app.py**: Streamlit interactive dashboard with 4 pages
