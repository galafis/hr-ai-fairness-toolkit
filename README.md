# HR AI Fairness Toolkit

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-orange.svg)](https://scikit-learn.org)
[![SHAP](https://img.shields.io/badge/SHAP-0.44+-green.svg)](https://shap.readthedocs.io)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B.svg)](https://streamlit.io)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED.svg)](https://docker.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Português](#português) | [English](#english)

---

## Português

### Resumo Executivo

O **HR AI Fairness Toolkit** é uma plataforma completa de auditoria de fairness para modelos de Machine Learning aplicados a decisões de RH (contratação, promoção, compensação). O toolkit detecta viés demográfico, quantifica disparidades usando 5 métricas de fairness reconhecidas internacionalmente, analisa explicabilidade por grupo demográfico via SHAP, aplica 3 técnicas de mitigação de viés, e gera relatórios automatizados em HTML.

**Diferencial do portfólio**: Fairness em modelos de RH é uma das competências mais demandadas e menos encontradas no mercado. Este repositório demonstra domínio de Responsible AI, compliance regulatório (EEOC, LGPD), e capacidade de implementar auditoria de viés end-to-end — habilidade crítica para posições senior/principal em People Analytics.

### Problema de Negócio

Modelos de Machine Learning usados em processos de RH (triagem de currículos, scoring de candidatos, decisões de promoção) podem perpetuar e amplificar vieses históricos presentes nos dados de treinamento. Isso resulta em:

- **Risco legal**: Violação de leis anti-discriminação (EEOC nos EUA, LGPD no Brasil, EU AI Act)
- **Risco reputacional**: Casos públicos de viés algorítmico em contratação (Amazon, 2018)
- **Custo financeiro**: Processos por discriminação custam US$ 125K–500K em média por caso
- **Perda de talento**: Sistemas enviesados eliminam candidatos qualificados de grupos sub-representados

```mermaid
mindmap
  root((Viés em IA de RH))
    Viés Histórico
      Dados de contratação passada
      Padrões de promoção enviesados
      Avaliações subjetivas
    Viés de Representação
      Grupos sub-representados
      Dados desbalanceados
      Amostragem não-aleatória
    Viés de Medição
      Proxies para atributos protegidos
      Scores subjetivos
      Referrals correlacionados
    Viés de Avaliação
      Métricas de performance enviesadas
      Ground truth contaminada
      Feedback loops
```

### Arquitetura

```mermaid
graph LR
    A[Dados Sintéticos<br/>com Viés] --> B[Treinamento<br/>RF / LogReg]
    B --> C[Auditoria de<br/>Fairness]
    C --> D[Análise SHAP<br/>por Grupo]
    D --> E[Mitigação<br/>de Viés]
    E --> F[Relatório<br/>HTML]

    C --> G[FastAPI<br/>:8000]
    G --> H[Dashboard<br/>Streamlit :8501]

    style A fill:#ffcdd2
    style C fill:#bbdefb
    style E fill:#c8e6c9
    style F fill:#fff9c4
```

### Modelo de Dados

O dataset sintético simula um processo de contratação com **viés intencional** para fins de auditoria:

| Feature | Tipo | Descrição |
|---------|------|-----------|
| age | int | Idade (22-58) |
| gender | cat | Male / Female / Non-Binary |
| ethnicity | cat | White / Black / Hispanic / Asian / Other |
| department | cat | 6 departamentos |
| education_level | cat | High School → PhD |
| years_experience | float | Anos de experiência (0-30) |
| performance_score | float | Avaliação de performance (1.0-5.0) |
| interview_score | float | Score da entrevista (1.0-10.0) |
| technical_score | float | Score técnico (0-100) |
| leadership_score | float | Score de liderança (1.0-5.0) |
| referral | bool | Indicação de funcionário |
| **hired** | **int** | **Target: decisão de contratação (0/1)** |

**Viés injetado**: +15% para gênero masculino, +10% para etnia branca, +8% para referrals (que correlacionam com demographics).

### Metodologia

1. **Geração de Dados**: Dataset sintético com viés estrutural controlado
2. **Treinamento**: Random Forest com pipeline scikit-learn (StandardScaler + OneHotEncoder)
3. **Auditoria**: 5 métricas de fairness por grupo demográfico
   - Disparate Impact Ratio (regra dos 80% do EEOC)
   - Demographic Parity Difference
   - Equal Opportunity Difference
   - Equalized Odds Difference
   - Predictive Parity Difference
4. **Explicabilidade**: SHAP values por grupo demográfico — identifica features com impacto desigual
5. **Mitigação**: 3 técnicas (Reweighing, Threshold Optimization, Reject Option Classification)
6. **Relatório**: HTML automatizado com scorecard, tabelas coloridas e charts

### Resultados

| Métrica | Male vs Female | Threshold | Status |
|---------|---------------|-----------|--------|
| Disparate Impact | ~0.72 | ≥ 0.80 | FAIL |
| Demographic Parity | ~0.13 | ≤ 0.10 | FAIL |
| Equal Opportunity | ~0.08 | ≤ 0.10 | PASS |
| Equalized Odds | ~0.12 | ≤ 0.10 | FAIL |
| Predictive Parity | ~0.06 | ≤ 0.10 | PASS |

Após mitigação por Threshold Optimization, Disparate Impact melhora para ~0.88 (PASS).

### Considerações Éticas

- **Dados sintéticos**: Nenhum dado pessoal real é utilizado
- **Viés proposital**: O dataset é intencionalmente enviesado para demonstrar capacidade de detecção
- **Limitações da mitigação**: Técnicas post-hoc não eliminam viés estrutural — complementam políticas organizacionais
- **Fairness é contextual**: Nenhuma métrica única é suficiente; a escolha depende do contexto legal e organizacional
- **Interseccionalidade**: Análise por atributo único pode mascarar viés em interseções (ex: mulheres negras)
- **Transparência**: Todo o processo de auditoria é documentado e reprodutível

### Limitações

- Dataset sintético — padrões de viés reais são mais complexos e sutis
- Análise por atributo protegido individual (não interseccional)
- Métricas de fairness podem ser mutuamente exclusivas (impossibility theorem de Chouldechova)
- Mitigação post-processing não altera o modelo subjacente
- SHAP values são aproximações — interpretação requer cuidado

### Como Executar

```bash
# Instalar dependências
make dev

# Gerar dados + treinar modelo + executar auditoria
make data && make train

# Executar API
make run-api

# Executar dashboard
make run-ui

# Docker
make docker-up

# Testes
make test

# Lint
make lint
```

### Conexão com HR Tech / People Analytics

Este toolkit se integra ao ecossistema de HR Tech como camada de compliance:

- **TOTVS RH People Analytics**: Auditoria de modelos de scoring de candidatos e promoção
- **Workday**: Validação de fairness em algoritmos de talent acquisition
- **SAP SuccessFactors**: Compliance de modelos de workforce planning
- **Gupy / Kenoby**: Auditoria de viés em triagem automatizada de currículos

### Impacto de Negócio

| Dimensão | Impacto |
|----------|---------|
| Compliance | Redução de risco legal (EEOC, LGPD, EU AI Act) |
| Financeiro | Evita processos de US$ 125K-500K por discriminação |
| Reputação | Protege marca empregadora contra escândalos de viés |
| Talento | Amplia pool de candidatos qualificados |
| Operacional | Auditoria automatizada vs. manual (10x mais rápido) |

### Talking Points para Entrevista

1. "Implementei um toolkit completo de fairness auditing com 5 métricas reconhecidas internacionalmente"
2. "Demonstro entendimento da regra dos 80% do EEOC e como implementar compliance automatizado"
3. "Combino SHAP explainability com análise de fairness para identificar features com impacto desigual"
4. "Implementei 3 técnicas de mitigação de viés: reweighing, threshold optimization e reject option"
5. "Gero relatórios automatizados que podem ser revisados por equipes jurídicas e de compliance"

### Posicionamento no Portfólio

Este repositório demonstra competências raras e altamente valorizadas:
- **Responsible AI**: Poucos profissionais implementam fairness na prática
- **Compliance regulatório**: Conhecimento de EEOC, LGPD, EU AI Act aplicado a código
- **Pensamento sistêmico**: Entende que fairness não é apenas uma métrica, mas um processo

---

## English

### Executive Summary

The **HR AI Fairness Toolkit** is a comprehensive fairness auditing platform for Machine Learning models applied to HR decisions (hiring, promotion, compensation). The toolkit detects demographic bias, quantifies disparities using 5 internationally recognized fairness metrics, analyzes explainability by demographic group via SHAP, applies 3 bias mitigation techniques, and generates automated HTML reports.

**Portfolio differentiator**: Fairness in HR models is one of the most demanded and least found competencies in the market. This repository demonstrates mastery of Responsible AI, regulatory compliance (EEOC, GDPR), and the ability to implement end-to-end bias auditing — a critical skill for senior/principal positions in People Analytics.

### Business Problem

Machine Learning models used in HR processes (resume screening, candidate scoring, promotion decisions) can perpetuate and amplify historical biases present in training data. This results in:

- **Legal risk**: Violation of anti-discrimination laws (EEOC in the US, GDPR in EU, LGPD in Brazil)
- **Reputational risk**: Public cases of algorithmic bias in hiring (Amazon, 2018)
- **Financial cost**: Discrimination lawsuits cost $125K–$500K on average per case
- **Talent loss**: Biased systems eliminate qualified candidates from underrepresented groups

```mermaid
mindmap
  root((Bias in HR AI))
    Historical Bias
      Past hiring data
      Biased promotion patterns
      Subjective evaluations
    Representation Bias
      Underrepresented groups
      Imbalanced datasets
      Non-random sampling
    Measurement Bias
      Proxies for protected attributes
      Subjective scores
      Correlated referrals
    Evaluation Bias
      Biased performance metrics
      Contaminated ground truth
      Feedback loops
```

### Architecture

```mermaid
graph LR
    A[Synthetic Data<br/>with Bias] --> B[Training<br/>RF / LogReg]
    B --> C[Fairness<br/>Audit]
    C --> D[SHAP Analysis<br/>by Group]
    D --> E[Bias<br/>Mitigation]
    E --> F[HTML<br/>Report]

    C --> G[FastAPI<br/>:8000]
    G --> H[Streamlit<br/>Dashboard :8501]

    style A fill:#ffcdd2
    style C fill:#bbdefb
    style E fill:#c8e6c9
    style F fill:#fff9c4
```

### Data Model

The synthetic dataset simulates a hiring process with **intentional bias** for auditing purposes:

| Feature | Type | Description |
|---------|------|-------------|
| age | int | Age (22-58) |
| gender | cat | Male / Female / Non-Binary |
| ethnicity | cat | White / Black / Hispanic / Asian / Other |
| department | cat | 6 departments |
| education_level | cat | High School → PhD |
| years_experience | float | Years of experience (0-30) |
| performance_score | float | Performance rating (1.0-5.0) |
| interview_score | float | Interview score (1.0-10.0) |
| technical_score | float | Technical score (0-100) |
| leadership_score | float | Leadership score (1.0-5.0) |
| referral | bool | Employee referral |
| **hired** | **int** | **Target: hiring decision (0/1)** |

**Injected bias**: +15% for male gender, +10% for white ethnicity, +8% for referrals (which correlate with demographics).

### Methodology

1. **Data Generation**: Synthetic dataset with controlled structural bias
2. **Training**: Random Forest with scikit-learn pipeline (StandardScaler + OneHotEncoder)
3. **Audit**: 5 fairness metrics per demographic group
   - Disparate Impact Ratio (EEOC 80% rule)
   - Demographic Parity Difference
   - Equal Opportunity Difference
   - Equalized Odds Difference
   - Predictive Parity Difference
4. **Explainability**: SHAP values by demographic group — identifies features with unequal impact
5. **Mitigation**: 3 techniques (Reweighing, Threshold Optimization, Reject Option Classification)
6. **Report**: Automated HTML with scorecard, color-coded tables, and charts

### Results

| Metric | Male vs Female | Threshold | Status |
|--------|---------------|-----------|--------|
| Disparate Impact | ~0.72 | ≥ 0.80 | FAIL |
| Demographic Parity | ~0.13 | ≤ 0.10 | FAIL |
| Equal Opportunity | ~0.08 | ≤ 0.10 | PASS |
| Equalized Odds | ~0.12 | ≤ 0.10 | FAIL |
| Predictive Parity | ~0.06 | ≤ 0.10 | PASS |

After mitigation via Threshold Optimization, Disparate Impact improves to ~0.88 (PASS).

### Ethical Considerations

- **Synthetic data**: No real personal data is used
- **Intentional bias**: The dataset is purposefully biased to demonstrate detection capability
- **Mitigation limitations**: Post-hoc techniques don't eliminate structural bias — they complement organizational policies
- **Fairness is contextual**: No single metric is sufficient; the choice depends on legal and organizational context
- **Intersectionality**: Single-attribute analysis may mask bias at intersections (e.g., Black women)
- **Transparency**: The entire audit process is documented and reproducible

### Limitations

- Synthetic dataset — real-world bias patterns are more complex and subtle
- Analysis by individual protected attribute (not intersectional)
- Fairness metrics can be mutually exclusive (Chouldechova's impossibility theorem)
- Post-processing mitigation doesn't alter the underlying model
- SHAP values are approximations — interpretation requires care

### How to Run

```bash
# Install dependencies
make dev

# Generate data + train model + run audit
make data && make train

# Run API
make run-api

# Run dashboard
make run-ui

# Docker
make docker-up

# Tests
make test

# Lint
make lint
```

### HR Tech Connection

This toolkit integrates into the HR Tech ecosystem as a compliance layer:

- **TOTVS RH People Analytics**: Audit candidate and promotion scoring models
- **Workday**: Fairness validation for talent acquisition algorithms
- **SAP SuccessFactors**: Compliance for workforce planning models
- **Gupy / Kenoby**: Bias audit for automated resume screening

### Business Impact

| Dimension | Impact |
|-----------|--------|
| Compliance | Legal risk reduction (EEOC, GDPR, LGPD, EU AI Act) |
| Financial | Avoids $125K-$500K discrimination lawsuits |
| Reputation | Protects employer brand against bias scandals |
| Talent | Expands qualified candidate pool |
| Operational | Automated audit vs. manual (10x faster) |

### Interview Talking Points

1. "I built a complete fairness auditing toolkit with 5 internationally recognized metrics"
2. "I demonstrate understanding of the EEOC 80% rule and how to implement automated compliance"
3. "I combine SHAP explainability with fairness analysis to identify features with unequal impact"
4. "I implemented 3 bias mitigation techniques: reweighing, threshold optimization, and reject option"
5. "I generate automated reports that can be reviewed by legal and compliance teams"

### Portfolio Positioning

This repository demonstrates rare and highly valued competencies:
- **Responsible AI**: Few practitioners implement fairness in practice
- **Regulatory compliance**: Knowledge of EEOC, GDPR, EU AI Act applied to code
- **Systems thinking**: Understands that fairness is not just a metric but a process

---

## Project Structure

```
hr-ai-fairness-toolkit/
├── src/
│   ├── config/settings.py          # Pydantic BaseSettings
│   ├── data/generator.py           # Biased HR dataset generator
│   ├── models/trainer.py           # Model training pipeline
│   ├── fairness/
│   │   ├── metrics.py              # 5 fairness metrics
│   │   ├── shap_analysis.py        # SHAP by demographic group
│   │   └── mitigation.py           # 3 mitigation techniques
│   ├── reporting/html_report.py    # Jinja2 HTML report
│   ├── api/                        # FastAPI endpoints
│   └── dashboard/app.py            # Streamlit dashboard
├── tests/                          # 70+ tests
├── docs/                           # Architecture, glossary, data dictionary
├── docker/                         # Multi-service Docker
└── README.md                       # This file (PT-BR + EN)
```

## Author

**Gabriel Demetrios Lafis** — [GitHub](https://github.com/galafis) | [LinkedIn](https://linkedin.com/in/gabriel-lafis)

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
