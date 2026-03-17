# Fairness Metrics Glossary

## Disparate Impact Ratio (DIR)

**Formula**: DIR = P(Y=1 | A=unprivileged) / P(Y=1 | A=privileged)

**Threshold**: DIR ≥ 0.80 (the "80% rule" from EEOC guidelines)

**Interpretation**: If the selection rate for the unprivileged group is less than 80% of the privileged group's rate, this indicates adverse impact.

## Demographic Parity Difference (DPD)

**Formula**: DPD = |P(Y=1 | A=privileged) - P(Y=1 | A=unprivileged)|

**Threshold**: DPD ≤ 0.10

**Interpretation**: The absolute difference in selection rates between groups. Lower is fairer.

## Equal Opportunity Difference (EOD)

**Formula**: EOD = |TPR_privileged - TPR_unprivileged|

**Threshold**: EOD ≤ 0.10

**Interpretation**: Compares true positive rates. Equal opportunity means qualified candidates from all groups have equal chances of being correctly identified.

## Equalized Odds Difference

**Formula**: max(|FPR_diff|, |TPR_diff|)

**Threshold**: ≤ 0.10

**Interpretation**: Both true positive and false positive rates should be equal across groups. This is stricter than equal opportunity alone.

## Predictive Parity Difference

**Formula**: |PPV_privileged - PPV_unprivileged|

**Threshold**: ≤ 0.10

**Interpretation**: Among those predicted positive, the actual positive rate should be similar across groups.

## Calibration

**Description**: Within each predicted probability bin, the actual positive rate should be similar across groups. Poor calibration means the model's confidence is systematically different for different groups.

---

## References

- Barocas, S., Hardt, M., & Narayanan, A. (2019). Fairness and Machine Learning.
- Chouldechova, A. (2017). Fair prediction with disparate impact.
- EEOC Uniform Guidelines on Employee Selection Procedures (1978).
