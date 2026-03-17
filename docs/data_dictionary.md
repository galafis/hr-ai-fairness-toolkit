# Data Dictionary

## Hiring Dataset

| Column | Type | Description | Range |
|--------|------|-------------|-------|
| employee_id | int | Sequential unique identifier | 1-5000 |
| age | int | Candidate age | 22-58 |
| gender | categorical | Gender identity | Male, Female, Non-Binary |
| ethnicity | categorical | Self-reported ethnicity | White, Black, Hispanic, Asian, Other |
| department | categorical | Target department | Engineering, Sales, HR, Finance, Marketing, Operations |
| education_level | categorical | Highest education | High School, Bachelor, Master, PhD |
| years_experience | float | Years of professional experience | 0-30 |
| performance_score | float | Performance rating from previous role | 1.0-5.0 |
| interview_score | float | Structured interview score | 1.0-10.0 |
| technical_score | float | Technical assessment score | 0-100 |
| leadership_score | float | Leadership assessment score | 1.0-5.0 |
| referral | bool | Whether candidate was referred by employee | True/False |
| internal_candidate | bool | Whether candidate is internal | True/False |
| **hired** | **int** | **Target: hiring decision** | **0/1** |

### Injected Bias

The dataset intentionally includes the following biases for auditing purposes:
- **Gender bias**: +15% hiring probability boost for Male candidates
- **Ethnicity bias**: +10% hiring probability boost for White candidates
- **Referral bias**: +8% boost for referrals, which correlate with demographics (35% referral rate for Male+White/Asian vs 15% for others)

## Promotion Dataset

| Column | Type | Description | Range |
|--------|------|-------------|-------|
| employee_id | int | Sequential unique identifier | 1-5000 |
| gender | categorical | Gender identity | Male, Female, Non-Binary |
| ethnicity | categorical | Self-reported ethnicity | White, Black, Hispanic, Asian, Other |
| tenure_years | float | Years at company | 0.5-25 |
| performance_score | float | Annual performance rating | 1.0-5.0 |
| leadership_score | float | Leadership competency score | 1.0-5.0 |
| project_count | int | Number of projects completed | 1-15 |
| training_hours | float | Annual training hours | 0-120 |
| manager_rating | float | Direct manager rating | 1.0-5.0 |
| **promoted** | **int** | **Target: promotion decision** | **0/1** |
