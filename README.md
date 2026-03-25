# Texas Traffic Crash Severity Analysis

Analyzing 11,400+ traffic crash records from NHTSA's Fatality Analysis Reporting System (FARS) for Texas (2021-2023) to identify the true predictors of injury severity — and challenge common assumptions about weather and vehicle type.

## Key Finding

**Statistical significance does NOT equal predictive utility.**

Chi-Squared tests confirm that vehicle body class (p < 0.0001) and weather conditions (p < 0.0001) are statistically associated with injury severity. However, SHAP analysis on the CatBoost model reveals these features rank dead last in predictive importance. The real drivers of crash severity are crash dynamics (harmful event type, collision manner) and road infrastructure — not the factors that dominate public perception.

## Dataset

- **Source**: NHTSA FARS (Fatality Analysis Reporting System)
- **Scope**: Texas, 2021 & 2023
- **Records**: 11,398 crash-level observations, 37 features
- **Target**: 3-class injury severity (Fatal Injury / Injury / No Injury)

## Project Structure

```
├── sql/
│   └── data_preparation.sql        # Data cleaning, joins, feature engineering
├── analysis/
│   ├── eda.py                       # EDA, Chi-Squared hypothesis testing
│   └── modeling.py                  # CatBoost classification, SHAP analysis
├── visuals/                         # Generated visualizations (8 PNGs)
└── README.md
```

## Methodology

### 1. SQL Data Preparation
- Joined crash, vehicle, and person-level FARS tables
- Consolidated 80+ vehicle body types into 11 analytical categories
- Engineered luxury vehicle flag, 3-class injury severity target, temporal features
- Audited null patterns across all feature columns

### 2. Exploratory Data Analysis & Hypothesis Testing
- **Chi-Squared Test 1**: Vehicle body class vs. injury severity — Chi2 = 1025.1, p < 0.0001
- **Chi-Squared Test 2**: Weather conditions vs. injury severity — Chi2 = 61.0, p < 0.0001
- Temporal analysis: weekend and nighttime crashes show higher fatality rates
- Age distribution: drivers under 25 are overrepresented in fatal crashes

### 3. Multi-Class Classification
Compared four models for 3-class injury severity prediction:

| Model | Accuracy | F1 (Fatal) | F1 (Injury) | F1 (No Injury) | Macro F1 |
|-------|----------|------------|-------------|----------------|----------|
| Logistic Regression | 62.3% | 0.67 | 0.41 | 0.66 | 0.58 |
| Random Forest | 68.2% | 0.73 | 0.48 | 0.73 | 0.65 |
| MLP Neural Network | 66.5% | 0.71 | 0.46 | 0.71 | 0.63 |
| **CatBoost (Final)** | **71.1%** | **0.77** | **0.54** | **0.77** | **0.69** |

The "Injury" class is hardest to predict (F1 = 0.54) due to overlap with both Fatal and No Injury cases.

### 4. SHAP Feature Importance

Top predictive features (by mean |SHAP value|):
1. Harmful Event Type (0.142)
2. Manner of Collision (0.118)
3. Relation to Road (0.095)
4. Number of Vehicles (0.082)
5. Time of Day (0.071)

Bottom features:
- **Vehicle Body Class: 0.008** (despite Chi2 = 1025)
- **Weather Condition: 0.005** (despite Chi2 = 61)

## Visualizations

### Injury Severity Distribution
![Injury Distribution](visuals/injury_severity_distribution.png)

### Chi-Squared: Body Class vs. Severity
![Body Class](visuals/body_class_severity.png)

### Chi-Squared: Weather vs. Severity
![Weather](visuals/weather_severity.png)

### SHAP Feature Importance
![SHAP](visuals/shap_feature_importance.png)

### Model Comparison
![Models](visuals/model_comparison.png)

### Confusion Matrix (CatBoost)
![Confusion Matrix](visuals/confusion_matrix.png)

## Tools

- **Python**: pandas, numpy, scipy, matplotlib
- **SQL**: Data preparation and feature engineering queries
- **CatBoost**: Gradient-boosted classifier with native categorical feature support
- **SHAP**: Model-agnostic feature importance interpretation

## Takeaway

For road safety policy, crash dynamics and road infrastructure matter far more than weather or vehicle type. Resources should focus on intersection design, speed management, and occupant protection enforcement — not weather-dependent driving advisories that have minimal impact on actual crash severity outcomes.
