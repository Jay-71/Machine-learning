# Smart Queue Congestion & Waiting-Time Predictor

## 1. Project Overview

This project builds a machine learning system to predict hospital queue delay (`TotalDelayTime`) and analyze congestion behavior. The objective is to model operational bottlenecks using temporal, staffing, and occupancy-based features.

The system progresses from simple linear regression baselines to ensemble learning models with temporal feature engineering.

---

## 2. Problem Statement

Public service environments such as hospitals experience unpredictable waiting times due to fluctuating demand and limited resources.

Goals:

* Predict patient delay time
* Understand drivers of congestion
* Evaluate linear vs non‑linear modeling approaches
* Incorporate temporal queue dynamics

---

## 3. Dataset

Dataset: **Hospital Wait Time Data (Kaggle)**
File: `HospitalWaitTImeData.csv`

Target Variable:

* `TotalDelayTime`

Feature Categories:

### Time-Based

* ArrivalHour
* ArrivalDayOfWeek
* ArrivalMonth
* IsWeekend

### Operational

* FacilityOccupancyRate
* ProvidersOnShift
* NursesOnShift
* StaffToPatientRatio

### Clinical / Process

* ConsultationNeeded
* TriageCategory
* AssignedDepartment

### Temporal Lag Features (Engineered)

* Delay_lag1
* Delay_lag2
* Delay_rolling3 (shifted to avoid leakage)
* Delay_rolling6 (shifted to avoid leakage)

These lag features capture short‑term congestion memory in the queue system.

---

## 4. Data Preprocessing

Steps:

1. Convert `TotalDelayTime` to numeric

2. Handle missing categorical values using `'Unknown'`

3. Sort dataset by `ArrivalDateTime`

4. Create temporal features

   * `Delay_lag1 = shift(1)`
   * `Delay_lag2 = shift(2)`
   * `Delay_rolling3 = shift(1).rolling(3)`
   * `Delay_rolling6 = shift(1).rolling(6)`

5. Drop rows with NaN values caused by lag creation

6. Perform **time‑aware train‑test split** (`shuffle=False`)

This ensures that future information is not leaked into the training data.

---

## 5. Modeling Progression

### Phase 1 — Linear Regression (Baseline)

* One‑hot encoding for categorical variables
* StandardScaler applied to numeric variables

Result:

MAE ≈ **48 minutes**

Observation:

Linear models cannot capture queue dynamics or non‑linear interactions between operational variables.

---

### Phase 2 — Regularized Linear Models

Models:

* Ridge Regression (L2)
* Lasso Regression (L1)

Result:

Performance remained similar to the baseline.

Conclusion:

* Multicollinearity was not the main issue
* Queue congestion is inherently non‑linear

---

### Phase 3 — Random Forest Regressor

Changes:

* Removed feature scaling
* Used `OneHotEncoder` without `drop='first'`
* Added temporal lag features

Initial Random Forest (without lag features):

MAE ≈ **49**

Random Forest with lag features:

MAE ≈ **42**

Observation:

Temporal dependency significantly improves predictive performance.

Random Forest successfully captures interactions between operational features and congestion history.

---

### Phase 4 — Gradient Boosting

Model: `GradientBoostingRegressor`

Hyperparameter tuning using **RandomizedSearchCV**.

Result:

MAE ≈ **44**

Observation:

Gradient boosting performed reasonably well but did not outperform Random Forest for this dataset.

---

### Phase 5 — LightGBM

Model: `LightGBMRegressor`

Hyperparameter tuning using **RandomizedSearchCV**.

Best Parameters:

* learning_rate = 0.01
* n_estimators = 200
* max_depth = 5
* num_leaves = 50

Performance:

MAE ≈ **43.46**
RMSE ≈ **54.43**

Observation:

LightGBM improved over standard Gradient Boosting but still performed slightly worse than Random Forest for this dataset.

---

## 6. Model Diagnostics

### 1. Actual vs Predicted Plot

Findings:

* Model tracks mid‑range delays well
* Extreme peaks are underestimated

Reason:

Tree ensemble averaging smooths extreme predictions.

---

### 2. Residual Analysis

Findings:

* Residuals centered around zero
* Variance increases with larger delay values

Conclusion:

The system exhibits **heteroscedasticity**, which is typical for congestion systems.

---

### 3. Feature Importance (Random Forest)

Top influential variables:

* ConsultationNeeded
* FacilityOccupancyRate
* Delay_lag1
* Delay_rolling3
* Delay_lag2
* Delay_rolling6
* StaffToPatientRatio

Insight:

Queue delays depend strongly on both **operational load** and **recent congestion history**.

---

## 7. Key Learnings

1. Linear models are insufficient for congestion prediction
2. Temporal features significantly improve performance
3. Random Forest effectively captures operational feature interactions
4. Ensemble models tend to smooth extreme congestion peaks
5. Leakage prevention is essential when building rolling features
6. Feature engineering contributes more improvement than switching models

---

## 8. Current Best Model

Best Model:

**Random Forest + Temporal Lag Features**

Performance:

MAE ≈ **42 minutes**

This model balances stability, interpretability, and predictive performance.

---

## 9. Potential Improvements

Future work may include:

* Additional lag features (`lag3`, `lag4`, longer rolling windows)
* Hyperparameter tuning of Random Forest
* Time‑series cross‑validation
* Target transformation (log scale)
* Hybrid time‑series + ML models

---

## 10. Project Files

* `HospitalWaitTImeData.csv` — dataset
* `regression_models.ipynb` — linear, ridge, and lasso experiments
* `random_forest.ipynb` — Random Forest modeling and diagnostics
* `boosting_models.ipynb` — Gradient Boosting and LightGBM experiments
* `README.md` — project documentation

---

## 11. Project Strengths

This project demonstrates:

* End‑to‑end machine learning pipeline design
* Time‑aware feature engineering
* Regularization techniques
* Ensemble learning methods
* Model diagnostics and interpretation
* Data leakage awareness

---

## 12. Conclusion

The project evolved from a simple regression baseline into a structured congestion modeling system.

Feature engineering — particularly temporal lag features — provided the largest performance gains.

Among all evaluated models, **Random Forest with lag features delivered the best performance**, indicating that congestion prediction benefits strongly from historical delay signals combined with operational context.

Future improvements will focus on enhanced temporal modeling and more sophisticated ensemble tuning.
