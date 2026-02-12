# Smart Queue Congestion & Waiting-Time Predictor

## 1. Project Overview

This project builds a machine learning system to predict hospital queue delay (`TotalDelayTime`) and analyze congestion behavior. The objective is to model operational bottlenecks using temporal, staffing, and occupancy-based features.

The system evolves from simple linear regression to advanced tree-based ensemble models with temporal feature engineering.

---

## 2. Problem Statement

Public service environments such as hospitals experience unpredictable waiting times due to fluctuating demand and limited resources.

Goal:

* Predict patient delay time
* Understand drivers of congestion
* Evaluate linear vs non-linear modeling approaches
* Incorporate temporal queue dynamics

---

## 3. Dataset

Dataset: Hospital Wait Time Data (Kaggle)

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
* Delay_rolling3 (shifted to avoid leakage)

---

## 4. Data Preprocessing

Steps:

1. Convert target to numeric
2. Handle missing categorical values with 'Unknown'
3. Sort dataset by ArrivalDateTime
4. Create lag features using:

   * shift(1)
   * shift(1).rolling(3)
5. Drop resulting NaNs
6. Time-aware train-test split (shuffle=False)

---

## 5. Modeling Progression

### Phase 1: Linear Regression

* Baseline model
* One-hot encoding for categorical variables
* Standard scaling for numeric features

Result:
MAE ≈ 48

Observation:
Linear structure insufficient for capturing queue dynamics.

---

### Phase 2: Regularized Linear Models

* Ridge Regression (L2)
* Lasso Regression (L1)

Result:
No significant improvement over baseline.

Conclusion:
Multicollinearity not primary issue.
System exhibits non-linear behavior.

---

### Phase 3: Random Forest Regressor

* Removed scaling (not required for trees)
* Used OneHotEncoder without drop='first'
* Added temporal lag features

Initial RF (without lag):
MAE ≈ 49

RF with lag features:
MAE ≈ 42

Observation:
Temporal dependency significantly improves performance.

---

## 6. Model Diagnostics

### 1. Actual vs Predicted Plot

* Model captures mid-range delays
* Underestimates extreme peaks

### 2. Residual Analysis

* Residuals centered around zero
* Increasing variance at higher delay values
* Evidence of heteroscedasticity

### 3. Feature Importance

Top drivers:

* ConsultationNeeded
* FacilityOccupancyRate
* Delay_lag1
* Delay_rolling3
* StaffToPatientRatio

Insight:
Queue delay is primarily driven by operational load and recent congestion memory.

---

## 7. Key Learnings

1. Linear models insufficient for congestion systems
2. Temporal features are critical
3. Random Forest smooths extreme peaks due to averaging
4. Operational features strongly influence delay
5. Leakage must be avoided when engineering rolling features

---

## 8. Current Model Status

Best Model So Far:
Random Forest + Lag Features

MAE ≈ 42

Limitations:

* Peak underestimation
* High variance during extreme congestion

---

## 9. Next Planned Improvements

1. Add deeper lag structure (lag2, lag3, rolling6)
2. Tune Random Forest hyperparameters
3. Experiment with Gradient Boosting
4. Consider log-transforming target for skewed distribution

---

## 10. Project Strength

This project demonstrates:

* End-to-end ML pipeline design
* Feature engineering for time-series systems
* Regularization techniques
* Ensemble learning
* Diagnostic visualization
* Leakage-aware modeling

---

## 11. Conclusion

The project evolved from a simple regression task into a structured congestion modeling system incorporating temporal dynamics and operational constraints.

Random Forest significantly improved performance after lag feature engineering, validating the importance of temporal dependency in queue systems.

Further improvements will focus on peak-sensitive models such as Gradient Boosting.
