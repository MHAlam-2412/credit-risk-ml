# Credit Risk Prediction using Machine Learning

## Project Overview
This project builds a machine learning model to predict the "Probability of Default (PD)" for loan applicants.  
The objective is to classify borrowers as "default / non-default" using historical credit data, following industry-style credit risk modeling practices.

---

## Dataset
The dataset contains borrower demographics, loan characteristics, and credit history information.

**Target Variable**
- `loan_status`  
  - 1 → Default  
  - 0 → Non-default

**Key Features**
- person_income
- person_emp_length
- loan_amnt
- loan_int_rate
- loan_grade
- loan_percent_income
- credit history variables

---

## Procedure:

### 1. Data Preparation
- Stratified train-test split based on target variable
- Manual data sanity checks (e.g., invalid employment length)
- Separation of numerical and categorical features

### 2. Preprocessing Pipeline
- Missing value imputation
- Categorical encoding
- Feature scaling  
(All preprocessing handled using sklearn pipelines)

---

## Models Used
- Logistic Regression (baseline, interpretable)
- Decision Tree (non-linearity benchmark)
- Random Forest (performance model)

---

## Model Evaluation
- Cross-validated ROC-AUC for model comparison
- Final evaluation on hold-out test set
- KS statistic used to assess class separation
- Threshold selected based on KS maximization

---

## Results
- Random Forest achieved the highest ROC-AUC
- KS-based threshold selected for classification
- Final model achieved:
  - High precision (conservative decisioning)
  - Reasonable recall for default detection

---

## Prediction on New Data
The trained model can take a **new CSV file** (same feature schema) and output:
- Predicted Probability of Default (PD)
- Final default / non-default classification using fixed threshold

---

## Project Structure:
credit-risk-ml/
│── src/
│── models/
│── data_files/
│── notebook/
│── README.md

-----------------------------

## Technologies Used
- Python
- Pandas, NumPy
- Scikit-learn
- Joblib
- VS Code
- GitHub

---

## Key Learnings
- End-to-end credit risk modeling workflow
- Proper use of stratification, ROC-AUC, and KS statistics
- Business-driven threshold selection
- Model packaging and version control

---

## Author
Md Hamid Alam,
Undergrad @IIT_Patna,


