# Diabetes Risk Prediction using Machine Learning

## Project Overview

This project uses Machine Learning to predict whether an individual is likely to have diabetes based on medical and demographic features.

The project explores data preprocessing, exploratory data analysis (EDA), feature encoding, feature scaling, Logistic Regression and handling class imbalance using SMOTE.

## Dataset

**Dataset:** Diabetes Prediction Dataset

**Source:** [Kaggle – Diabetes Prediction Dataset](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset)

The dataset contains 100,000 records and 9 columns.

### Features

- Gender
- Age
- Hypertension
- Heart Disease
- Smoking History
- BMI
- HbA1c Level
- Blood Glucose Level

**Target:** Diabetes (0 = No, 1 = Yes)

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- PyCharm
- Git and GitHub

## Project Structure

```text
DiabetesRiskPrediction/
│
├── dataset/
│   └── diabetes_prediction_dataset.csv
│
├── src/
│   ├── inspect_data.py
│   ├── eda.py
│   └── train_model.py
│
├── models/
├── notebooks/
├── reports/
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Data Preprocessing

The following preprocessing steps were performed:

1. Dataset inspection and analysis.
2. Missing value verification.
3. Duplicate record removal.
4. Categorical feature encoding using One-Hot Encoding.
5. Numerical feature scaling using StandardScaler.
6. Train-test splitting (80:20).
7. Class imbalance handling using SMOTE.

## Machine Learning Model

**Algorithm:** Logistic Regression

Two experiments were conducted:

1. Logistic Regression trained on the original training dataset.
2. Logistic Regression trained on the SMOTE-balanced training dataset.

## Model Evaluation

| Metric | Original Model | SMOTE Model |
|---|---:|---:|
| Accuracy | 95.96% | 88.36% |
| Diabetic Precision | 87.08% | 42% |
| Diabetic Recall | 63.86% | 87.91% |
| Diabetic F1-score | 73.63% | 57% |

### Key Findings

- The original model achieved higher overall accuracy.
- SMOTE improved diabetic-class recall.
- The SMOTE model reduced false negatives from 613 to 205.
- However, SMOTE increased false positives from 162 to 2,033.
- This demonstrates the trade-off between precision and recall when handling imbalanced datasets.

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/ayushhhhhhhah/DiabetesRiskPrediction.git
```

Navigate into the project:

```bash
cd DiabetesRiskPrediction
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset from Kaggle and place the CSV file inside the `dataset/` directory.

Run the Python scripts using PyCharm with the appropriate working directory configured.

## Future Improvements
