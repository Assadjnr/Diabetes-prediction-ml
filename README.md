# Diabetes Risk Prediction Using Supervised Machine Learning

An end-to-end supervised machine learning pipeline that predicts the likelihood of diabetes in patients using diagnostic health measurements. Three classification algorithms: Logistic Regression, Decision Tree, and Random Forest — are implemented, tuned, and rigorously compared.

## Project Overview

Diabetes mellitus is among the most prevalent chronic diseases worldwide. Early identification of at-risk individuals enables timely clinical intervention. This project formulates diabetes prediction as a **binary classification problem** and evaluates three supervised learning approaches on the Pima Indians Diabetes Database.

**Track:** Supervised Learning — Classification
**Best Model:** Random Forest (ROC-AUC: 0.8170, Accuracy: 73.38%, F1-Score: 0.5684)

## Dataset

- **Source:** [Pima Indians Diabetes Database](https://archive.ics.uci.edu/) (UCI Machine Learning Repository / Kaggle)
- **Records:** 768 patients
- **Features:** 8 diagnostic measurements (Glucose, BMI, Blood Pressure, Insulin, Age, Pregnancies, Skin Thickness, Diabetes Pedigree Function)
- **Target:** `Outcome` — 0 (No Diabetes) or 1 (Diabetes)

## Repository Structure

```
diabetes-prediction-ml/
│
├── README.md                          # Project documentation (this file)
├── requirements.txt                   # Python dependencies
├── diabetes.csv                       # Dataset (auto-downloaded by notebook)
│
├── notebooks/
│   └── diabetes_ml_project.ipynb      # Complete analysis notebook
│
├── outputs/
│   ├── eda_visualisations.png         # Exploratory data analysis charts
│   ├── confusion_matrices.png         # Confusion matrices for all models
│   ├── roc_curves.png                 # ROC curve comparison
│   ├── metrics_comparison.png         # Performance metrics bar chart
│   └── feature_importance.png         # Random Forest feature importance
│
├── saved_models/
│   ├── logistic_regression_model.pkl  # Trained Logistic Regression model
│   ├── decision_tree_model.pkl        # Trained Decision Tree model
│   ├── random_forest_model.pkl        # Trained Random Forest model
│   └── standard_scaler.pkl            # Fitted feature scaler
│
├── report/
│   └── Diabetes_Prediction_Technical_Report.docx
│
└── presentation/
    └── Diabetes_Prediction_Presentation.pptx
```

## Methodology

1. **Data Cleaning**: Replaced biologically implausible zero values (Glucose, BloodPressure, SkinThickness, Insulin, BMI) with column medians.
2. **Feature Engineering**: Derived BMI Category, Age Group, and Glucose-to-Insulin Ratio.
3. **Preprocessing**: Stratified 80/20 train-test split; standard scaling applied for Logistic Regression.
4. **Model Training**: Logistic Regression, Decision Tree, and Random Forest classifiers.
5. **Hyperparameter Tuning**: GridSearchCV with 10-fold stratified cross-validation.
6. **Evaluation**:  Accuracy, Precision, Recall, F1-Score, and ROC-AUC on a held-out test set.

## Results

| Model | Accuracy | F1-Score | ROC-AUC |
|---|---|---|---|
| Logistic Regression | *see notebook* | *see notebook* | *see notebook* |
| Decision Tree | *see notebook* | *see notebook* | *see notebook* |
| **Random Forest** | **0.7338** | **0.5684** | **0.8170** |

Random Forest achieved the strongest overall discriminative performance and is the recommended model for this task.

## How to Reproduce

### Prerequisites
- Python 3.11 (via [Anaconda](https://www.anaconda.com/download) recommended)
- Jupyter Notebook

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/Assadjnr/diabetes-prediction-ml.git
cd diabetes-prediction-ml

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Jupyter Notebook
jupyter notebook
```

### Run the Analysis

1. Open `notebooks/diabetes_ml_project.ipynb` in Jupyter Notebook.
2. From the menu, select **Cell → Run All** (or **Kernel → Restart & Run All**).
3. The dataset will be downloaded automatically, no manual steps required.
4. All outputs (charts, trained models) will be generated and saved automatically.

## Software Requirements

See [`requirements.txt`](requirements.txt) for the full list. Core dependencies:

- `pandas`, `numpy` for data manipulation
- `scikit-learn` for machine learning models and evaluation
- `matplotlib`, `seaborn` for visualisation
- `joblib` for model persistence

## Limitations

- Dataset is limited to female patients of Pima Indian heritage, which restricts generalisability to broader populations.
- Class imbalance (~65% non-diabetic vs. ~35% diabetic) affects minority-class recall.
- Several features required imputation of disguised missing values (zeros).

See the full technical report for a complete discussion of limitations, biases, and ethical considerations.

## Author

AHMAD ABUBAKAR (P25EGCP8045). MSc Artificial Intelligence, Ahmadu Bello University, Zaria

## License

This project is submitted for academic purposes as part of a term project assignment.
