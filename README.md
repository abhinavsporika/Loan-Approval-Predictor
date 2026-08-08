<p align="center">
  <h1 align="center">🏦 Loan Approval Predictor</h1>
  <p align="center">
    <strong>End-to-end machine learning pipeline for predicting loan approval outcomes using classification models with comprehensive EDA, feature engineering, and hyperparameter tuning.</strong>
  </p>
  <p align="center">
    <a href="#-key-results">Key Results</a> •
    <a href="#-dataset">Dataset</a> •
    <a href="#-methodology">Methodology</a> •
    <a href="#-model-performance">Model Performance</a> •
    <a href="#-getting-started">Getting Started</a>
  </p>
</p>

---

## 📊 Key Results

| Model | Test Accuracy | Test AUC | Overfitting Gap |
|:---|:---:|:---:|:---:|
| Logistic Regression *(Baseline)* | 91.33% | 0.9728 | +0.35% |
| Naive Bayes | 94.85% | 0.9874 | −1.82% |
| kNN (*k* = 42) | 92.39% | 0.9792 | −0.32% |
| Random Forest *(Initial)* | 97.78% | 0.9982 | +2.22% |
| **Random Forest *(Tuned)*** | **98.13%** | **0.9989** | **+1.52%** |

> **Best Model:** Tuned Random Forest achieved **98.13% test accuracy** and **0.9989 AUC** after hyperparameter optimization via `RandomizedSearchCV` with 5-fold cross-validation — reducing overfitting gap from +2.22% to +1.52%.

---

## 🗂️ Dataset

**Source:** [Kaggle — Loan Approval Prediction Dataset](https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset)

| Property | Value |
|:---|:---|
| Samples | 4,269 |
| Features | 13 (11 numeric, 2 categorical) |
| Target | `loan_status` (Approved / Rejected) |
| Class Balance | ~62% Approved, ~38% Rejected |

### Feature Overview

| Feature | Type | Description |
|:---|:---:|:---|
| `no_of_dependents` | Numeric | Number of applicant's dependents |
| `education` | Categorical | Graduate / Not Graduate |
| `self_employed` | Categorical | Yes / No |
| `income_annum` | Numeric | Annual income (₹) |
| `loan_amount` | Numeric | Requested loan amount (₹) |
| `loan_term` | Numeric | Loan term in months |
| `cibil_score` | Numeric | Credit score (300–900 range) |
| `residential_assets_value` | Numeric | Value of residential assets (₹) |
| `commercial_assets_value` | Numeric | Value of commercial assets (₹) |
| `luxury_assets_value` | Numeric | Value of luxury assets (₹) |
| `bank_asset_value` | Numeric | Value of bank assets (₹) |

---

## 🔬 Methodology

### 1. Data Preprocessing
- Stripped whitespace from categorical text fields
- Binary-encoded categorical features (`education`, `self_employed`, `loan_status`)
- Dropped non-predictive `loan_id` column

### 2. Exploratory Data Analysis (EDA)

Statistical analysis and visualizations to guide feature selection and understand data distributions:

**Correlation Heatmap** — Identifying multicollinearity between asset features, which motivated the `total_assets_value` aggregation.

<p align="center">
  <img src="images/correlation_heatmap.png" alt="Correlation Heatmap" width="700"/>
</p>

**CIBIL Score Distribution by Loan Status** — Clear separation between approved and rejected applications confirmed CIBIL score as the strongest predictor.

<p align="center">
  <img src="images/cibil_boxplot.png" alt="CIBIL Score Boxplot" width="600"/>
</p>

**Education vs. Loan Status** — Stacked bar chart revealing approval patterns across education levels.

<p align="center">
  <img src="images/stacked_bar_chart.png" alt="Education Stacked Bar Chart" width="600"/>
</p>

**Income vs. Loan Amount by Status** — Scatter plot mapping approval boundaries across financial dimensions.

<p align="center">
  <img src="images/income_vs_loan_scatter.png" alt="Income vs Loan Scatter" width="700"/>
</p>

### 3. Feature Engineering
- **Asset Consolidation:** Aggregated four individual asset columns (`residential`, `commercial`, `luxury`, `bank`) into a single `total_assets_value` feature to reduce multicollinearity
- **Skewness & Kurtosis Analysis:** Evaluated distributional properties of asset features to inform preprocessing decisions

### 4. Train-Test Split & Scaling
- **Stratified 80/20 split** preserving class proportions
- **StandardScaler** normalization for distance-based and linear models

### 5. Model Training & Evaluation

Four classification algorithms evaluated with train-vs-test overfitting analysis:

| Model | Approach |
|:---|:---|
| **Logistic Regression** | Linear baseline with scaled features |
| **Gaussian Naive Bayes** | Probabilistic classifier assuming feature independence |
| **kNN (*k* = 42)** | Optimal *k* determined via exhaustive search (*k* = 1–100) using Accuracy and AUC |
| **Random Forest** | Initial (default params) → Tuned via `RandomizedSearchCV` with expanded search space |

### 6. Hyperparameter Tuning (Random Forest)

The best-performing model was further optimized:
- **Strategy:** `RandomizedSearchCV` with 5-fold cross-validation
- **Search Space:** `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `bootstrap`
- **Result:** Test accuracy improved from **97.78% → 98.13%**, overfitting gap reduced from **+2.22% → +1.52%**

---

## 📈 Model Performance

### kNN *k*-Value Optimization

Exhaustive search across *k* = 1 to 100, evaluating both accuracy and AUC to select optimal *k* = 42:

<p align="center">
  <img src="images/knn_k_value_search.png" alt="kNN k-Value Search" width="700"/>
</p>

### Random Forest ROC — Initial vs. Tuned

Side-by-side ROC curves demonstrating the impact of hyperparameter tuning:

<p align="center">
  <img src="images/rf_roc_initial_vs_tuned.png" alt="Random Forest ROC Comparison" width="700"/>
</p>

### Combined ROC Curve Comparison

All models plotted together for direct comparison — Tuned Random Forest dominates with AUC = 0.9989:

<p align="center">
  <img src="images/combined_roc_comparison.png" alt="Combined ROC Curve Comparison" width="700"/>
</p>

### Overfitting & Bias-Variance Analysis

| Model | Train Acc | Test Acc | Gap | Assessment |
|:---|:---:|:---:|:---:|:---|
| Logistic Regression | 91.68% | 91.33% | +0.35% | ✅ No overfitting |
| Naive Bayes | 93.03% | 94.85% | −1.82% | ✅ No overfitting |
| kNN (*k* = 42) | 92.06% | 92.39% | −0.32% | ✅ No overfitting |
| Random Forest (Initial) | 100.00% | 97.78% | +2.22% | ⚠️ Mild overfitting |
| **Random Forest (Tuned)** | **99.65%** | **98.13%** | **+1.52%** | ✅ **Regularized** |

> The tuned Random Forest successfully reduced overfitting through constrained tree growth (`min_samples_split`, `min_samples_leaf`) while maintaining the highest test accuracy and AUC across all models.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Jupyter Notebook or JupyterLab

### Installation

```bash
# Clone the repository
git clone https://github.com/abhinavsporika/Loan-Approval-Predictor.git
cd Loan-Approval-Predictor

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Run the Notebook

```bash
jupyter notebook loan_approval_project.ipynb
```

Select a **Python 3** kernel and run all cells sequentially (**Cell → Run All** or **Shift + Enter** cell by cell).

> **Note:** Ensure `loan_approval_dataset.csv` is in the same directory as the notebook.

---

## 🛠️ Tech Stack

| Category | Tools |
|:---|:---|
| **Language** | Python 3 |
| **Data Manipulation** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Machine Learning** | scikit-learn |
| **Environment** | Jupyter Notebook |

---

## 📁 Project Structure

```
Loan-Approval-Predictor/
├── loan_approval_project.ipynb   # Full analysis notebook (EDA → Modeling → Evaluation)
├── loan_approval_dataset.csv     # Raw dataset (4,269 samples)
├── images/                       # Exported visualizations
│   ├── correlation_heatmap.png
│   ├── cibil_boxplot.png
│   ├── stacked_bar_chart.png
│   ├── income_vs_loan_scatter.png
│   ├── knn_k_value_search.png
│   ├── rf_roc_initial_vs_tuned.png
│   └── combined_roc_comparison.png
└── README.md
```

---

## 👤 Authors

**Abhinav Sai Porika**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/abhinavsporika)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/abhinavsporika)

**Arnav Thakur**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/arnav-thakur-a43230309)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Arnav42800)

**Syed Hoque**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/syed--hoque)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/ImR10)

**Tyler Haleblian**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/tylerhaleblian)

---

<p align="center">
  <sub>⭐ If you found this project useful, consider giving it a star!</sub>
</p>