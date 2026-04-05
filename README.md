# 💳 Credit Card Fraud Detection with Apache Spark on Amazon EMR

A scalable, end-to-end machine learning pipeline for detecting credit card fraud using **Apache Spark MLlib** and **Logistic Regression**, deployed on **Amazon EMR**. Analyzes 550,000+ European cardholder transactions with near-perfect classification performance.

---

## 📊 Results

| Metric | Score |
|---|---|
| ROC-AUC (Test Set) | **0.9934** |
| PR-AUC (Test Set) | **0.9945** |
| CV PR-AUC Mean (5-fold) | **0.9946** |
| CV PR-AUC Std (5-fold) | **0.0000** |

---

## 🏗️ Architecture

```
Kaggle Dataset
     │
     ▼ Upload
  Amazon S3 (Raw)
  creditcard_2023.csv
     │
     ▼
  Amazon EMR Cluster (Apache Spark + MLlib)
  ┌─────────────────────────────────────────────┐
  │  Load from S3 → Data Cleaning & EDA         │
  │       → Bivariate Analysis                  │
  │       → VectorAssembler                     │
  │       → StandardScaler                      │
  │       → LogisticRegression                  │
  │       → Model Evaluation & Cross-Validation │
  └─────────────────────────────────────────────┘
     │
     ▼
  Amazon S3 (Model Output)
```

---

## 📁 Dataset

- **Source:** [Kaggle — Credit Card Fraud Detection Dataset 2023](https://www.kaggle.com/datasets/nelgiriyewithana/credit-card-fraud-detection-dataset-2023)
- **Size:** 550,000+ rows, 31 columns
- **Features:** `V1`–`V28` (PCA-anonymized), `Amount`, `id`, `Class`
- **Label:** `Class` — `0` = Legitimate, `1` = Fraudulent
- **S3 URI:** `s3://csc555-project-dataset/creditcard_2023.csv`

---

## 🔧 Pipeline Overview

### 1. Data Loading & Caching
- Read CSV from S3 using `spark.read.csv()` with schema inference
- Cached with `df.cache()` to minimize redundant S3 reads

### 2. Data Cleaning
- Verified zero null values across all columns — no imputation needed
- Computed summary statistics and class distribution via `groupBy("Class").count()`

### 3. Feature Engineering
- Feature columns: `V1`–`V28` + `Amount` (29 total); `id` excluded
- `Class` renamed to `label` for Spark MLlib compatibility
- **Stratified train/test split** (80/20) preserving fraud rate in both partitions

### 4. Exploratory Data Analysis
- Class distribution analysis confirmed meaningful class imbalance
- Standardized Mean Difference (SMD) computed per feature; top discriminating features:
  - **V4, V11** — strong positive separation
  - **V12, V14** — strong negative separation
- L2 norm of mean difference vector ≈ **4.7**, Mahalanobis distance **D ≈ 3.6**
- Correlation heatmaps computed per class; V features largely uncorrelated (expected from PCA)

### 5. Model — Logistic Regression
Selected based on:
- Strong linear separability confirmed by EDA (D ≈ 3.6, high SMD values)
- Interpretable coefficients
- Efficient gradient-based convergence
- Native distributed support via Spark MLlib
- Calibrated probability outputs for threshold-based decisions

### 6. Evaluation
- Primary metric: **PR-AUC** (preferred over accuracy for imbalanced datasets)
- **5-fold cross-validation** with stratified splits
- Final model saved to S3 output bucket

---

## ⚙️ Tech Stack

| Component | Technology |
|---|---|
| Compute | Amazon EMR |
| Processing | Apache Spark (PySpark) |
| ML | Spark MLlib |
| Storage | Amazon S3 |
| Language | Python |

---

## 🚀 Getting Started

### Prerequisites
- AWS account with EMR and S3 access
- Python 3.x
- PySpark

### Setup

1. **Clone the repo**
   ```bash
   git clone https://github.com/<your-username>/credit-card-fraud-detection.git
   cd credit-card-fraud-detection
   ```

2. **Upload dataset to S3**
   ```bash
   aws s3 cp creditcard_2023.csv s3://your-bucket/creditcard_2023.csv
   ```

3. **Launch EMR cluster** with Spark installed (or use an existing cluster)

4. **Update the S3 path** in the script to point to your bucket

5. **Submit the Spark job**
   ```bash
   spark-submit fraud_detection.py
   ```

---

## 📈 Key Findings

- The dataset had a **~50/50 class split** in this version, unlike real-world fraud datasets
- PCA-derived features V4, V11, V12, and V14 are the strongest fraud indicators
- Logistic Regression achieved near-perfect PR-AUC with **zero cross-validation variance**, demonstrating excellent generalization
- Stratified splitting was essential to preserve fraud rates across train/test partitions

---

## 🔮 Future Work

- Benchmark **Random Forest** and **Gradient Boosted Trees** (Spark MLlib) against the Logistic Regression baseline
- Explore threshold tuning for precision/recall trade-offs in production settings
- Add SHAP-based feature importance for model explainability
- Test on real-world heavily imbalanced fraud datasets

---

## 📚 Course

**CSC555 — Mining Big Data**

---

## 📄 License

This project is for academic purposes. Dataset sourced from Kaggle under its respective terms of use.
