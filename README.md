# Flood Probability Prediction

**Supervised Machine Learning | Regression**

A machine learning project that explores and predicts flood probability using regression algorithms. This project focuses on data preprocessing, exploratory data analysis, feature scaling, model training, and performance evaluation.

The main objective is to compare different regression algorithms and understand their performance in predicting flood probability.

---

## Overview

This project uses a dataset containing various features related to flood probability. The `FloodProbability` column is used as the target variable.

Three regression algorithms are implemented and evaluated to compare their prediction performance.

**Learning Approach:** Supervised Learning  
**Problem Type:** Regression  
**Target Variable:** `FloodProbability`

## Machine Learning Models

| Algorithm | Description |
|---|---|
| LARS | Least Angle Regression for linear prediction |
| Linear Regression | Models linear relationships between features and target |
| Gradient Boosting Regressor | Combines multiple decision trees to improve prediction performance |

## Workflow

### 1. Data Loading
- Load the dataset using Pandas.
- Inspect dataset structure and statistical information.
- Identify missing values.

### 2. Data Preprocessing
- Check missing values.
- Detect potential outliers using the Interquartile Range (IQR) method.
- Apply StandardScaler to numerical features.
- Check duplicate records.

### 3. Exploratory Data Analysis (EDA)
- Visualize data distributions using histograms.
- Analyze outliers using boxplots.
- Examine feature correlations with the target variable.
- Identify relationships between numerical features.

### 4. Model Development
- Separate features (X) and target (y).
- Split the dataset into training and testing sets.
- Train three regression algorithms.
- Generate predictions using test data.

### 5