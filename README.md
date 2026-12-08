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

### 5. Model Evaluation
Evaluate each model using:

| Metric | Purpose |
|---|---|
| MAE | Measures average absolute prediction errors |
| MSE | Measures average squared prediction errors |
| R² Score | Measures how well the model explains target variance |

---

## Technologies & Libraries

- **Python** – Main programming language
- **Pandas** – Data manipulation and analysis
- **Seaborn** – Statistical data visualization
- **Matplotlib** – Data visualization
- **Scikit-learn** – Machine learning algorithms, preprocessing, and evaluation

---

## Project Structure

```text
Supervised-Learning-Regression-Regresi-/
│
├── main.py
├── train.csv
└── README.md
```

**Dataset:** The program requires `train.csv` in the project root directory. Make sure the dataset is available before running the script.

---

## Installation & Setup

**1. Clone the repository**

```bash
git clone https://github.com/fangri98/Supervised-Learning-Regression-Regresi-.git
```

**2. Navigate to the project directory**

```bash
cd Supervised-Learning-Regression-Regresi-
```

**3. Create a virtual environment**

```bash
python -m venv .venv
```

**4. Activate the virtual environment (Windows)**

```bash
.venv\Scripts\activate
```

**5. Install dependencies**

```bash
pip install pandas seaborn matplotlib scikit-learn
```

**6. Run the project**

```bash
python main.py
```

---

## Results & Evaluation

The project compares three regression models based on their MAE, MSE, and R² scores.

The evaluation results are displayed in a Pandas DataFrame, allowing the performance of each model to be compared.

No model performance values are reported here because they depend on the dataset and execution results.

---

## Key Learning Outcomes

Through this project, I explored:

- Supervised Machine Learning concepts.
- Regression algorithms and their differences.
- Data preprocessing techniques.
- Exploratory Data Analysis (EDA).
- Feature scaling and data preparation.
- Model training, prediction, and evaluation.
- Comparing machine learning model performance.

---

## Author

**Ridho Oktapia Rahman**

Machine Learning & AI Engineering Enthusiast

[GitHub Profile](https://github.com/fangri98)

---

*This project is part of my journey in learning Machine Learning and developing practical AI engineering skills.*