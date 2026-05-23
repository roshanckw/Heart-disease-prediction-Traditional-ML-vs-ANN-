# Heart Disease Prediction — Traditional ML vs ANN

A comparative study of traditional machine learning models (Logistic Regression, Random Forest, SVM) against an Artificial Neural Network (ANN) for binary classification of heart disease using the Cleveland Heart Disease Dataset.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Models](#models)
- [Results](#results)
- [Key Findings](#key-findings)
- [How to Run](#how-to-run)

---

## Project Overview

Heart disease is one of the leading causes of death worldwide. Early detection is critical — but diagnosing it requires analysing multiple clinical measurements simultaneously, and different professionals can reach different conclusions. This project explores whether machine learning models can reliably classify heart disease presence from patient clinical data.

The project is split into two parts:

- **Group work:** Data preprocessing, feature exploration, and training/evaluating three traditional ML models (Logistic Regression, Random Forest, SVM)
- **Individual work:** Designing and evaluating an ANN using Keras/TensorFlow, then comparing it against the traditional models

---

## Dataset

**Source:** [UCI Machine Learning Repository — Cleveland Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)

| Property | Detail |
|----------|--------|
| Records | 303 patient records |
| Features | 13 clinical features |
| Target | Binary (0 = no disease, 1 = disease present) |
| Origin | Cleveland Clinic Foundation (Robert Detrano et al., 1989) |

### Features

| Feature | Description |
|---------|-------------|
| Age | Patient age in years |
| Sex | Gender (1 = male, 0 = female) |
| CP | Chest pain type (4 categories) |
| Trestbps | Resting blood pressure (mm Hg) |
| Chol | Serum cholesterol (mg/dl) |
| FBS | Fasting blood sugar > 120 mg/dl (1 = true) |
| Restecg | Resting ECG results (0, 1, 2) |
| Thalach | Maximum heart rate achieved |
| Exang | Exercise-induced angina (1 = yes) |
| Oldpeak | ST depression induced by exercise |
| Slope | Slope of peak exercise ST segment |
| CA | Number of major vessels visible (0–3) |
| Thal | Thalassemia type (3/6/7) |

> **Note:** The original target column had values 0–4. These were converted to binary: 0 = no disease, 1 = disease present.

---

## Tech Stack

| Purpose | Tools |
|---------|-------|
| Data Processing | Python, Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Traditional ML | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Environment | Jupyter Notebook |

---



## Methodology

### 1. Data Preprocessing
- Detected hidden missing values stored as `"?"` — replaced with `NaN` using `df.replace("?", np.nan)`
- Missing values were only in `ca` and `thal` (categorical columns) — rows dropped using `df.dropna()` to avoid invalid category imputation
- Converted target column from 0–4 scale to binary (0/1) using a lambda function
- Applied one-hot encoding (`pd.get_dummies()`) to categorical features: `cp`, `restecg`, `slope`, `thal`, `ca`
- Used `drop_first=True` to avoid the dummy variable trap
- Applied `StandardScaler` fitted **only on training data** to prevent data leakage
- Train/test split: **80% training / 20% testing**

### 2. Feature Exploration
- Summary statistics (`df.describe()`)
- Class distribution — dataset slightly imbalanced but within manageable 80:20 ratio
- Feature histograms for all variables
- Boxplots by target class — thalach and oldpeak showed clearest class separation
- Histograms by target class — disease patients cluster at lower heart rates (130–150 bpm vs 160–180 bpm for healthy patients)
- Correlation heatmap — top correlations with target:
  - Oldpeak: +0.43 (higher ST depression → higher disease risk)
  - Thalach: −0.42 (lower max heart rate → higher disease risk)
  - Exang: +0.43

---

## Models

### Traditional ML Models (Group Work)

**Logistic Regression**
- Baseline binary classifier
- Outputs probability scores for ROC-AUC calculation
- Good interpretability for clinical context

**Random Forest**
- Ensemble of decision trees
- Handles non-linear relationships
- Provides feature importance scores

**Support Vector Machine (SVM)**
- Finds optimal hyperplane maximising class margin
- `probability=True` enabled via Platt scaling for ROC-AUC computation
- Performed well after StandardScaler preprocessing

### ANN (Individual Work)

Built using **Keras inside TensorFlow**:

| Layer | Details |
|-------|---------|
| Input | 20 features (after one-hot encoding) |
| Hidden | 16 neurons, ReLU activation |
| Output | 1 neuron, Sigmoid activation |

**Design choices:**
- **ReLU** in hidden layer — avoids vanishing gradient problem, computationally efficient
- **Sigmoid** in output layer — outputs probability between 0 and 1, standard for binary classification
- **Adam** optimizer — adaptive learning rate, outperforms basic gradient descent
- **Binary crossentropy** loss — standard for binary classification
- **50 epochs**, batch size 16, 20% validation split

---

## Results

### All Models — Full Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.8167 | 0.8000 | 0.7692 | 0.7843 | **0.9005** |
| Random Forest | 0.8000 | 0.7692 | 0.7692 | 0.7692 | 0.8948 |
| SVM | **0.8333** | 0.7857 | **0.8462** | **0.8148** | 0.8937 |
| ANN | 0.8000 | 0.7333 | **0.8462** | 0.7857 | **0.9118** |

### ANN Confusion Matrix

| | Predicted No Disease | Predicted Disease |
|-|----------------------|-------------------|
| **Actual No Disease** | 30 (TN) | 4 (FP) |
| **Actual Disease** | 5 (FN) | 21 (TP) |

51 out of 60 test predictions correct. Only 5 actual disease patients were missed (false negatives).

### Training Curves
- Training accuracy reached ~0.87, validation accuracy ~0.83 at epoch 50
- Gap of ~4% between training and validation — acceptable, no serious overfitting
- Loss curve decreased steadily; validation loss showed some noise but no divergence

---

## Key Findings

**Best overall model for this task: SVM**
- Highest accuracy (83.33%) and F1-Score (0.81)
- Tied with ANN on recall (84.62%) — both missed only 5 out of 26 actual disease cases
- In medical diagnosis, recall is the most critical metric: missing a real disease case is far more dangerous than a false alarm

**ANN performance:**
- Highest ROC-AUC (0.9118) — best at ranking patients by disease risk across all thresholds
- Competitive recall matching SVM despite the small dataset size (303 rows)
- ANN did not clearly outperform traditional models, which is consistent with the literature: traditional models often match or outperform ANNs on small tabular datasets

**Feature importance (Random Forest):**
- Thalach (max heart rate) — most important feature (~0.13 importance score)
- Oldpeak (ST depression) — second most important
- FBS and Restecg — very low importance

**Unexpected finding:**
- Cholesterol and resting blood pressure showed very weak correlations with the target, despite being widely recognised clinical risk factors. This may reflect the small dataset size and warrants further investigation.

---

## How to Run

1. Clone the repo and open `heart_disease_prediction.ipynb` in Jupyter Notebook or Google Colab
2. Run all cells in order — the notebook handles all preprocessing, modelling, and visualisation
3. No additional setup required beyond standard Python ML libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow
```


