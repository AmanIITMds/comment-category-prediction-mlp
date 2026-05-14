# 💬 Comment Category Prediction — IIT Madras BS Degree ML Project

[![Kaggle Score](https://img.shields.io/badge/Kaggle%20Score-0.82355-brightgreen)]()
[![Cutoff](https://img.shields.io/badge/Cutoff-0.80-blue)]()
[![Python](https://img.shields.io/badge/Python-3.12-yellow)]()
[![LightGBM](https://img.shields.io/badge/Model-LightGBM-orange)]()

## 🏆 Result
**Public Leaderboard Score: 0.82355** (Cutoff: 0.80 ✅)

---

## 📌 Problem Statement

This project is part of the **IIT Madras BS Degree Machine Learning Practice (MLP) Course**.

The task is a **4-class text classification** problem:
- Each record represents a user-generated comment on an online platform
- Features include the comment text, engagement signals (upvotes, downvotes), emoticons, topic indicators, and demographic metadata
- Goal: Predict the **category label (0, 1, 2, 3)** assigned to each comment

**Dataset:**
- Train: 198,000 records × 15 features
- Test: 102,000 records × 14 features
- Classes: 0 (57.66%), 2 (31.54%), 1 (8.04%), 3 (2.76%) — heavily imbalanced

---

## 🔍 Approach

### Milestone 1 — EDA & Baseline
- Loaded and explored 198,000 training records
- Analyzed class distribution, missing values, text statistics
- Built a DummyClassifier baseline
- Performed statistical analysis and data visualization

### Milestone 2 — Linear Models
- **Logistic Regression** (C=5, saga solver) → Val Accuracy: 0.9074
- **SGD Classifier** (modified_huber loss) → Val Accuracy: 0.8685

### Milestone 3 — Traditional ML
- **Complement Naive Bayes** → Val Accuracy: 0.6804
- **LinearSVC** → Val Accuracy: 0.7980
- **KNN** (cosine similarity, SVD reduced) → Val Accuracy: 0.6241

### Milestone 4 — Ensemble + MLP
- **RandomForest** with RandomizedSearchCV → Val Accuracy: 0.8463
- **AdaBoost** (50 estimators) → Val Accuracy: 0.7956
- **MLP** (128-64-32 architecture) → Val Accuracy: 0.8874
- **Stacking** (RF + AdaBoost + MLP → LR meta) → Val Accuracy: best ensemble

### Final Model — LightGBM
- Best performing model on public leaderboard: **0.82355**

### LightGBM Key Parameters
| Parameter | Value | Reason |
|---|---|---|
| `num_leaves` | 255 | Complex trees for minority class learning |
| `learning_rate` | 0.03 | Slower = better generalization |
| `min_child_samples` | 10 | Helps learn from rare class 3 (2.76%) |
| `feature_fraction` | 0.6 | Reduces overfitting on sparse features |
| `class_weight` | computed | Fine-grained imbalance control |
| `early_stopping` | 100 rounds | Prevents overfitting automatically |

---

## 📊 Model Comparison

| Model | Validation Accuracy |
|---|---|
| DummyClassifier (baseline) | ~0.58 |
| Logistic Regression | 0.9074 |
| SGD Classifier | 0.8685 |
| Complement Naive Bayes | 0.6804 |
| LinearSVC | 0.7980 |
| KNN (cosine + SVD) | 0.6241 |
| MLP (128-64-32) | 0.8874 |
| AdaBoost | 0.7956 |
| RandomForest (tuned) | 0.8463 |
| **LightGBM (final)** | **0.82355 (public)** |

---

## 🧰 Libraries Used

| Library | Purpose |
|---|---|
| `numpy`, `pandas` | Data manipulation |
| `scikit-learn` | ML models and preprocessing |
| `lightgbm` | Final gradient boosting model |
| `scipy.sparse` | Sparse matrix operations |
| `matplotlib`, `seaborn` | Visualization |

---

## 🚀 How to Run

1. Open on Kaggle: Add the competition dataset
2. Run all cells in order
3. Final `submission.csv` is generated automatically

---

## 📈 Key Learnings

- **Sparse TF-IDF features** work better without SVD compression for linear/GBDT models
- **Character-level ngrams** capture subword toxic patterns missed by word-level features
- **Class imbalance** (57% vs 2.76%) must be handled explicitly — `is_unbalance=True` in LightGBM improved minority class prediction significantly
- **Early stopping** on a validation set prevents overfitting and automatically finds optimal number of trees
- **Feature engineering** (log transforms, interaction features, vote ratios) consistently improved scores
