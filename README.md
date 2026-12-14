# Explainable Machine Learning for Heart Disease Prediction Using Feature Selection Techniques

MSc Individual Research Project (7005SCN), Coventry University, 2025/26.

This repository contains the code artefact (`Venkatesh_Code_File.ipynb`) for the dissertation *"Explainable Machine Learning for Heart Disease Prediction Using Feature Selection Techniques"*. This README explains what was done, why it was done and how to reproduce it, step by step.


Student id: 16818891


Module supervisor: Babak Jamshidi
---

## 1. Project at a glance

| Item | Description |
|---|---|
| **Problem** | Predict whether a patient has heart disease (`heart_disease` = 1) or not (0) from clinical measurements, and explain which measurements drive the prediction. |
| **Aim** | Develop and compare feature-selection-driven machine learning models for accurate and explainable heart disease prediction. |
| **Data** | Public secondary dataset: [`sanadf234/Heart-Disease-Prediction-dataset`](https://huggingface.co/datasets/sanadf234/Heart-Disease-Prediction-dataset) on Hugging Face (`heart_disease_prediction.csv`, about 5 MB, Apache-2.0 licence). |
| **Feature selection** | RFE, Lasso (L1-regularised logistic regression), Mutual Information |
| **Classifiers** | SVM (RBF), K-Nearest Neighbours, Random Forest |
| **Class imbalance** | SMOTENC, applied inside each cross-validation fold |
| **Explainability** | SHAP (TreeExplainer on the best model) |
| **Language and platform** | Python 3, Google Colab |

### Research questions
1. How do SVM, KNN and Random Forest compare when trained on different feature subsets?
2. Which feature selection method gives the strongest predictive performance across the three classifiers?
3. Which clinical features contribute most to heart disease predictions according to SHAP?

---

## 2. Dataset

* **Size:** 54,897 rows and 14 columns. No missing values and no duplicate rows (ignoring `id`).
* **Target:** `heart_disease` (1 = present: 78.85 %, 0 = absent: 21.15 %). The classes are imbalanced, with a ratio of about 3.7 : 1.
* **Predictors (12):**
  * Numeric: `age`, `resting_bp`, `cholesterol`, `max_heart_rate`, `oldpeak`, `fasting_blood_sugar` (0/1)
  * Categorical: `gender`, `chest_pain_type`, `resting_ecg`, `exercise_angina`, `slope`, `thal`
* `id` is an identifier and is dropped.
* **Caveat:** the dataset's origin and collection process could not be verified. Its values are close to uniformly distributed, so it may be synthetic. This is stated as a limitation in the dissertation.

> **To run the notebook:** download `heart_disease_prediction.csv` from the Hugging Face link above and upload it to Colab. The path is set in the config cell (`DATA_PATH`). If your file is named `heart_disease_prediction.csv`, change `DATA_PATH` to match.

---

## 3. How to run

1. Open the notebook in Google Colab (or Jupyter).
2. Upload `heart_disease_prediction.csv` to `/content/`.
3. Check `DATA_PATH` in Section 0, then choose **Runtime → Run all**.
4. The first cell installs `shap` and `imbalanced-learn`.


google colob Link: https://colab.research.google.com/drive/1pmEQ-35uuXfig1PtiALlCXzOzDc6kTCm

**Runtime:** about 1 to 1.5 hours on the free Colab CPU. Most of this is hyper-parameter tuning of the 12 models. Everything is seeded (`SEED = 42`), so results are reproducible.

**Main settings (Section 0):**

| Setting | Value | Meaning |
|---|---|---|
| `SEED` | 42 | Fixed random seed |
| `TEST_SIZE` | 0.20 | 80 % train / 20 % test |
| `K_FEATURES` | 8 | Number of features kept by RFE and Mutual Information |
| `TUNE_SAMPLE` | 8000 | Training subsample used for the hyper-parameter search (speed) |
| `N_ITER` | 8 | Random-search iterations per model |
| `USE_SMOTE` | True | Oversample the minority class inside CV folds |
| `N_BOOT` | 300 | Bootstrap resamples for confidence intervals |
| `SHAP_N` | 500 | Test rows explained by SHAP |
| `TIE_TOL` | 0.001 | CV-F1 gap treated as a tie when selecting the best model |

---

## 4. What  did, step by step

The notebook sections match the dissertation chapters (mainly Chapters 3, 4 and 6).

### Step 0. Setup and configuration
Libraries are imported, a random seed is fixed and the settings are defined. Helper functions `save_table()` and `save_fig()` save every result to `outputs/`.

### Step 1. Load data and overview
The CSV is loaded (54,897 × 14). A table of data types, unique values and an example row is saved (**T1**).

### Step 2. Data quality checks
* Missing values: none (**T2**).
* Duplicates: none.
* Class distribution: 78.85 % positive and 21.15 % negative (**T3**, **F1**). This is why SMOTE and F1/AUC are used and not accuracy alone.

### Step 3. Exploratory data analysis (EDA)
* Histograms and KDE plots of the numeric features by class (**F2**).
* Boxplots by class (**F3**).
* Heart-disease rate for each category level (**T5**, **F4**).
* Correlation matrix of the encoded features and correlation with the target (**F5**, **T6**).

  The numeric features `age`, `resting_bp`, `cholesterol`, `oldpeak` and `fasting_blood_sugar`, together with `exercise_angina`, have a correlation of about 0.24 to 0.30 with the target. The other features have almost none.

### Step 4. Pre-processing and stratified train/test split
* Drop `id`. Split into **80 % train (43,917 rows) and 20 % test (10,980 rows)**, stratified by the target.
* A `ColumnTransformer` applies `StandardScaler` to the numeric columns and `OneHotEncoder(drop="first")` to the categorical columns. This gives **17 encoded features**.
* Scaling and encoding are **fitted on the training set only**, which avoids data leakage (**T7**).
* A 5-fold `StratifiedKFold` object is created for later use.

### Step 5. Leakage and sanity check
Before comparing models, the notebook checks whether any single feature, or a shallow tree, predicts the target almost perfectly.
* A depth-3 tree on each single feature shows that only six features have signal (AUC about 0.68): `age`, `oldpeak`, `fasting_blood_sugar`, `resting_bp`, `exercise_angina` and `cholesterol`. The rest are close to 0.50, which is chance (**T8**, **F6**).
* A decision tree of increasing depth shows that accuracy and AUC rise from about 0.82 at depth 2 to **0.9999 at depth 6 and above** (**T9**).

This suggests that the target is almost a deterministic function of the six informative features. The dataset is therefore likely synthetic or rule-based, and it explains why Random Forest reaches perfect scores later. This is reported as a limitation.

### Step 6. Feature selection (training set only)
Three methods are used to build three reduced feature sets, plus the "All features" baseline.

| Method | How it works | Features kept |
|---|---|---|
| **RFE** | Recursively removes the weakest feature using logistic regression, down to 8 | 8 |
| **Lasso (L1)** | L1-penalised logistic regression. `C` is chosen by the **1-standard-error rule** (the sparsest model within 1 SE of the best CV F1, `C ≈ 0.0193`) | 9 |
| **Mutual Information** | Ranks features by statistical dependence on the target (non-linear too) and keeps the top 8 | 8 |
| **All features** | Baseline with no selection | 17 |

Outputs: selection table (**T10**), set sizes (**T11**), plots (**F7a–c**) and an agreement heatmap (**F8**). The Jaccard overlap between methods is high: RFE–Lasso 0.89, RFE–MI 0.78 and Lasso–MI 0.70 (**T12**).

### Step 7. Model training and hyper-parameter tuning (with SMOTE)
3 classifiers × 4 feature sets = **12 pipelines**.

* Each pipeline is `SMOTENC → classifier`, built with `imblearn.Pipeline`. Oversampling happens **only on the training part of each CV fold**, never on validation folds or the test set.
* SMOTENC is used because the data mixes numeric and one-hot columns. Plain SMOTE would create invalid values such as 0.37 for a 0/1 column.
* `class_weight="balanced"` is switched off when SMOTE is on, so the imbalance is not corrected twice.
* Tuning uses `RandomizedSearchCV` (5-fold stratified, scoring = F1) on an 8,000-row stratified subsample for speed. The best pipeline is then **refitted on the full training set**.
* Search space:
  * SVM: `C` ∈ {0.1, 1, 10, 100}, `gamma` ∈ {scale, 0.01, 0.1}, RBF kernel
  * KNN: `k` ∈ {3, 5, 7, 11, 15, 21}, weights ∈ {uniform, distance}, `p` ∈ {1, 2}
  * Random Forest: `n_estimators` ∈ {200, 300, 500}, `max_depth` ∈ {None, 8, 12, 20}, `min_samples_leaf` ∈ {1, 2, 5}, `max_features` ∈ {sqrt, log2}
* Training class balance changes from 34,628 positive / 9,289 negative to 34,628 / 34,628 after SMOTE (**T13b**). The best parameters and CV F1 are in **T13**.

### Step 8. Evaluation on the held-out test set
The test set is used **only once**, here. Accuracy, precision, recall, F1 and ROC-AUC are computed for all 12 models (**T14**), with:
* Metric bar charts (**F9**) and F1/AUC heatmaps (**F10**)
* ROC curves (**F11**) and precision–recall curves (**F12**)
* Confusion matrices of all 12 models (**F13**)
* Change versus the all-features baseline (**T15**, **F14**) and F1 versus training time (**F15**)

**Best-model selection rule:** the best model is chosen by **cross-validation F1, not by the test set**. Models within 0.001 of the top CV F1 count as tied, and the one with the fewest features wins. The four Random Forest models tied, so the winner is **RFE + Random Forest (8 features, CV F1 = 0.9990)**.

### Step 9. Bootstrap 95 % confidence intervals
300 bootstrap resamples of the test set give 95 % CIs for F1 and AUC (**T16**, **F16**). This shows whether differences between feature-selection methods are real or just noise.

### Step 10. SHAP explainability (best model)
`shap.TreeExplainer` explains the best model on 500 test rows.
* Beeswarm and bar plots (**F17**, **F18**) and a ranked importance table (**T17**)
* A waterfall plot for one individual patient (**F21**)
* Agreement between SHAP and the feature-selection methods, using Spearman correlation (**T18**, **T19**, **F19**)

### Step 11. Summary and download
Top-5 models table (**T20**), a printed summary, and the zip of all outputs.

---

## 5. Key results (held-out test set, 10,980 rows)

| Feature set | SVM (F1) | KNN (F1) | Random Forest (F1) |
|---|---|---|---|
| All features (17) | 0.9694 | 0.9262 | 1.0000 |
| RFE (8) | 0.9820 | **0.9752** | 1.0000 |
| Lasso (9) | 0.9774 | 0.9633 | 1.0000 |
| Mutual Info (8) | **0.9826** | 0.9733 | 1.0000 |

* **Random Forest** is perfect (accuracy, F1 and AUC = 1.0) on every feature set. Feature selection therefore made no difference to it.
* **SVM** and **KNN** both improved with feature selection. KNN gained the most (F1 0.926 → 0.975 with RFE), because it is sensitive to noisy features.
* **Best model chosen by CV:** RFE + Random Forest, 8 features.
* **SHAP top features:** `age` (0.161), `oldpeak` (0.158), `exercise_angina` (0.157), `cholesterol` (0.153), `resting_bp` (0.151) and `fasting_blood_sugar` (0.150). All other features have a mean |SHAP| of about 0.0003. This agrees with the leakage check in Step 5.
* SHAP agrees with Mutual Information (Spearman ρ = 0.83) and moderately with Lasso (ρ = 0.52).

### Answers to the research questions
1. **Model comparison:** Random Forest > SVM > KNN. Random Forest is perfect on all subsets, SVM reaches F1 ≈ 0.97–0.98 and KNN ≈ 0.93–0.98.
2. **Best feature selection method:** the three methods are very close (Jaccard overlap 0.70–0.89). Mutual Information is best for SVM, RFE is best for KNN, and there is no difference for Random Forest.
3. **Most important clinical features (SHAP):** age, oldpeak, exercise-induced angina, cholesterol, resting blood pressure and fasting blood sugar.

---

## 6. How data leakage was avoided

* Scaling, encoding and feature selection are fitted **on the training data only**.
* SMOTENC runs **inside** the cross-validation pipeline, so validation folds and the test set are never oversampled.
* The test set is used **once**, for final evaluation. Model selection uses CV scores.
* A fixed seed (42) and stratified splits make the results repeatable.

---

## 7. Limitations

* **Perfect Random Forest scores must be treated with caution.** The decision-tree check shows that the target can be almost perfectly reconstructed from six features. The dataset is probably synthetic or rule-generated, so the results will not necessarily carry over to real patients.
* **Unknown dataset provenance** and **no external validation set**.
* Feature selection was run once on the full training set, before the CV folds. This can make CV scores slightly optimistic.
* Hyper-parameters were tuned on an 8,000-row subsample for speed.
* SMOTE changed the balance of errors rather than overall performance. It reduced SVM false negatives but increased KNN false negatives.
* SHAP shows how the model uses features, **not causal** relationships.
* These models are **research tools, not clinically validated diagnostic systems**.

## 8. Future work
* Validate on independent, real clinical datasets (for example UCI Cleveland or hospital data).
* Investigate the dataset's origin and possible leakage sources.
* Compare SMOTE with cost-sensitive learning and undersampling, and prioritise recall to limit false negatives.
* Test for bias across demographic groups.
* Check the consistency of SHAP explanations across datasets and algorithms.

---

## 9. Output files

All files are saved in `outputs/` (and zipped as `outputs.zip`).

| Prefix | Content |
|---|---|
| `T1`–`T3` | Dataset overview, missing values, class distribution |
| `T5`–`T6` | Categorical disease rates, correlation with target |
| `T7` | Train/test split |
| `T8`–`T9` | Leakage checks (single-feature AUC, tree depth) |
| `T10`–`T12` | Feature selection results, set sizes, Jaccard overlap |
| `T13`, `T13b` | Best hyper-parameters, CV scores, SMOTE class balance |
| `T14`–`T16` | Test results, change vs baseline, bootstrap CIs |
| `T17`–`T19` | SHAP importance and agreement with feature selection |
| `T20` | Top-5 models |
| `F1`–`F21` | Figures: EDA, feature selection, ROC/PR curves, confusion matrices, SHAP |

## 10. Repository structure

```
.
├── Venkatesh_Code_File.ipynb     
├── README.md                     
└── data/heart_disease_prediction.csv   
```

## 11. Requirements

Python 3.10+, `numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn`, `imbalanced-learn`, `shap`.

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn imbalanced-learn shap
```

## 12. Data source and licence

Dataset: *Heart-Disease-Prediction-dataset* by `sanadf234` on Hugging Face (Apache-2.0). Only publicly available secondary data was used; no primary patient data was collected.
