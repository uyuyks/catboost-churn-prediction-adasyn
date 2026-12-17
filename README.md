# Categorical Boosting for Customer Churn Prediction with Adaptive Synthetic Sampling

This repository contains the code and results of the paper
**"Performance Evaluation of Categorical Boosting for Customer Churn Prediction with Adaptive Synthetic Sampling"**
(Nurul Khalifatu Sa'diyah, Universitas Nusa Mandiri).

The study replaces the K-Nearest Neighbours (K-NN) classifier in the benchmark of Ajani et al. (2026) with
CatBoost and compares it with K-NN and LightGBM under exactly the same protocol.

## Base study

F. L. Ajani, O. A. Alimi, S. P. Moyane, and O. O. Olugbara, "Performance evaluation of single and ensemble models
for customer churn prediction analysis," *Informatics*, vol. 13, no. 10, p. 159, 2026,
doi: 10.3390/informatics13100159.
Original code and data: https://github.com/fatimah1682/customer-churn-prediction

## Repository contents

| File | Description |
|---|---|
| `churn_benchmark21_catboost.ipynb` | The authors' original notebook (sections 1 to 17, unchanged) plus the proposed experiment in section 18 |
| `telecom_customer_churn.csv` | Maven Analytics telecom churn dataset (7,043 customers), as distributed with the base study |
| `results/folds_catboost_comparison.csv` | Metrics of K-NN, LightGBM and CatBoost on each of the 25 folds |
| `results/summary_catboost_comparison.csv` | Mean and standard deviation over the 25 folds |
| `results/wilcoxon_catboost.csv` | Wilcoxon tests on F1 (CatBoost vs K-NN, CatBoost vs LightGBM) |
| `results/wilcoxon_catboost_vs_lightgbm_all_metrics.csv` | Wilcoxon tests with Holm correction on all seven metrics |
| `results/hyperparameters_catboost_comparison.csv` | Most frequently selected hyperparameters |
| `results/boxplot_catboost_comparison_bw.png` | Fold-level F1 boxplot |
| `requirements.txt` | Library versions |

## Protocol (identical to the base study)

- 30 predictors after removing 7 identifier and leakage columns; churn rate 26.5%
- Stratified 80/20 development/holdout split (seed 42); experiments on the development set (5,634 customers)
- Repeated stratified 5-fold cross-validation, 5 repeats (25 folds), seed 42
- Imputation, one-hot encoding and ADASYN fitted on the training fold only
- Randomised search: 12 iterations, inner 3-fold CV, scoring F1
- Decision threshold chosen on the training fold to maximise F1
- Paired Wilcoxon signed-rank test with Holm correction

## How to run

1. Open `churn_benchmark21_catboost.ipynb` in Google Colab.
2. Upload `telecom_customer_churn.csv` to `/content`.
3. Click the first cell of section 18 (18.1), then choose **Runtime > Run after** (Jalankan setelahnya).
   Sections 1 to 17 are the authors' original cells and do not need to be run.
4. The full run takes about 3 hours on a standard Colab CPU runtime. Results are written to `results/`.

## Environment

Google Colab, Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores, 12 GiB RAM, no GPU.
Python 3.13.18; see `requirements.txt` for library versions.

## Main results (mean over 25 folds)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|
| K-NN | 0.5770 | 0.4051 | 0.8882 | 0.5346 | 0.8246 | 0.5708 | 0.2178 |
| LightGBM | 0.8430 | 0.6827 | 0.7659 | 0.7212 | 0.9094 | 0.7916 | 0.1054 |
| CatBoost (proposed) | 0.8437 | 0.6909 | 0.7466 | 0.7168 | 0.9109 | 0.7971 | 0.1048 |
