# Performance Evaluation of Categorical Boosting for Customer Churn Prediction with Adaptive Synthetic Sampling

## Overview

Customer churn prediction is a class-imbalanced problem in which finding the customers who are about to leave matters
more than overall accuracy. In a recent leakage-controlled benchmark of nine classifiers on a telecom dataset of
7,043 customers, the k-nearest neighbours (K-NN) classifier was the weakest and least stable model.

This research proposes **Categorical Boosting (CatBoost)**, a gradient boosting algorithm with ordered boosting and
symmetric (oblivious) trees, as a replacement for K-NN. The proposed model is evaluated under a strictly controlled
protocol, so that any difference in performance can be attributed to the classifier alone, and it is compared with
both the replaced model (K-NN) and the strongest published model (LightGBM) using paired statistical tests.

## Key findings

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|
| K-NN (replaced) | 0.5770 | 0.4051 | **0.8882** | 0.5346 | 0.8246 | 0.5708 | 0.2178 |
| LightGBM (best published) | 0.8430 | 0.6827 | 0.7659 | **0.7212** | 0.9094 | 0.7916 | 0.1054 |
| **CatBoost (proposed)** | **0.8437** | **0.6909** | 0.7466 | 0.7168 | **0.9109** | **0.7971** | **0.1048** |

Mean over 25 folds (5 × 5 repeated stratified cross-validation). Lower Brier score is better.

- CatBoost raised the F1 score of the replaced K-NN model from 0.5346 to 0.7168 and was better in all 25 folds
  (Wilcoxon p < 0.0001, rank-biserial r = 1.00).
- Against LightGBM, CatBoost achieved a significantly higher PR-AUC (0.7971 vs 0.7916, Holm-adjusted p = 0.0034),
  with no significant difference in F1 (Holm-adjusted p = 0.2554); LightGBM kept a significantly higher recall.
- CatBoost had the highest accuracy, precision, ROC-AUC and PR-AUC and the lowest Brier score among the ten models
  compared in the paper, and the smallest fold-to-fold variation in six of the seven metrics.

![Fold-level F1 of K-NN, LightGBM and CatBoost](results/boxplot_catboost_comparison_bw.png)

## Method

- **Proposed classifier:** CatBoost, tuned over iterations {100, 200, 300}, learning rate {0.01, 0.05, 0.1, 0.2}
  and depth {4, 6, 8}
- **Class imbalance:** ADASYN, fitted inside the training folds only
- **Validation:** repeated stratified 5-fold cross-validation with 5 repeats (25 folds), seed 42
- **Tuning:** randomised search with 12 iterations and an inner 3-fold cross-validation, scoring F1
- **Decision threshold:** chosen on the training fold to maximise F1, then applied to the validation fold
- **Statistical testing:** paired Wilcoxon signed-rank test with Holm correction, rank-biserial r and Cohen's d_z

## Repository structure

| File | Description |
|---|---|
| `churn_benchmark21_catboost.ipynb` | Full experiment notebook; the proposed experiment is in Section 18 |
| `telecom_customer_churn.csv` | Maven Analytics telecom churn dataset (7,043 customers, 26.5% churn) |
| `results/folds_catboost_comparison.csv` | Metrics of each model on each of the 25 folds |
| `results/summary_catboost_comparison.csv` | Mean and standard deviation over the 25 folds |
| `results/wilcoxon_catboost.csv` | Wilcoxon tests on F1 with effect sizes |
| `results/wilcoxon_catboost_vs_lightgbm_all_metrics.csv` | Wilcoxon tests with Holm correction on all seven metrics |
| `results/hyperparameters_catboost_comparison.csv` | Most frequently selected hyperparameters |
| `results/boxplot_catboost_comparison_bw.png` | Fold-level F1 boxplot |
| `requirements.txt` | Library versions |

## Reproducing the results

1. Open `churn_benchmark21_catboost.ipynb` in Google Colab.
2. Upload `telecom_customer_churn.csv` to `/content`.
3. Select the first cell of Section 18 (18.1) and choose **Runtime > Run after**.
4. The full run takes about 3 hours on a standard Colab CPU runtime; all result files are written to `results/`.

Environment used: Google Colab, Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores, 12 GiB RAM, no GPU, Python 3.13.18
(library versions in `requirements.txt`).

## Acknowledgements

The evaluation protocol, the dataset and Sections 1 to 17 of the notebook come from the open-source benchmark of
F. L. Ajani, O. A. Alimi, S. P. Moyane and O. O. Olugbara, "Performance evaluation of single and ensemble models for
customer churn prediction analysis," *Informatics*, vol. 13, no. 10, p. 159, 2026,
doi: [10.3390/informatics13100159](https://doi.org/10.3390/informatics13100159)
([original repository](https://github.com/fatimah1682/customer-churn-prediction)). These sections are kept unchanged
so that the proposed model is compared under exactly the same conditions as the published results.
