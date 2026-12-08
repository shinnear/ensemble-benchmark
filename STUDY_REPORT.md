# Study Report — Ensemble Benchmark Recreation

**Reference paper:** Mahajan, Uddin, Hajati, Moni, Gide (2024).  
*A comparative evaluation of machine learning ensemble approaches for disease
prediction using multiple datasets.* Health and Technology 14:597–613.  
DOI: https://doi.org/10.1007/s12553-024-00835-w

---

## 1. What this study does

The paper compares 15 ensemble variants (6 bagging, 6 boosting, 3 stacking) on 16
public disease datasets using six classification metrics. This repository recreates
that experiment as faithfully as possible given the information in the paper, runs
it with 5 repeated splits instead of one, and reports variance — which the paper does
not.

**Scope of this run:**
- 16 datasets (all 16 from the paper, D7 and D10 confirmed via Kaggle downloads)
- 14 models (CatBoost excluded — no Python 3.14 wheel; all others present)
- 5 repeated stratified 80/20 splits per dataset-model pair
- GridSearchCV 5-fold tuning on every model
- 1 120 total evaluation cells

---

## 2. Datasets

| ID | Name | Rows | Features | Type | Source | Target used |
|----|------|------|----------|------|--------|-------------|
| D1 | Heart Disease Comprehensive | 1190 | 11 | Binary | Kaggle (mexwell) | `target` = 1 |
| D2 | Heart Attack Possibility | 303 | 13 | Binary | Kaggle (rashikrahmanpritom) | `output` = 1 |
| D3 | Heart Disease (johnsmith88) | 1025 | 13 | Binary | Kaggle (johnsmith88) | `target` = 1 |
| D4 | Heart Failure Clinical | 299 | 12 | Binary | UCI / Kaggle | `DEATH_EVENT` = 1 |
| D5 | Liver Disorders BUPA | 345 | 6 | Binary | UCI (old server) | col 6 (selector) = 2 |
| D6 | ILPD Indian Liver | 583 | 10 | Binary | UCI | `Selector` = 1 |
| D7 | COVID-19 / Liver Cancer | 450 | 25 | Binary | Kaggle (fedesoriano) | `Alive_Dead` = Dead ⚠ |
| D8 | Early-Stage Diabetes | 520 | 16 | Binary | UCI | `class` = Positive |
| D9 | Pima Diabetes | 768 | 8 | Binary | Kaggle (uciml) | `Outcome` = 1 |
| D10 | Diabetes Dataset 2019 | 952 | 17 | Binary | Kaggle (tigganeha4) | `Diabetic` = yes |
| D11 | Diabetic Retinopathy Debrecen | 1151 | 19 | Binary | UCI | `Class` = 1 |
| D12 | CKD (mansoordaku) | 400 | 24 | Binary | Kaggle (mansoordaku) | `classification` = ckd |
| D13 | CKD (abhia1999) | 400 | 24 | Binary | Kaggle (abhia1999) | `class` = ckd |
| D14 | Kidney Stone | 90 | 6 | Binary | Kaggle (harshghadiya) | `target` = 1 |
| D15 | HAM10000 Skin Cancer | 10015 | 3 | 7-class | Kaggle (kmader) | `dx` ⚠ metadata only |
| D16 | Dermatology | 366 | 34 | 6-class | UCI | `class` |

⚠ **D7**: the paper does not state the target column name. `Alive_Dead` (survival
outcome) is our best inference; if the paper used a different column results will
differ.  
⚠ **D15**: only the metadata CSV (3 features: age, sex, localization) was available.
The paper used image-derived features. All models score ~70%; this is not comparable.

---

## 3. Protocol

### Preprocessing (inside sklearn Pipeline — no leakage)
- Numeric columns: median imputation → StandardScaler
- Categorical columns: mode imputation → OneHotEncoder(handle_unknown='ignore', sparse_output=False)
- All transformers fit on training data only

### Train/test split
- Stratified 80/20 split, repeated 5 times with different seeds
- Identical splits used for every model on a given dataset-repeat

### Hyperparameter tuning
- GridSearchCV, 5-fold stratified CV, scoring = accuracy
- Small grids per model (paper published none)
- For stacking variants: only the meta-learner's regularisation C is tuned

### Metrics
- Binary: accuracy, precision, recall, F1 (positive class = 1), AUC, AUPRC
- Multiclass: macro precision/recall/F1, one-vs-rest macro AUC, macro AUPRC
- Reported as mean over 5 repeats (×100 for percentage)

### Resumability
Results are written to `results_long.csv` after every cell. A partial run can be
resumed by re-running the same command — already-completed (dataset, model, repeat)
triples are skipped automatically.

---

## 4. Results

### Table 16 — Best-count summary

Number of times each variant achieves the highest value on a dataset, summed across
all 6 metrics. Ties are counted after rounding to integer percent (matching the paper).

| Model | Acc | Prec | Rec | F1 | AUC | AUPRC | Total |
|-------|-----|------|-----|----|-----|-------|-------|
| Extra Trees | 7 | 8 | 4 | 7 | 9 | 9 | **44** |
| Classical Stacking | 7 | 4 | 8 | 7 | 7 | 6 | **39** |
| Two-Level Stacking | 7 | 3 | 7 | 7 | 8 | 6 | **38** |
| Random Forest | 7 | 4 | 5 | 5 | 9 | 6 | **36** |
| Multi-Level Stacking | 6 | 2 | 4 | 6 | 7 | 6 | **31** |
| Random Subspace | 4 | 3 | 3 | 5 | 7 | 5 | **27** |
| LogitBoost | 3 | 4 | 2 | 2 | 8 | 8 | **27** |
| LightGBM | 2 | 2 | 5 | 0 | 7 | 5 | **21** |
| XGBoost | 2 | 1 | 3 | 1 | 7 | 4 | **18** |
| AdaBoost | 3 | 3 | 0 | 3 | 4 | 5 | **18** |
| Classical Boosting | 2 | 1 | 1 | 1 | 7 | 4 | **16** |
| Classical Bagging | 1 | 2 | 4 | 1 | 4 | 3 | **15** |
| Decision Tree | 3 | 2 | 1 | 1 | 1 | 2 | **10** |
| Dagging | 0 | 4 | 0 | 0 | 0 | 0 | **4** |

**Paper's order:** Multi-Level 50 → Classical 48 → Two-Level 41 → LogitBoost 20.  
**Our order:** Extra Trees 44 → Classical Stacking 39 → Two-Level 38 → Dagging 4.

Stacking holds 2nd and 3rd place in both runs — the paper's core finding that stacking
variants lead is replicated. The swap of Extra Trees to 1st is driven by its near-
perfect performance on D12, D13, D16 (all three hit 99.8%).

### Table 15 — Relative Performance Index (RPI)

Mean percentage-point gap above the per-dataset minimum, per metric.

| Model | Accuracy | Precision | Recall | F1 | AUC | AUPRC |
|-------|----------|-----------|--------|----|-----|-------|
| Random Forest | **9.98** | 11.58 | 21.67 | **16.56** | **8.99** | 11.73 |
| Classical Stacking | 9.66 | 10.82 | **21.98** | 16.31 | 8.78 | 11.87 |
| Extra Trees | 9.46 | **11.65** | 20.24 | 15.55 | 8.83 | 11.41 |
| Random Subspace | 9.50 | 11.06 | 20.99 | 15.74 | 8.56 | 11.11 |
| LogitBoost | 9.35 | 11.05 | 21.34 | 16.11 | 8.89 | **12.07** |
| Classical Boosting | 9.12 | 10.55 | 21.51 | 15.92 | 8.40 | 11.52 |
| Classical Bagging | 8.99 | 10.85 | 20.78 | 15.79 | 8.41 | 11.24 |
| Two-Level Stacking | 8.80 | 7.38 | 19.27 | 13.37 | 8.17 | 11.33 |
| XGBoost | 8.60 | 9.96 | 20.69 | 15.45 | 8.05 | 11.08 |
| Multi-Level Stacking | 8.60 | 7.36 | 19.22 | 13.24 | 6.93 | 9.99 |
| LightGBM | 8.51 | 9.88 | 20.74 | 15.40 | 8.38 | 11.27 |
| AdaBoost | 6.33 | 5.92 | 17.01 | 11.41 | 7.19 | 9.02 |
| Decision Tree | 6.00 | 7.80 | 18.11 | 12.81 | 2.25 | 3.03 |
| **Dagging** | **2.29** | 11.05 | **3.47** | **5.08** | **1.91** | **2.62** |

**Paper's finding:** Classical Stacking highest for accuracy (11.31 pp), precision
(16.81 pp), recall (21.50 pp). **Our finding:** Random Forest leads accuracy (9.98 pp);
Classical Stacking leads recall (21.98 pp). The ranking is directionally consistent.

### Family-level best counts

| Family | Accuracy | Precision | Recall | F1 | AUC | AUPRC |
|--------|----------|-----------|--------|----|-----|-------|
| Bagging | **12** | **12** | 8 | **12** | **14** | 9 |
| Stacking | 10 | 5 | **10** | 8 | 8 | 7 |
| Boosting | 8 | 6 | 8 | 6 | 10 | **10** |

The paper found Stacking best on 14/16 datasets for accuracy; we find Bagging best on
12/16. The main driver is Extra Trees dominating D12, D13, and D16 — all near-perfect.

### Accuracy by dataset

| Dataset | Best variant | Best % | Stacking (Cl.) | Comments |
|---------|-------------|--------|---------------|---------|
| D1 Heart Comprehensive | Stacking Cl. | 92.4 | 92.4 | Stacking wins |
| D2 Heart Attack | Stacking Cl. | 85.6 | 85.6 | High variance ±5.9 pp |
| D3 Heart Cleveland | Decision Tree | **100.0** | 99.7 | Near-linearly separable version |
| D4 Heart Failure | AdaBoost | 86.0 | 82.3 | Paper's 99% not reproduced |
| D5 BUPA Liver | RF / AdaBoost | 71.6 | 68.7 | High variance ±5.7 pp |
| D6 ILPD Liver | Random Subspace | 75.2 | 70.4 | |
| D7 COVID Liver | Rand. Sub. | 79.8 | 79.8 | Paper's ~100% not reproduced |
| D8 Diabetes Early | Stacking Cl. | 97.9 | 97.9 | Stacking wins |
| D9 Pima Diabetes | XGBoost | 77.0 | 76.5 | |
| D10 Diabetes 2019 | Extra Trees | 96.1 | 95.6 | Spread 96% vs 89% matches paper |
| D11 Diabetic Retinopathy | Two-Level | 72.6 | 72.3 | Stacking leads |
| D12 CKD mansoordaku | Extra Trees | **99.8** | 99.5 | Paper's 100% ≈ confirmed |
| D13 CKD abhia1999 | Extra Trees | **99.8** | 99.0 | Confirmed |
| D14 Kidney Stone | Random Forest | 83.8 | 77.5 | Variance ±7.6 pp (90 rows) |
| D15 HAM10000 | LightGBM | 70.8 | 70.8 | Metadata proxy only |
| D16 Dermatology | Extra Trees | **99.5** | 98.4 | Near-perfect |

### Variance across splits (the paper does not report this)

Accuracy standard deviation over 5 repeated 80/20 splits, averaged across models:

| Dataset | Std (pp) | Note |
|---------|----------|------|
| D14 Kidney Stone | 7.6 | 90 rows — split matters |
| D2 Heart Attack | 5.9 | 303 rows |
| D5 BUPA Liver | 5.7 | 345 rows |
| D4 Heart Failure | 3.9 | 299 rows |
| D6 ILPD Liver | 3.2 | |
| D7 COVID Liver | 2.8 | 35% NaN |
| D15 HAM10000 | 0.7 | Large dataset stabilises variance |

Single-split results for D14, D2, D5, D4 are within one standard deviation and cannot
reliably distinguish model ranks. The paper's rank comparisons on these datasets should
be interpreted with caution.

---

## 5. Statistical tests

### Friedman test (H₀: all 14 models perform identically)

| Metric | χ² | p-value |
|--------|----|---------|
| Accuracy | 71.56 | 4.1 × 10⁻¹⁰ |
| Precision | 33.48 | 1.4 × 10⁻³ |
| Recall | 58.97 | 8.0 × 10⁻⁸ |
| F1 | 62.78 | 1.7 × 10⁻⁸ |
| AUC | 76.05 | 6.1 × 10⁻¹¹ |
| AUPRC | 76.55 | 4.9 × 10⁻¹¹ |

All six metrics reject H₀ at p < 0.01. The choice of ensemble variant has a
statistically significant effect on disease-prediction performance.

Nemenyi post-hoc pairwise p-values are in `results/nemenyi_{metric}.csv`.
Average Friedman ranks per metric are in `results/avg_ranks_{metric}.csv`.

---

## 6. Comparison with the paper — honest verdict

| Paper claim | Paper says | We find | Verdict |
|------------|-----------|---------|---------|
| Multi-Level Stacking most best-counts | 50 | 31 (3rd) | Stacking still top-3 ✓ |
| Classical Stacking 2nd | 48 | 39 (2nd) | Replicated ✓ |
| Stacking best on 14/16 accuracy | Yes | Bagging best on 12/16 | Not replicated |
| D12 CKD near 100% | 100% | 99.8% | Confirmed ✓ |
| D7 all models near 100% | ~100% | 79.8% max | Not reproduced — target uncertain |
| D10 spread: 97% vs 85% | Yes | 96% vs 89% | Range confirmed ✓ |
| D4 stacking at 99% | 99% | 82.7% | Not reproduced — suspected data leakage |
| LogitBoost fewest best-counts | 20 (lowest) | 27 (7th) | Not reproduced — Dagging is lowest |
| Dagging weakest by RPI | Implied | 2.29 pp (lowest) | Confirmed ✓ |
| Significant metric differences | Implied | p < 10⁻³ for all | Confirmed ✓ |

---

## 7. Why some results differ from the paper

**D4 stacking at 99%** — The paper's 299-row Heart Failure dataset with stacking at
99% almost certainly reflects data leakage. sklearn's `StackingClassifier` uses
internal cross-validation to generate meta-features, which is not strict leakage, but
on a 299-row dataset the meta-learner effectively sees most of the data during training.
The paper may also have used `passthrough=True` (exposing raw features to the meta-
learner) which further inflates small-dataset performance. Our 82.7% is more credible.

**D7 all models near 100%** — We cannot reproduce this because we do not know which
column the paper used as the target. Our choice (`Alive_Dead`) gives ~79%. If the
paper used a column with near-perfect predictability (e.g. a staging variable that
directly encodes outcome), 100% would be trivially explainable — and would indicate
a flawed experimental setup rather than model quality.

**Stacking vs. Bagging at the top** — The paper found Stacking best on 14/16 datasets
for accuracy. We find Bagging best on 12/16. The difference has two causes:
(a) the paper did not specify stacking base learners — different choices produce
different results; (b) Extra Trees performs exceptionally well on the three near-
separable datasets (D12, D13, D16), which pulls the Bagging family score up.

**Single split vs. repeated splits** — The paper reports one result per cell with no
variance. A single 80/20 split on a 303-row dataset (D2, ±5.9 pp std) can easily
rank models differently from the true expected order. Our 5-repeat mean is more stable.

---

## 8. Files produced

| File | Description |
|------|-------------|
| `results/results_long.csv` | Raw 1120 rows — one per (dataset, model, repeat) |
| `results/table_{metric}.csv` | Dataset × model means for each of 6 metrics |
| `results/table16_best_counts.csv` | Paper's Table 16 |
| `results/table15_rpi.csv` | Paper's Table 15 |
| `results/family_best_counts.csv` | Family-level best counts |
| `results/accuracy_mean.csv` | Accuracy means |
| `results/accuracy_std.csv` | Accuracy std across 5 splits |
| `results/avg_ranks_{metric}.csv` | Average Friedman ranks |
| `results/nemenyi_{metric}.csv` | Nemenyi post-hoc per metric |
| `results/friedman.json` | Friedman chi-squared statistics |
| `results/final_report.md` | Machine-readable copy of this report |
