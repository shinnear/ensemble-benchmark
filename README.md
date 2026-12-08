# Ensemble Benchmark

Recreation of:

> Mahajan, Uddin, Hajati, Moni, Gide (2024). *A comparative evaluation of machine
> learning ensemble approaches for disease prediction using multiple datasets.*
> Health and Technology 14:597–613. https://doi.org/10.1007/s12553-024-00835-w

Compares **15 ensemble variants** (14 available — CatBoost requires Python ≤3.13)
across **16 public disease datasets** using six metrics: accuracy, precision, recall,
F1, AUC, AUPRC. Stratified 5× repeated 80/20 splits with GridSearchCV tuning.

---

## Project layout

```
ensemble_benchmark/
├── ensemble_benchmark.py   # Main CLI — runs everything
├── custom_estimators.py    # Dagging + LogitBoost (not in scikit-learn)
├── final_analysis.py       # Produces all tables from results_long.csv
├── download_uci.py         # Downloads the 5 UCI datasets (no auth)
├── download_kaggle3.py     # Downloads the 3 Kaggle-only datasets
├── datasets.csv            # 16-dataset manifest (paths, targets, splits)
├── requirements.txt        # Python dependencies
├── data/                   # 16 CSV files (not in repo — download separately)
├── results/                # All output tables and reports
│   ├── results_long.csv        # 1 120 rows: (dataset, model, repeat) × 6 metrics
│   ├── table_accuracy.csv      # Dataset × model accuracy table (mean %)
│   ├── table_{metric}.csv      # Same for precision / recall / f1 / auc / auprc
│   ├── table16_best_counts.csv # Paper's Table 16 — best-count per variant
│   ├── table15_rpi.csv         # Paper's Table 15 — Relative Performance Index
│   ├── family_best_counts.csv  # Bagging / Boosting / Stacking family counts
│   ├── accuracy_mean.csv       # Mean accuracy per dataset per model
│   ├── accuracy_std.csv        # Std of accuracy over 5 repeats
│   ├── avg_ranks_{metric}.csv  # Average Friedman ranks per metric
│   ├── nemenyi_{metric}.csv    # Nemenyi post-hoc p-values per metric
│   ├── friedman.json           # Friedman chi-squared statistics
│   └── final_report.md         # Full narrative report
├── README.md               # This file
└── STUDY_REPORT.md         # Detailed account of the study and findings
```

---

## Install

Python 3.9–3.13 recommended (CatBoost has no 3.14 wheel yet).

```bash
pip install scikit-learn numpy pandas scipy xgboost lightgbm catboost scikit-posthocs ucimlrepo kaggle
```

---

## Getting the data

### UCI datasets (D4–D6, D8, D11, D16) — no credentials needed

```bash
python download_uci.py
```

### Kaggle datasets (D1–D3, D7, D9–D10, D12–D15)

1. Create a Kaggle account and generate an API token at <https://www.kaggle.com/settings/api>
2. Set `KAGGLE_API_TOKEN=<your-token>` in your environment
3. Run:

```bash
python download_kaggle3.py   # D7, D10, D14 (the three that need auth)
```

For the remaining Kaggle datasets (D1–D3, D9, D12–D13, D15) use:

```bash
kaggle datasets download -d mexwell/heart-disease-dataset -p data --unzip
kaggle datasets download -d rashikrahmanpritom/heart-attack-analysis-prediction-dataset -p data --unzip
kaggle datasets download -d johnsmith88/heart-disease-dataset -p data --unzip
kaggle datasets download -d uciml/pima-indians-diabetes-database -p data --unzip
kaggle datasets download -d mansoordaku/ckdisease -p data --unzip
kaggle datasets download -d kmader/skin-cancer-mnist-ham10000 -p data --unzip
```

Rename files to match `datasets.csv` (the `path` column).

---

## Run the benchmark

```bash
# Full run — 16 datasets, 5 repeats, with tuning (~40 min on 8-core CPU)
python ensemble_benchmark.py --datasets datasets.csv --repeats 5 --out results

# Resume a partial run (picks up where it left off automatically)
python ensemble_benchmark.py --datasets datasets.csv --repeats 5 --out results

# Specific datasets only
python ensemble_benchmark.py --datasets datasets.csv --only D3,D9 --repeats 5

# Smoke test with synthetic data (no downloads, runs in ~30 s)
python ensemble_benchmark.py --demo --quick

# Fast pass, no tuning (useful for checking pipeline)
python ensemble_benchmark.py --datasets datasets.csv --quick --repeats 1
```

---

## Produce the analysis tables

```bash
python final_analysis.py
```

Reads `results/results_long.csv` and writes all 25 output files into `results/`.

---

## CLI reference

| Flag | Default | Description |
|------|---------|-------------|
| `--datasets` | `datasets.csv` | Path to the manifest CSV |
| `--out` | `results` | Output directory |
| `--only` | _(all)_ | Comma-separated dataset IDs, e.g. `D3,D9` |
| `--repeats` | `5` | Number of repeated 80/20 stratified splits |
| `--test-size` | `0.2` | Test fraction |
| `--seed` | `42` | Base random seed |
| `--jobs` | `-1` | Parallel jobs for GridSearchCV |
| `--quick` | off | No tuning, 10 trees — fast pipeline check |
| `--demo` | off | Synthetic datasets — no downloads needed |
| `--tie-decimals` | `0` | Decimal places for best-count ties |

---

## The 15 / 14 variants

| Family | Variant | Notes |
|--------|---------|-------|
| **Bagging** | Classical Bagging | sklearn BaggingClassifier + DecisionTree base |
| | Decision Tree | Single tree baseline |
| | Dagging | Weka-style disjoint-fold bagging (custom) |
| | Random Forest | sklearn RandomForestClassifier |
| | Extra Trees | sklearn ExtraTreesClassifier |
| | Random Subspace | BaggingClassifier with max_features=0.5 |
| **Boosting** | Classical Boosting | GradientBoostingClassifier |
| | AdaBoost | AdaBoostClassifier |
| | CatBoost | ⚠ requires Python ≤3.13 |
| | XGBoost | XGBClassifier |
| | LightGBM | LGBMClassifier |
| | LogitBoost | FHT logistic boosting with regression stumps (custom) |
| **Stacking** | Classical Stacking | L0: RF+SVM+KNN+XGB → LR |
| | Two-Level Stacking | Two nested StackingClassifier layers |
| | Multi-Level Stacking | Three nested StackingClassifier layers |

---

## Documented assumptions

The paper leaves several implementation details unspecified. Choices made here:

1. **"Classical Boosting"** = `GradientBoostingClassifier` (not named in paper).
2. **Stacking base learners** = RF + SVC(probability=True) + KNN + XGBoost; meta-learner = Logistic Regression with C tuned by GridSearchCV. The paper does not specify these.
3. **Dagging** = 10 disjoint stratified folds, one Decision Tree per fold, probabilities averaged (Weka default).
4. **LogitBoost** = binary Friedman-Hastie-Tibshirani version with depth-1 regression trees; wrapped in `OneVsRestClassifier` for multiclass.
5. **Hyperparameter grids** = small sensible grids per model; paper published none.
6. **5 repeated splits** = paper is silent on repeat count and reports no variance.
7. **D7 target** = `Alive_Dead` (Dead = positive); column name not stated in paper.
8. **D15** = HAM10000 metadata only (age, sex, localization); paper used image features.

See `STUDY_REPORT.md` for full findings and comparison with the paper.
