#!/usr/bin/env python3
"""
ensemble_benchmark.py
=====================
Recreation of the experimental study in:

  Mahajan, Uddin, Hajati, Moni, Gide (2024).
  "A comparative evaluation of machine learning ensemble approaches for
  disease prediction using multiple datasets."
  Health and Technology 14:597-613. https://doi.org/10.1007/s12553-024-00835-w

15 ensemble variants x 16 public disease datasets, six metrics
(accuracy, precision, recall, F1, AUC, AUPRC), stratified repeated
train/test splits, GridSearchCV tuning, and the paper's summary analyses
(best-counts, RPI) plus extra statistics (average ranks, Friedman test,
Nemenyi post-hoc) absent from the paper.

Assumptions are documented in README.md and echoed in the run report.

Usage examples:
  python ensemble_benchmark.py --demo --quick
  python ensemble_benchmark.py --datasets datasets.csv --repeats 5
  python ensemble_benchmark.py --datasets datasets.csv --only D3,D9 --repeats 3
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from custom_estimators import DaggingClassifier, LogitBoostClassifier

# Optional third-party libraries --------------------------------------------
try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier

    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    from catboost import CatBoostClassifier

    HAS_CAT = True
except ImportError:
    HAS_CAT = False

try:
    from scipy.stats import friedmanchisquare

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

try:
    import scikit_posthocs as sp

    HAS_SP = True
except ImportError:
    HAS_SP = False

warnings.filterwarnings("ignore")

METRICS = ["accuracy", "precision", "recall", "f1", "auc", "auprc"]

FAMILIES = {
    "Bagging": [
        "Classical Bagging",
        "Decision Tree",
        "Dagging",
        "Random Forest",
        "Extra Trees",
        "Random Subspace",
    ],
    "Boosting": [
        "Classical Boosting",
        "AdaBoost",
        "CatBoost",
        "XGBoost",
        "LightGBM",
        "LogitBoost",
    ],
    "Stacking": [
        "Classical Stacking",
        "Two-Level Stacking",
        "Multi-Level Stacking",
    ],
}
ALL_MODELS = [m for fam in FAMILIES.values() for m in fam]


# ===========================================================================
# Dataset spec + loading
# ===========================================================================

@dataclass
class DatasetSpec:
    id: str
    name: str
    path: str
    target: str
    positive: str  # '|'-separated labels collapsed into class 1
    drop: str
    header: str
    source_hint: str

    @property
    def is_multiclass(self) -> bool:
        return self.positive is None or len((self.positive or "").strip()) == 0


def read_datasets_csv(path: str) -> List[DatasetSpec]:
    df = pd.read_csv(path, dtype=str).fillna("")
    specs = []
    for _, r in df.iterrows():
        specs.append(
            DatasetSpec(
                id=r["id"].strip(),
                name=r["name"].strip(),
                path=r["path"].strip(),
                target=r["target"].strip(),
                positive=r.get("positive", "").strip() if "positive" in r else "",
                drop=r.get("drop", "").strip() if "drop" in r else "",
                header=r.get("header", "yes").strip() if "header" in r else "yes",
                source_hint=r.get("source_hint", "").strip() if "source_hint" in r else "",
            )
        )
    return specs


def _norm_label(v) -> str:
    """Normalise a label for comparison: '2.0' -> '2', ' 1' -> '1'."""
    s = str(v).strip()
    try:
        f = float(s)
        if f == int(f):
            return str(int(f))
        return s
    except (ValueError, TypeError):
        return s


def load_dataframe(spec: DatasetSpec, base_dir: str) -> Optional[pd.DataFrame]:
    """Load a messy CSV. Returns None (with a message) on problems."""
    full = os.path.join(base_dir, spec.path)
    if not os.path.exists(full):
        print(f"[SKIP] {spec.id}: file not found at {full}")
        return None

    header = None if spec.header.lower().startswith("n") else 0
    try:
        df = pd.read_csv(
            full,
            header=header,
            sep=None,          # sniff separator (handles tabs/commas/semicolons)
            engine="python",
            na_values=["?", "\t?", "?\t", "", " ", "NA", "nan", "NaN"],
            skipinitialspace=True,
        )
    except Exception as e:  # noqa: BLE001
        print(f"[SKIP] {spec.id}: failed to parse {full}: {e}")
        return None

    if header is None:
        df.columns = [str(c) for c in range(df.shape[1])]

    # Drop requested columns
    if spec.drop:
        drops = [d.strip() for d in spec.drop.split("|") if d.strip()]
        for d in drops:
            if d in df.columns:
                df = df.drop(columns=[d])

    # Locate target
    # Locate target: the field may list fallback names separated by '|'
    # (e.g. "Class|19" for a file that may arrive with or without a header).
    tgt = spec.target
    # Early exit for datasets whose target is not yet confirmed
    if tgt.upper() == "VERIFY":
        print(
            f"[SKIP] {spec.id}: target column marked VERIFY "
            f"(unsure of label name). Available columns: {list(df.columns)}"
        )
        return None

    candidates = [t.strip() for t in tgt.split("|") if t.strip()]
    tgt_col = None
    for cand in candidates:
        if cand in df.columns:
            tgt_col = cand
            break
        if cand.isdigit() and int(cand) < df.shape[1]:
            tgt_col = df.columns[int(cand)]
            break

    if tgt_col is None:
        print(
            f"[SKIP] {spec.id}: target column '{tgt}' not found. "
            f"Available columns: {list(df.columns)}"
        )
        return None

    y = df[tgt_col]
    X = df.drop(columns=[tgt_col])

    # Clean X: convert numeric-looking string columns to numeric
    for c in X.columns:
        if X[c].dtype == object:
            converted = pd.to_numeric(X[c].astype(str).str.strip(), errors="coerce")
            # If most non-null values convert, treat as numeric
            nn = converted.notna().sum()
            orig_nn = X[c].notna().sum()
            if orig_nn > 0 and nn / orig_nn > 0.5:
                X[c] = converted
            else:
                X[c] = X[c].astype(str).str.strip().replace(
                    {"nan": None, "None": None, "?": None}
                )

    # Binarise or keep multiclass
    if spec.positive:
        pos_set = {_norm_label(p) for p in spec.positive.split("|") if p.strip()}
        y_norm = y.map(_norm_label)
        y_bin = y_norm.isin(pos_set).astype(int)
        if y_bin.sum() == 0:
            print(
                f"[SKIP] {spec.id}: no positive instances matched "
                f"positive set {pos_set}; raw labels were "
                f"{sorted(y.astype(str).unique())[:10]}"
            )
            return None
        y = y_bin
        multiclass = False
    else:
        y = y.astype(str).str.strip()
        y = pd.Series(pd.factorize(y)[0], index=y.index)
        multiclass = y.nunique() > 2

    # Drop rows with missing target
    mask = y.notna()
    X, y = X[mask], y[mask]

    # Drop all-nan feature columns
    X = X.dropna(axis=1, how="all")

    if X.shape[1] == 0:
        print(f"[SKIP] {spec.id}: no feature columns remain after cleaning")
        return None

    print(
        f"[LOAD] {spec.id} ({spec.name}): {X.shape[0]} rows, {X.shape[1]} features, "
        f"{'multiclass (' + str(y.nunique()) + ' classes)' if multiclass else 'binary'}, "
        f"class balance: {dict(y.value_counts(normalize=True).round(3))}"
    )
    return pd.concat([X, y.rename("__target__")], axis=1)


# ===========================================================================
# Models
# ===========================================================================

def _n_trees(quick: bool, normal: int) -> int:
    return 10 if quick else normal


def build_stacking_levels(quick: bool, seed: int):
    """Level-0 base learners + nested stacking variants.

    ASSUMPTION (documented): the paper does not specify stacking base
    learners.  We use RF, SVC(probability=True), KNN and XGBoost at
    level 0 with a logistic-regression meta-learner.
    Two-Level Stacking  = L0 -> (stack of {RF, LR} -> LR) as the meta level.
    Multi-Level Stacking = one further nesting of that meta stack.
    Only the top-level meta-learner C is tuned, per the brief.
    """
    nt = _n_trees(quick, 100)

    def lr(c=1.0):
        return LogisticRegression(C=c, max_iter=2000, random_state=seed)

    l0 = [
        ("rf", RandomForestClassifier(n_estimators=nt, random_state=seed, n_jobs=1)),
        ("svm", SVC(probability=True, random_state=seed)),
        ("knn", KNeighborsClassifier(n_neighbors=5)),
    ]
    if HAS_XGB:
        l0.append(
            ("xgb", XGBClassifier(n_estimators=nt, random_state=seed, verbosity=0, n_jobs=1))
        )

    def stack(estimators, final):
        return StackingClassifier(
            estimators=estimators,
            final_estimator=final,
            cv=5,
            stack_method="predict_proba",
            n_jobs=1,
        )

    classical = stack(l0, lr())

    inner3 = stack([("lr", lr())], lr())
    inner2 = stack([("rf", RandomForestClassifier(n_estimators=max(nt // 2, 5), random_state=seed, n_jobs=1)), ("lr", lr())], inner3)
    two_level = stack(l0, inner2)

    inner4 = stack([("lr", lr())], lr())
    inner3b = stack([("rf", RandomForestClassifier(n_estimators=max(nt // 2, 5), random_state=seed, n_jobs=1)), ("lr", lr())], inner4)
    inner2b = stack([("rf", RandomForestClassifier(n_estimators=max(nt // 2, 5), random_state=seed, n_jobs=1)), ("lr", lr())], inner3b)
    multi_level = stack(l0, inner2b)

    return classical, two_level, multi_level


def make_model(name: str, quick: bool, seed: int) -> Tuple[object, Dict[str, list]]:
    """Return (estimator, param_grid) for a variant.

    The grid keys are already prefixed with 'clf__' so they can be applied
    to a Pipeline whose final step is named 'clf'.
    """
    nt = _n_trees(quick, 100)
    g: Dict[str, list] = {}

    if name == "Classical Bagging":
        est = BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=seed),
            n_estimators=nt,
            random_state=seed,
            n_jobs=1,
        )
        if not quick:
            g = {
                "clf__n_estimators": [50, 100],
                "clf__max_samples": [0.8, 1.0],
            }

    elif name == "Decision Tree":
        est = DecisionTreeClassifier(random_state=seed)
        if not quick:
            g = {
                "clf__max_depth": [None, 5, 10],
                "clf__min_samples_leaf": [1, 3],
            }

    elif name == "Dagging":
        est = DaggingClassifier(random_state=seed)
        if not quick:
            # Note: base_estimator sub-params can't be tuned through a Pipeline
            # grid because DaggingClassifier builds them internally.
            # We tune only n_splits here.
            g = {
                "clf__n_splits": [5, 10],
            }

    elif name == "Random Forest":
        est = RandomForestClassifier(n_estimators=nt, random_state=seed, n_jobs=1)
        if not quick:
            g = {
                "clf__n_estimators": [100, 300],
                "clf__max_depth": [None, 10],
            }

    elif name == "Extra Trees":
        est = ExtraTreesClassifier(n_estimators=nt, random_state=seed, n_jobs=1)
        if not quick:
            g = {
                "clf__n_estimators": [100, 300],
                "clf__max_depth": [None, 10],
            }

    elif name == "Random Subspace":
        est = BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=seed),
            n_estimators=nt,
            max_features=0.5,
            random_state=seed,
            n_jobs=1,
        )
        if not quick:
            g = {
                "clf__n_estimators": [50, 100],
                "clf__max_features": [0.5, 0.7],
            }

    elif name == "Classical Boosting":
        # The paper's "Classical Boosting"; scikit-learn has no discrete
        # AdaBoost.M1-with-boosting-flavour, so we use GradientBoosting
        # (documented assumption).
        est = GradientBoostingClassifier(
            n_estimators=nt, learning_rate=0.1, random_state=seed
        )
        if not quick:
            g = {
                "clf__n_estimators": [100, 200],
                "clf__learning_rate": [0.05, 0.1],
                "clf__max_depth": [2, 3],
            }

    elif name == "AdaBoost":
        est = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, random_state=seed),
            n_estimators=nt,
            random_state=seed,
        )
        if not quick:
            g = {
                "clf__n_estimators": [50, 100],
                "clf__learning_rate": [0.5, 1.0],
            }

    elif name == "CatBoost":
        if not HAS_CAT:
            raise RuntimeError("catboost is not installed")
        est = CatBoostClassifier(
            iterations=nt, depth=4, verbose=False, random_seed=seed
        )
        if not quick:
            g = {
                "clf__iterations": [100, 200],
                "clf__depth": [4, 6],
            }

    elif name == "XGBoost":
        if not HAS_XGB:
            raise RuntimeError("xgboost is not installed")
        est = XGBClassifier(n_estimators=nt, random_state=seed, verbosity=0, n_jobs=1)
        if not quick:
            g = {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [3, 5],
                "clf__learning_rate": [0.05, 0.1],
            }

    elif name == "LightGBM":
        if not HAS_LGBM:
            raise RuntimeError("lightgbm is not installed")
        est = LGBMClassifier(
            n_estimators=nt,
            num_leaves=31,
            random_state=seed,
            verbose=-1,
            n_jobs=1,
            force_col_wise=True,
        )
        if not quick:
            g = {
                "clf__n_estimators": [100, 200],
                "clf__num_leaves": [15, 31],
            }

    elif name == "LogitBoost":
        est = LogitBoostClassifier(random_state=seed)
        if not quick:
            g = {
                "clf__n_estimators": [50, 100],
                "clf__max_depth": [1, 2],
                "clf__learning_rate": [0.1, 0.3],
            }

    elif name == "Classical Stacking":
        est = build_stacking_levels(quick, seed)[0]
        if not quick:
            g = {"clf__final_estimator__C": [0.1, 1.0, 10.0]}

    elif name == "Two-Level Stacking":
        est = build_stacking_levels(quick, seed)[1]
        # The meta-learner of Two-Level is itself a StackingClassifier (inner2).
        # Its own meta-learner is another StackingClassifier (inner3), whose
        # final_estimator is LR.  Path: clf__final_estimator__final_estimator__final_estimator__C
        if not quick:
            g = {
                "clf__final_estimator__final_estimator__final_estimator__C": [0.1, 1.0, 10.0]
            }

    elif name == "Multi-Level Stacking":
        est = build_stacking_levels(quick, seed)[2]
        # Four levels of nesting: clf -> inner2b -> inner3b -> inner4 -> lr.C
        if not quick:
            g = {
                "clf__final_estimator__final_estimator__final_estimator__final_estimator__C": [
                    0.1, 1.0, 10.0,
                ]
            }

    else:
        raise ValueError(f"Unknown model {name}")

    return est, g


def available_models() -> List[str]:
    models = []
    for m in ALL_MODELS:
        if m == "CatBoost" and not HAS_CAT:
            print("[WARN] catboost not installed - CatBoost variant disabled")
            continue
        if m == "XGBoost" and not HAS_XGB:
            print("[WARN] xgboost not installed - XGBoost variant disabled")
            continue
        if m == "LightGBM" and not HAS_LGBM:
            print("[WARN] lightgbm not installed - LightGBM variant disabled")
            continue
        models.append(m)
    return models


# ===========================================================================
# Preprocessing pipeline
# ===========================================================================

def make_pipeline(model, X_train: pd.DataFrame) -> Pipeline:
    num_cols = list(X_train.select_dtypes(include=[np.number]).columns)
    cat_cols = [c for c in X_train.columns if c not in num_cols]

    numeric_tf = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_tf = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers = []
    if num_cols:
        transformers.append(("num", numeric_tf, num_cols))
    if cat_cols:
        transformers.append(("cat", categorical_tf, cat_cols))

    pre = ColumnTransformer(transformers=transformers)
    return Pipeline([("prep", pre), ("clf", model)])


# ===========================================================================
# Metrics
# ===========================================================================

def compute_metrics(y_true, proba, pred, multiclass: bool) -> Dict[str, float]:
    out = {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(
            y_true, pred, average="macro" if multiclass else "binary",
            zero_division=0,
        ),
        "recall": recall_score(
            y_true, pred, average="macro" if multiclass else "binary",
            zero_division=0,
        ),
        "f1": f1_score(
            y_true, pred, average="macro" if multiclass else "binary",
            zero_division=0,
        ),
    }
    classes = np.unique(y_true)
    if multiclass:
        try:
            out["auc"] = roc_auc_score(
                y_true, proba, multi_class="ovr", average="macro",
                labels=classes,
            )
        except ValueError:
            out["auc"] = np.nan
        # macro AUPRC: one-vs-rest average precision per class present in test
        y_bin = label_binarize(y_true, classes=classes)
        aps = []
        for i, _ in enumerate(classes):
            if y_bin[:, i].sum() > 0:
                aps.append(average_precision_score(y_bin[:, i], proba[:, i]))
        out["auprc"] = float(np.mean(aps)) if aps else np.nan
    else:
        try:
            out["auc"] = roc_auc_score(y_true, proba[:, 1])
        except (ValueError, IndexError):
            out["auc"] = np.nan
        out["auprc"] = average_precision_score(y_true, proba[:, 1])
    return out


# ===========================================================================
# Evaluation loop
# ===========================================================================

def run_benchmark(
    data: List[Tuple[DatasetSpec, pd.DataFrame]],
    out_dir: str,
    repeats: int,
    test_size: float,
    seed: int,
    jobs: int,
    quick: bool,
    tie_decimals: int,
    resume: bool = True,
) -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    results_path = os.path.join(out_dir, "results_long.csv")

    models = available_models()

    done = set()
    if resume and os.path.exists(results_path):
        try:
            prev = pd.read_csv(results_path)
            done = set(zip(prev["dataset"], prev["model"], prev["repeat"]))
            print(f"[RESUME] {len(done)} (dataset, model, repeat) cells already done")
        except Exception:  # noqa: BLE001
            prev = None
        results_rows = (
            prev.to_dict("records") if os.path.exists(results_path) else []
        )
    else:
        results_rows = []

    t0 = time.time()
    for spec, df in data:
        y_all = df["__target__"]
        X_all = df.drop(columns=["__target__"])
        multiclass = y_all.nunique() > 2

        for repeat in range(repeats):
            split_seed = seed * 1000 + repeat * 37 + hash(spec.id) % 97
            # hash() is not stable across runs (PYTHONHASHSEED); use a stable one
            split_seed = seed * 1000 + repeat * 37 + sum(ord(c) for c in spec.id)
            try:
                X_tr, X_te, y_tr, y_te = train_test_split(
                    X_all,
                    y_all,
                    test_size=test_size,
                    stratify=y_all,
                    random_state=split_seed,
                )
            except ValueError as e:
                print(f"[SKIP] {spec.id} repeat {repeat}: split failed: {e}")
                continue

            for model_name in models:
                key = (spec.id, model_name, repeat)
                if key in done:
                    continue

                try:
                    est, grid = make_model(model_name, quick, split_seed)
                    pipe = make_pipeline(est, X_tr)

                    fit_start = time.time()
                    if grid:
                        gs = GridSearchCV(
                            pipe,
                            grid,
                            cv=StratifiedKFold(5, shuffle=True, random_state=split_seed),
                            scoring="accuracy",
                            n_jobs=jobs,
                            refit=True,
                            error_score="raise",
                        )
                        try:
                            gs.fit(X_tr, y_tr)
                            best_pipe = gs.best_estimator_
                            best_params = str(gs.best_params_)
                        except Exception as gs_err:
                            # Grid had invalid param path; fall back to plain fit
                            print(f"  [WARN] GridSearch failed ({gs_err!s:.120}), fitting without tuning")
                            pipe.fit(X_tr, y_tr)
                            best_pipe = pipe
                            best_params = f"default (grid failed: {gs_err!s:.80})"
                    else:
                        pipe.fit(X_tr, y_tr)
                        best_pipe = pipe
                        best_params = "default (quick mode)"

                    proba = best_pipe.predict_proba(X_te)
                    pred = best_pipe.predict(X_te)
                    fit_time = time.time() - fit_start

                    row = {
                        "dataset": spec.id,
                        "dataset_name": spec.name,
                        "model": model_name,
                        "family": next(
                            f for f, ms in FAMILIES.items() if model_name in ms
                        ),
                        "repeat": repeat,
                        "multiclass": multiclass,
                        "fit_time": round(fit_time, 2),
                        "best_params": best_params,
                    }
                    row.update(
                        {
                            k: (np.nan if np.isnan(v) else round(float(v), 6))
                            for k, v in compute_metrics(
                                y_te, proba, pred, multiclass
                            ).items()
                        }
                    )
                    results_rows.append(row)

                    # Incremental save
                    pd.DataFrame(results_rows).to_csv(
                        results_path, index=False
                    )
                    print(
                        f"[DONE] {spec.id} r{repeat} {model_name}: "
                        f"acc={row['accuracy']:.4f}"
                    )
                except Exception as e:  # noqa: BLE001
                    print(f"[ERROR] {spec.id} r{repeat} {model_name}: {e}")

    print(f"\nBenchmark finished in {time.time() - t0:.0f}s")
    return pd.DataFrame(results_rows)


# ===========================================================================
# Demo datasets (synthetic, for smoke testing)
# ===========================================================================

def make_demo_specs(out_dir: str) -> List[Tuple[DatasetSpec, pd.DataFrame]]:
    from sklearn.datasets import make_classification

    os.makedirs(os.path.join(out_dir, "demo_data"), exist_ok=True)
    specs_and_data = []

    configs = [
        ("DM1", "Synthetic Binary A", 400, 10, 2, 0.9),
        ("DM2", "Synthetic Binary B (noisy)", 350, 12, 2, 0.3),
        ("DM3", "Synthetic Binary C (imbalanced)", 300, 8, 2, 0.99),
        ("DM4", "Synthetic 3-Class", 400, 10, 3, 0.85),
    ]
    for i, (did, name, n, nfeat, ncls, sep) in enumerate(configs):
        weights = None
        if ncls == 2 and "imbalanced" in name:
            weights = [0.85, 0.15]
        X, y = make_classification(
            n_samples=n,
            n_features=nfeat,
            n_informative=max(2, nfeat // 2),
            n_redundant=2,
            n_classes=ncls,
            weights=weights,
            class_sep=sep,
            random_state=42 + i,
        )
        df = pd.DataFrame(
            X, columns=[f"f{j}" for j in range(X.shape[1])]
        )
        # add one categorical column so the cat branch is exercised
        df["cat"] = np.random.RandomState(7).choice(
            ["a", "b", "c"], size=n
        )
        df["__target__"] = y
        spec = DatasetSpec(
            id=did,
            name=name,
            path=f"demo_data/{did}.csv",
            target="__target__",
            positive="1" if ncls == 2 else "",
            drop="",
            header="yes",
            source_hint="synthetic",
        )
        specs_and_data.append((spec, df))
    return specs_and_data


# ===========================================================================
# Analysis
# ===========================================================================

def analyse(results: pd.DataFrame, out_dir: str, tie_decimals: int) -> None:
    if results.empty:
        print("[ANALYSIS] no results to analyse")
        return

    os.makedirs(out_dir, exist_ok=True)
    model_order = [m for m in ALL_MODELS if m in set(results["model"])]
    ds_order = sorted(results["dataset"].unique())

    # ------------------------------------------------------------------
    # 1. Per-metric dataset x model tables (mean over repeats, %)
    # ------------------------------------------------------------------
    mean_tab = (
        results.groupby(["dataset", "model"])[METRICS]
        .mean()
        .loc[ds_order]
        * 100.0
    )
    std_tab = (
        results.groupby(["dataset", "model"])[METRICS].std().loc[ds_order] * 100.0
    )

    for metric in METRICS:
        pivot = (
            results.pivot_table(
                index="dataset", columns="model", values=metric, aggfunc="mean"
            )
            .reindex(ds_order)[model_order]
            * 100.0
        )
        pivot.round(2).to_csv(
            os.path.join(out_dir, f"table_{metric}.csv")
        )

    # ------------------------------------------------------------------
    # 2. Best-counts (ties after rounding to tie_decimals) + Table 16
    # ------------------------------------------------------------------
    best_counts = pd.DataFrame(0, index=model_order, columns=METRICS)
    for metric in METRICS:
        pivot = (
            results.pivot_table(
                index="dataset", columns="model", values=metric, aggfunc="mean"
            )
            .reindex(ds_order)[model_order]
            * 100.0
        )
        rounded = pivot.round(tie_decimals)
        best = rounded.eq(rounded.max(axis=1), axis=0)
        best_counts[metric] = best.sum(axis=0)
    best_counts["total (Table 16)"] = best_counts[METRICS].sum(axis=1)
    best_counts = best_counts.sort_values("total (Table 16)", ascending=False)
    best_counts.to_csv(os.path.join(out_dir, "table16_best_counts.csv"))

    # ------------------------------------------------------------------
    # 3. Family-level best counts
    # ------------------------------------------------------------------
    fam_counts = pd.DataFrame(0, index=list(FAMILIES.keys()), columns=METRICS)
    for metric in METRICS:
        pivot = (
            results.pivot_table(
                index="dataset", columns="model", values=metric, aggfunc="mean"
            )
            .reindex(ds_order)[model_order]
            * 100.0
        )
        rounded = pivot.round(tie_decimals)
        is_best = rounded.eq(rounded.max(axis=1), axis=0)
        for fam, members in FAMILIES.items():
            present = [m for m in members if m in model_order]
            if present:
                fam_counts.loc[fam, metric] = int(
                    is_best[present].any(axis=1).sum()
                )
    fam_counts["datasets"] = len(ds_order)
    fam_counts.to_csv(os.path.join(out_dir, "family_best_counts.csv"))

    # ------------------------------------------------------------------
    # 4. RPI (paper's Table 15)
    #    RPI = mean over datasets of (score - dataset minimum), per metric
    # ------------------------------------------------------------------
    rpi = pd.DataFrame(0.0, index=model_order, columns=METRICS)
    for metric in METRICS:
        pivot = (
            results.pivot_table(
                index="dataset", columns="model", values=metric, aggfunc="mean"
            )
            .reindex(ds_order)[model_order]
            * 100.0
        )
        diffs = pivot.sub(pivot.min(axis=1), axis=0)
        rpi[metric] = diffs.mean(axis=0)
    rpi.round(3).to_csv(os.path.join(out_dir, "table15_rpi.csv"))

    # ------------------------------------------------------------------
    # 5. Extra: average ranks, Friedman test, Nemenyi post-hoc
    # ------------------------------------------------------------------
    friedman_results = {}
    nemenyi_done = False
    for metric in METRICS:
        pivot = (
            results.pivot_table(
                index="dataset", columns="model", values=metric, aggfunc="mean"
            )
            .reindex(ds_order)[model_order]
        )
        # Average ranks: rank 1 = best (descending)
        ranks = pivot.rank(axis=1, ascending=False)
        avg_ranks = ranks.mean(axis=0)
        avg_ranks.round(2).to_frame(metric).to_csv(
            os.path.join(out_dir, f"avg_ranks_{metric}.csv")
        )

        if HAS_SCIPY and pivot.shape[0] >= 3:
            try:
                stat, p = friedmanchisquare(*[pivot[m] for m in model_order])
                friedman_results[metric] = {"statistic": stat, "p": p}
                if HAS_SP and not nemenyi_done:
                    try:
                        pc = sp.posthoc_nemenyi_friedman(
                            pivot[model_order].values
                        )
                        pc.index = pc.columns = model_order
                        pc.round(4).to_csv(
                            os.path.join(out_dir, "nemenyi_posthoc.csv")
                        )
                        nemenyi_done = True
                    except Exception as e:  # noqa: BLE001
                        print(f"[WARN] Nemenyi failed for {metric}: {e}")
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] Friedman failed for {metric}: {e}")

    with open(os.path.join(out_dir, "friedman.json"), "w") as f:
        import json

        json.dump(
            {k: {"stat": float(v["statistic"]), "p": float(v["p"])}
             for k, v in friedman_results.items()},
            f,
            indent=2,
        )

    if not HAS_SP:
        print(
            "[WARN] scikit-posthocs not installed; Nemenyi matrix skipped "
            "(pip install scikit-posthocs)"
        )

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    lines = []
    lines.append("# Ensemble benchmark - analysis report\n")
    lines.append(
        "Recreation of Mahajan et al. (2024), Health and Technology 14:597-613.\n"
    )
    lines.append(
        f"Datasets analysed: {len(ds_order)} | Models: {len(model_order)} | "
        f"Repeats: {results['repeat'].nunique()} (mean over repeats reported)\n"
    )

    lines.append("\n## Table 16 - best-count summary (ties at "
                 f"{tie_decimals} decimals)\n")
    lines.append(best_counts.to_string())
    lines.append("\n\n## Table 15 - RPI (mean percentage points above "
                 "per-dataset minimum)\n")
    lines.append(rpi.round(2).to_string())
    lines.append("\n\n## Family-level best counts (datasets where any family "
                 "member is best)\n")
    lines.append(fam_counts.to_string())
    lines.append("\n\n## Variance across repeated splits (std, pp)\n")
    lines.append(
        std_tab.groupby("model")[METRICS].mean().round(2).to_string()
    )
    lines.append("\n\n## Friedman tests (per metric)\n")
    for m, r in friedman_results.items():
        lines.append(
            f"- {m}: chi2={r['statistic']:.2f}, p={r['p']:.2e}"
        )
    if not friedman_results:
        lines.append("- (scipy missing or too few datasets)")

    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # Console summary
    print("\n" + "=" * 70)
    print("TABLE 16 - best counts (sum over 6 metrics, ties @ "
          f"{tie_decimals} dec)")
    print(best_counts[["total (Table 16)"]].to_string())
    print("\nTABLE 15 - RPI")
    print(rpi.round(2).to_string())
    print("\nFAMILY-LEVEL best counts")
    print(fam_counts.to_string())
    for m, r in friedman_results.items():
        print(f"Friedman {m}: p={r['p']:.2e}")
    print(f"\nFull report written to {out_dir}/report.md")


# ===========================================================================
# CLI
# ===========================================================================

def main(argv=None):
    p = argparse.ArgumentParser(
        description="Ensemble benchmark recreating Mahajan et al. (2024)."
    )
    p.add_argument("--datasets", default="datasets.csv",
                   help="path to datasets manifest CSV")
    p.add_argument("--out", default="results", help="output directory")
    p.add_argument("--only", default="",
                   help="comma-separated dataset ids to run, e.g. D3,D9")
    p.add_argument("--repeats", type=int, default=5,
                   help="number of repeated stratified 80/20 splits")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--jobs", type=int, default=-1)
    p.add_argument("--quick", action="store_true",
                   help="no hyperparameter tuning, fewer trees")
    p.add_argument("--demo", action="store_true",
                   help="run on synthetic datasets (incl. one 3-class) "
                        "instead of real ones")
    p.add_argument("--tie-decimals", type=int, default=0,
                   help="decimal places for tie-breaking in best-counts "
                        "(0 mimics the paper)")
    args = p.parse_args(argv)

    if args.demo:
        print("[MODE] demo: synthetic datasets")
        data = make_demo_specs(args.out)
    else:
        if not os.path.exists(args.datasets):
            print(f"datasets manifest not found: {args.datasets}")
            sys.exit(1)
        specs = read_datasets_csv(args.datasets)
        if args.only:
            keep = {s.strip() for s in args.only.split(",")}
            specs = [s for s in specs if s.id in keep]

        base_dir = os.path.dirname(os.path.abspath(args.datasets)) or "."
        data = []
        for spec in specs:
            df = load_dataframe(spec, base_dir)
            if df is not None:
                data.append((spec, df))
        if not data:
            print(
                "No datasets could be loaded. Place the CSV files under "
                "data/ (paths are relative to the manifest) and fill in the "
                "VERIFY target columns in datasets.csv."
            )
            sys.exit(2)

    results = run_benchmark(
        data=data,
        out_dir=args.out,
        repeats=args.repeats,
        test_size=args.test_size,
        seed=args.seed,
        jobs=args.jobs,
        quick=args.quick,
        tie_decimals=args.tie_decimals,
    )

    if not results.empty:
        analyse(results, args.out, args.tie_decimals)
    else:
        print("No results produced.")


if __name__ == "__main__":
    main()
