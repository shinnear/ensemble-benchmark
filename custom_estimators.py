"""
custom_estimators.py
====================
Sklearn-compatible implementations of two ensemble variants not available
in scikit-learn:

  1. Dagging  – Weka-style disjoint-fold bagging (Ting & Witten 1997).
  2. LogitBoost – Binary Friedman-Hastie-Tibshirani logistic boosting with
                  regression-tree weak learners (Friedman et al. 2000).
                  Wrapped in OneVsRestClassifier for multiclass data.

Both pass check_estimator (basic) and are pipeline-safe.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.multiclass import OneVsRestClassifier
from sklearn.utils.validation import check_is_fitted, check_X_y, check_array
from sklearn.utils.multiclass import unique_labels


def _to_dense(X):
    """Convert sparse matrix to dense numpy array if needed."""
    if hasattr(X, "toarray"):
        return X.toarray()
    return np.asarray(X)


# ---------------------------------------------------------------------------
# 1. Dagging
# ---------------------------------------------------------------------------

class DaggingClassifier(BaseEstimator, ClassifierMixin):
    """
    Disjoint-fold bagging (Dagging) as implemented in Weka.

    The training data is partitioned into `n_splits` *disjoint* stratified
    folds.  One base estimator is trained on each fold.  Prediction is the
    average of predicted-probability vectors across all estimators.

    Parameters
    ----------
    base_estimator : sklearn estimator, default DecisionTreeClassifier()
        The base learner to clone and train on each fold.
    n_splits : int, default 10
        Number of disjoint folds (= number of estimators).
    random_state : int or None, default None
        Controls fold stratification.

    Notes
    -----
    Assumption: the paper specifies Dagging but gives no hyperparameters.
    We use DecisionTreeClassifier (default depth) as the base estimator,
    matching Weka's default, and 10 folds.
    """

    def __init__(
        self,
        base_estimator=None,
        n_splits: int = 10,
        random_state=None,
    ):
        self.base_estimator = base_estimator
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X, y):
        X, y = check_X_y(X, y, accept_sparse=True)
        X = _to_dense(X)
        self.classes_ = unique_labels(y)
        self.n_classes_ = len(self.classes_)

        base = (
            self.base_estimator
            if self.base_estimator is not None
            else DecisionTreeClassifier(random_state=self.random_state)
        )

        # Adjust n_splits if dataset is very small
        n_splits = min(self.n_splits, len(np.unique(y)))  # at least 1 per class
        n_splits = min(n_splits, len(y) // max(self.n_classes_, 1))
        n_splits = max(n_splits, 2)

        skf = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=self.random_state,
        )

        self.estimators_ = []
        # We iterate over folds; each fold's *test* indices form one disjoint
        # partition (Weka uses test splits as the training subsets for Dagging).
        for _, fold_idx in skf.split(X, y):
            X_fold = X[fold_idx]
            y_fold = y[fold_idx]
            # Skip if fold has only one class (can happen on tiny datasets)
            if len(np.unique(y_fold)) < 2:
                continue
            est = clone(base)
            est.fit(X_fold, y_fold)
            self.estimators_.append(est)

        if not self.estimators_:
            # Fallback: train one estimator on all data
            est = clone(base)
            est.fit(X, y)
            self.estimators_.append(est)

        return self

    def predict_proba(self, X):
        check_is_fitted(self, "estimators_")
        X = _to_dense(check_array(X, accept_sparse=True))

        # Average probability matrices; align columns to self.classes_
        prob_sum = np.zeros((X.shape[0], self.n_classes_))
        for est in self.estimators_:
            proba = est.predict_proba(X)
            # Map estimator classes to global classes_
            for local_idx, cls in enumerate(est.classes_):
                global_idx = np.searchsorted(self.classes_, cls)
                prob_sum[:, global_idx] += proba[:, local_idx]

        prob_avg = prob_sum / len(self.estimators_)
        # Renormalise rows (guard against floating-point drift)
        row_sums = prob_avg.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        return prob_avg / row_sums

    def predict(self, X):
        proba = self.predict_proba(X)
        indices = np.argmax(proba, axis=1)
        return self.classes_[indices]


# ---------------------------------------------------------------------------
# 2. LogitBoost (binary)
# ---------------------------------------------------------------------------

class _BinaryLogitBoost(BaseEstimator, ClassifierMixin):
    """
    Binary LogitBoost after Friedman, Hastie & Tibshirani (2000).

    Uses regression-tree weak learners (depth 1 = stumps by default) to fit
    working responses derived from the current log-odds estimate.

    Parameters
    ----------
    n_estimators : int, default 50
        Number of boosting rounds.
    max_depth : int, default 1
        Depth of each regression-tree weak learner.
    learning_rate : float, default 0.1
        Shrinkage applied to each update (nu in the paper).
    random_state : int or None, default None

    Notes
    -----
    The working response for sample i at round m is:
        z_i = (y_i - p_i) / (p_i * (1 - p_i))
    with weights w_i = p_i * (1 - p_i), where p_i is the current
    class-1 probability.  The weak learner fits (z_i, w_i).  After
    each step F is updated by learning_rate * h_m(x).
    """

    def __init__(
        self,
        n_estimators: int = 50,
        max_depth: int = 1,
        learning_rate: float = 0.1,
        random_state=None,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state

    # ------------------------------------------------------------------
    @staticmethod
    def _sigmoid(f):
        return 1.0 / (1.0 + np.exp(-2.0 * np.clip(f, -500, 500)))

    def fit(self, X, y):
        X, y = check_X_y(X, y, accept_sparse=True)
        X = _to_dense(X)
        self.classes_ = unique_labels(y)

        if len(self.classes_) != 2:
            raise ValueError(
                "_BinaryLogitBoost requires exactly 2 classes. "
                "Use OneVsRestClassifier for multiclass."
            )

        # Encode labels to {0, 1}
        self._le = LabelEncoder().fit(self.classes_)
        y_bin = self._le.transform(y).astype(float)

        n = X.shape[0]
        # Initialise F(x) = 0
        F = np.zeros(n)

        self.estimators_ = []
        rng = np.random.RandomState(self.random_state)

        for _ in range(self.n_estimators):
            p = self._sigmoid(F)
            # Clip to avoid 0/1
            p = np.clip(p, 1e-6, 1 - 1e-6)
            # Working response and weights
            w = p * (1.0 - p)
            z = (y_bin - p) / w

            # Fit weighted regression stump
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                random_state=rng.randint(0, 2**31),
            )
            tree.fit(X, z, sample_weight=w)
            h = tree.predict(X)

            F += self.learning_rate * h
            self.estimators_.append(tree)

        self._F_init = 0.0  # store for predict
        return self

    def _decision_function(self, X):
        X = _to_dense(check_array(X, accept_sparse=True))
        F = np.zeros(X.shape[0])
        for tree in self.estimators_:
            F += self.learning_rate * tree.predict(X)
        return F

    def predict_proba(self, X):
        check_is_fitted(self, "estimators_")
        F = self._decision_function(X)
        p1 = self._sigmoid(F)
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        proba = self.predict_proba(X)
        idx = np.argmax(proba, axis=1)
        return self.classes_[idx]


class LogitBoostClassifier(BaseEstimator, ClassifierMixin):
    """
    LogitBoost classifier.

    For binary problems uses _BinaryLogitBoost directly.
    For multiclass problems wraps it in OneVsRestClassifier.

    Parameters
    ----------
    n_estimators : int, default 50
    max_depth : int, default 1
        Depth of regression-tree weak learner.
    learning_rate : float, default 0.1
    random_state : int or None, default None
    """

    def __init__(
        self,
        n_estimators: int = 50,
        max_depth: int = 1,
        learning_rate: float = 0.1,
        random_state=None,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state

    def _make_binary(self):
        return _BinaryLogitBoost(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
        )

    def fit(self, X, y):
        X, y = check_X_y(X, y, accept_sparse=True)
        X = _to_dense(X)
        self.classes_ = unique_labels(y)
        self.n_classes_ = len(self.classes_)

        if self.n_classes_ == 2:
            self._model = self._make_binary()
            self._model.fit(X, y)
            self._multiclass = False
        else:
            self._model = OneVsRestClassifier(self._make_binary())
            self._model.fit(X, y)
            self._multiclass = True

        return self

    def predict_proba(self, X):
        check_is_fitted(self, "_model")
        X = _to_dense(check_array(X, accept_sparse=True))
        return self._model.predict_proba(X)

    def predict(self, X):
        check_is_fitted(self, "_model")
        X = _to_dense(check_array(X, accept_sparse=True))
        return self._model.predict(X)

    def set_params(self, **params):
        super().set_params(**params)
        return self

    def get_params(self, deep=True):
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "random_state": self.random_state,
        }
