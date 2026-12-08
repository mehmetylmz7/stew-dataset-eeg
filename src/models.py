"""Model tanımları: StandardScaler + SVC (RBF) ve StandardScaler + LDA (lsqr, shrinkage).

Tüm ön işleme adımları sklearn Pipeline içinde olduğundan, ölçekleyici
YALNIZCA `fit` çağrısına verilen (eğitim) verisinde öğrenilir; validation/test
verisi sadece `transform` edilir.
"""
from __future__ import annotations

from itertools import product

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config

MODEL_NAMES = ["SVM", "LDA"]


def build_svm(C: float = 1.0, gamma="scale") -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=C, gamma=gamma, class_weight="balanced",
                    decision_function_shape="ovr", random_state=config.RANDOM_SEED)),
    ])


def build_lda(shrinkage="auto") -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage=shrinkage)),
    ])


def build_model(name: str, params: dict) -> Pipeline:
    if name == "SVM":
        return build_svm(**params)
    if name == "LDA":
        return build_lda(**params)
    raise ValueError(f"Bilinmeyen model: {name}")


def param_grid(name: str) -> list[dict]:
    grid = config.SVM_PARAM_GRID if name == "SVM" else config.LDA_PARAM_GRID
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in product(*(grid[k] for k in keys))]


def decision_scores(model: Pipeline, X: np.ndarray) -> np.ndarray:
    """Continuous scores: (n,) for binary, (n, n_classes) for multiclass."""
    return model.decision_function(X)
