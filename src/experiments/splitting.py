"""Train/test splits and cross-validation."""

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    StratifiedKFold,
    train_test_split
)


# ==================================================
# ESTRATIFICAÇÃO DA REGRESSÃO POR QUINTIS
# ==================================================

def target_quintiles(y, n_bins=5):
    """
    Divides a continuous target into approximately
    equal-frequency groups.

    Ranking is used to handle repeated target values.
    """

    y = np.asarray(y, dtype=float).ravel()

    if not np.isfinite(y).all():
        raise ValueError(
            "O alvo possui valores ausentes ou infinitos."
        )

    if len(y) < n_bins:
        raise ValueError(
            "Amostras insuficientes para criar os quintis."
        )

    ranks = pd.Series(y).rank(
        method="first"
    )

    bins = pd.qcut(
        ranks,
        q=n_bins,
        labels=False
    )

    bins = np.asarray(
        bins,
        dtype=int
    )

    return bins


# ==================================================
# FUNÇÃO GERAL DE DIVISÃO
# ==================================================

def _generate_splits(
    X,
    y,
    n_realizations,
    test_size,
    random_state,
    stratify
):
    """
    Generates reproducible train/test partitions.
    """

    realizations = []

    for i in range(n_realizations):

        seed = random_state + i

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=seed,
            stratify=stratify
        )

        realizations.append({
            "realization": i + 1,
            "random_state": seed,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test

        })

    return realizations


# ==================================================
# CLASSIFICAÇÃO
# ==================================================

def generate_classification_splits(
    X,
    y,
    n_realizations=20,
    test_size=0.20,
    random_state=1
):

    y = np.asarray(y)

    return _generate_splits(
        X=X,
        y=y,
        n_realizations=n_realizations,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )


# ==================================================
# REGRESSÃO
# ==================================================

def generate_regression_splits(
    X,
    y,
    n_realizations=20,
    test_size=0.20,
    random_state=1
):

    y = np.asarray(y, dtype=float).ravel()

    y_bins = target_quintiles(
        y,
        n_bins=5
    )

    return _generate_splits(
        X=X,
        y=y,
        n_realizations=n_realizations,
        test_size=test_size,
        random_state=random_state,
        stratify=y_bins

    )


# ==================================================
# VALIDAÇÃO CRUZADA - CLASSIFICAÇÃO
# ==================================================

def create_classification_cv(
    n_splits=5,
    random_state=42
):

    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state

    )


# ==================================================
# VALIDAÇÃO CRUZADA - REGRESSÃO
# ==================================================

def create_regression_cv(
    y,
    n_splits=5,
    random_state=42
):

    y_bins = target_quintiles(
        y,
        n_bins=5
    )

    counts = np.bincount(
        y_bins,
        minlength=5
    )

    if counts.min() < n_splits:
        raise ValueError(
            "Cada quintil precisa possuir pelo menos "
            f"{n_splits} amostras. Contagens: {counts}"
        )

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    splits = list(
        cv.split(
            np.zeros(len(y_bins)),
            y_bins
        )
    )

    return splits