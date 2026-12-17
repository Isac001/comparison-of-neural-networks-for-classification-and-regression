from __future__ import annotations
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from .common import (
    as_float_matrix,
    as_target_vector,
    kmeans,
    one_hot,
    rbf_width,
    solve_ridge,
    squared_distances,
)


class RBFClassifier(ClassifierMixin, BaseEstimator):

    def __init__(self, n_centers=10, width_factor=1.0, reg=1e-3,
                 random_state=42):
        
        self.n_centers = n_centers
        self.width_factor = width_factor
        self.reg = reg
        self.random_state = random_state

    def _hidden(self, X):

        d2 = squared_distances(X, self.centers_)
        return np.exp(-d2 / (2.0 * self.sigma_ ** 2))

    def fit(self, X, y):

        X = as_float_matrix(X)
        y = as_target_vector(y, n_samples=len(X))

        if self.n_centers < 1 or self.n_centers > len(X):

            raise ValueError(
                f"n_centers deve estar entre 1 e {len(X)} (amostras de treino)."
            )
        
        if self.reg < 0:
            raise ValueError("reg nao pode ser negativo.")

        self.classes_, T = one_hot(y)
        rng = np.random.default_rng(self.random_state)

        self.centers_ = kmeans(X, self.n_centers, rng)

        self.sigma_ = rbf_width(self.centers_, self.width_factor)

        Phi = self._hidden(X)

        self.weights_ = solve_ridge(Phi, T, self.reg)

        return self

    def decision_function(self, X):

        X = as_float_matrix(X)
        return self._hidden(X) @ self.weights_

    def predict(self, X):

        outputs = self.decision_function(X)
        return self.classes_[np.argmax(outputs, axis=1)]

RBF_PARAM_GRID = {
    "n_centers": [5, 10, 20, 40],
    "width_factor": [0.5, 1.0, 2.0],
}

RBF_ARTIFICIAL_PARAM_GRID = {
    "n_centers": [5, 10, 20],
    "width_factor": [0.5, 1.0, 2.0],
}