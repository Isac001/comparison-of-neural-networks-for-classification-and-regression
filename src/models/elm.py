"""Extreme Learning Machine (ELM) para classificacao, implementada em NumPy."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from .common import as_float_matrix, as_target_vector, one_hot, solve_ridge


class ELMClassifier(ClassifierMixin, BaseEstimator):

    def __init__(self, n_hidden=20, reg=1e-3, random_state=42):

        self.n_hidden = n_hidden
        self.reg = reg
        self.random_state = random_state

    def _hidden(self, X):

        return np.tanh(X @ self.input_weights_ + self.bias_)

    def fit(self, X, y):

        X = as_float_matrix(X)
        y = as_target_vector(y, n_samples=len(X))

        if self.n_hidden < 1:
            raise ValueError("n_hidden deve ser positivo.")
        
        if self.reg < 0:
            raise ValueError("reg nao pode ser negativo.")

        self.classes_, T = one_hot(y)

        rng = np.random.default_rng(self.random_state)

        self.input_weights_ = rng.uniform(
            -1.0, 1.0, size=(X.shape[1], self.n_hidden)
        )

        self.bias_ = rng.uniform(-1.0, 1.0, size=self.n_hidden)

        H = self._hidden(X)

        self.weights_ = solve_ridge(H, T, self.reg)

        return self

    def decision_function(self, X):

        X = as_float_matrix(X)
        return self._hidden(X) @ self.weights_

    def predict(self, X):
        
        outputs = self.decision_function(X)
        return self.classes_[np.argmax(outputs, axis=1)]


ELM_PARAM_GRID = {
    "n_hidden": [20, 50, 100, 200],
    "reg": [1e-3, 1e-1],
}