from __future__ import annotations
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from .common import (
    as_float_matrix,
    as_target_vector,
    kmeans,
    rbf_width,
    solve_ridge,
    squared_distances,
)


def standardize_target(y):

    mean = float(np.mean(y))
    std = float(np.std(y))
    if std < 1e-12:
        std = 1.0
    return (y - mean) / std, mean, std


class MLPRegressor(RegressorMixin, BaseEstimator):

    def __init__(self, n_hidden=10, learning_rate=0.01, momentum=0.9,
                 epochs=150, batch_size=32, random_state=42):
        
        self.n_hidden = n_hidden
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

    @staticmethod
    def _add_bias(A):
        return np.column_stack((np.ones(len(A)), A))

    def fit(self, X, y):

        X = as_float_matrix(X)

        y = np.asarray(as_target_vector(y, n_samples=len(X)), dtype=float)

        if not np.all(np.isfinite(y)):
            raise ValueError("y contem NaN ou valores infinitos.")
        
        if self.n_hidden < 1 or self.epochs < 1 or self.batch_size < 1:
            raise ValueError("n_hidden, epochs e batch_size devem ser positivos.")
        
        if self.learning_rate <= 0:
            raise ValueError("learning_rate deve ser positivo.")
        
        if not 0 <= self.momentum < 1:
            raise ValueError("momentum deve estar no intervalo [0, 1).")

        rng = np.random.default_rng(self.random_state)

        n_samples, n_features = X.shape

        self.y_mean_ = float(np.mean(y))
        self.y_std_ = float(np.std(y))

        if self.y_std_ < 1e-12:
            self.y_std_ = 1.0

        y_scaled = (y - self.y_mean_) / self.y_std_

        self.W_ = rng.normal(
            0.0, 1.0 / np.sqrt(n_features),
            size=(n_features + 1, self.n_hidden),
        )

        self.M_ = rng.normal(
            0.0, 1.0 / np.sqrt(self.n_hidden),
            size=(self.n_hidden + 1, 1),
        )

        velocity_W = np.zeros_like(self.W_)

        velocity_M = np.zeros_like(self.M_)

        for _epoch in range(self.epochs):

            indices = rng.permutation(n_samples)

            for start in range(0, n_samples, self.batch_size):

                batch_idx = indices[start:start + self.batch_size]
                X_batch = X[batch_idx]
                y_batch = y_scaled[batch_idx]
                batch_len = len(batch_idx)

                Xb = self._add_bias(X_batch)
                hidden = np.tanh(Xb @ self.W_)
                hidden_b = self._add_bias(hidden)
                prediction = (hidden_b @ self.M_).ravel()

                error = prediction - y_batch
                delta_out = error[:, None]
                delta_hidden = (
                    delta_out @ self.M_[1:, :].T
                ) * (1.0 - hidden ** 2)

                grad_M = (hidden_b.T @ delta_out) / batch_len
                grad_W = (Xb.T @ delta_hidden) / batch_len

                velocity_M = (
                    self.momentum * velocity_M
                    - self.learning_rate * grad_M
                )
                velocity_W = (
                    self.momentum * velocity_W
                    - self.learning_rate * grad_W
                )
                self.M_ += velocity_M
                self.W_ += velocity_W

        return self

    def predict(self, X):

        X = as_float_matrix(X)
        Xb = self._add_bias(X)
        hidden = np.tanh(Xb @ self.W_)
        hidden_b = self._add_bias(hidden)
        prediction_scaled = (hidden_b @ self.M_).ravel()

        return prediction_scaled * self.y_std_ + self.y_mean_


class RBFRegressor(RegressorMixin, BaseEstimator):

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
        y = np.asarray(as_target_vector(y, n_samples=len(X)), dtype=float)

        if not np.all(np.isfinite(y)):
            raise ValueError("y contem NaN ou valores infinitos.")
        
        if self.n_centers < 1 or self.n_centers > len(X):
            raise ValueError(
                f"n_centers deve estar entre 1 e {len(X)} (amostras de treino)."
            )
        
        if self.reg < 0:
            raise ValueError("reg nao pode ser negativo.")

        rng = np.random.default_rng(self.random_state)
        self.centers_ = kmeans(X, self.n_centers, rng)
        self.sigma_ = rbf_width(self.centers_, self.width_factor)
        y_scaled, self.y_mean_, self.y_std_ = standardize_target(y)
        Phi = self._hidden(X)
        self.weights_ = solve_ridge(Phi, y_scaled, self.reg)

        return self

    def predict(self, X):

        X = as_float_matrix(X)
        prediction_scaled = (self._hidden(X) @ self.weights_).ravel()

        return prediction_scaled * self.y_std_ + self.y_mean_


class ELMRegressor(RegressorMixin, BaseEstimator):

    def __init__(self, n_hidden=100, reg=1e-3, random_state=42):

        self.n_hidden = n_hidden
        self.reg = reg
        self.random_state = random_state

    def _hidden(self, X):
        return np.tanh(X @ self.input_weights_ + self.bias_)

    def fit(self, X, y):

        X = as_float_matrix(X)
        y = np.asarray(as_target_vector(y, n_samples=len(X)), dtype=float)

        if not np.all(np.isfinite(y)):
            raise ValueError("y contem NaN ou valores infinitos.")
        
        if self.n_hidden < 1:
            raise ValueError("n_hidden deve ser positivo.")
        
        if self.reg < 0:
            raise ValueError("reg nao pode ser negativo.")

        rng = np.random.default_rng(self.random_state)

        self.input_weights_ = rng.uniform(
            -1.0, 1.0, size=(X.shape[1], self.n_hidden)
        )
        self.bias_ = rng.uniform(-1.0, 1.0, size=self.n_hidden)

        y_scaled, self.y_mean_, self.y_std_ = standardize_target(y)

        H = self._hidden(X)

        self.weights_ = solve_ridge(H, y_scaled, self.reg)

        return self

    def predict(self, X):

        X = as_float_matrix(X)
        prediction_scaled = (self._hidden(X) @ self.weights_).ravel()
        
        return prediction_scaled * self.y_std_ + self.y_mean_


REGRESSORS = {
    "MLP": (
        MLPRegressor,
        {"n_hidden": [5, 10, 20], "learning_rate": [0.01, 0.05]},
    ),
    "RBF": (
        RBFRegressor,
        {"n_centers": [10, 20, 40], "width_factor": [0.5, 1.0, 2.0]},
    ),
    "ELM": (
        ELMRegressor,
        {"n_hidden": [20, 50, 100, 200], "reg": [1e-3, 1e-1]},
    ),
}