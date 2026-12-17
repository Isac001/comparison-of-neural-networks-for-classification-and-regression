from __future__ import annotations
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from .common import as_float_matrix, as_target_vector, one_hot


class MLPClassifier(ClassifierMixin, BaseEstimator):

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

    @staticmethod
    def _softmax(logits):

        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_values = np.exp(shifted)
        return exp_values / np.sum(exp_values, axis=1, keepdims=True)

    def _forward(self, X):

        Xb = self._add_bias(X)
        hidden = np.tanh(Xb @ self.W_)
        hidden_b = self._add_bias(hidden)
        probabilities = self._softmax(hidden_b @ self.M_)
        return Xb, hidden, hidden_b, probabilities

    def fit(self, X, y):

        X = as_float_matrix(X)
        y = as_target_vector(y, n_samples=len(X))

        if self.n_hidden < 1 or self.epochs < 1 or self.batch_size < 1:
            raise ValueError("n_hidden, epochs e batch_size devem ser positivos.")
        
        if self.learning_rate <= 0:
            raise ValueError("learning_rate deve ser positivo.")
        
        if not 0 <= self.momentum < 1:
            raise ValueError("momentum deve estar no intervalo [0, 1).")

        self.classes_, T = one_hot(y)
        rng = np.random.default_rng(self.random_state)
        n_samples, n_features = X.shape
        n_classes = T.shape[1]

        self.W_ = rng.normal(
            0.0, 1.0 / np.sqrt(n_features),
            size=(n_features + 1, self.n_hidden),
        )

        self.M_ = rng.normal(
            0.0, 1.0 / np.sqrt(self.n_hidden),
            size=(self.n_hidden + 1, n_classes),
        )

        velocity_W = np.zeros_like(self.W_)
        velocity_M = np.zeros_like(self.M_)

        for _epoch in range(self.epochs):
            indices = rng.permutation(n_samples)

            for start in range(0, n_samples, self.batch_size):
                batch_idx = indices[start:start + self.batch_size]
                X_batch = X[batch_idx]
                T_batch = T[batch_idx]
                batch_len = len(batch_idx)

                Xb, hidden, hidden_b, Y = self._forward(X_batch)

                delta_out = Y - T_batch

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

    def predict_proba(self, X):

        X = as_float_matrix(X)
        return self._forward(X)[3]

    def predict(self, X):
        
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]


MLP_PARAM_GRID = {
    "n_hidden": [5, 10, 20],
    "learning_rate": [0.01, 0.05],
}