from __future__ import annotations
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from .common import as_float_matrix, as_target_vector, squared_distances


class LVQClassifier(ClassifierMixin, BaseEstimator):

    def __init__(self, n_prototypes=3, learning_rate=0.05, epochs=30,
                 random_state=42):
        
        self.n_prototypes = n_prototypes
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.random_state = random_state

    def fit(self, X, y):

        X = as_float_matrix(X)
        y = as_target_vector(y, n_samples=len(X))

        if self.n_prototypes < 1:
            raise ValueError("n_prototypes deve ser positivo.")
        
        if self.learning_rate <= 0:
            raise ValueError("learning_rate deve ser positivo.")
        
        if self.epochs < 1:
            raise ValueError("epochs deve ser positivo.")

        self.classes_ = np.unique(y)
        rng = np.random.default_rng(self.random_state)
        prototypes = []
        prototype_labels = []

        for class_label in self.classes_:
            class_samples = X[y == class_label]
            chosen = rng.choice(
                len(class_samples),
                size=self.n_prototypes,
                replace=len(class_samples) < self.n_prototypes,
            )

            prototypes.extend(class_samples[chosen])

            prototype_labels.extend([class_label] * self.n_prototypes)

        self.prototypes_ = np.asarray(prototypes, dtype=float)

        self.labels_ = np.asarray(prototype_labels)

        for epoch in range(self.epochs):

            fraction = epoch / (self.epochs - 1) if self.epochs > 1 else 0.0

            eta = self.learning_rate * (1.0 - fraction)

            for sample_idx in rng.permutation(len(X)):

                x = X[sample_idx]

                d2 = squared_distances(x[None, :], self.prototypes_)[0]

                winner = int(np.argmin(d2))

                direction = 1.0 if self.labels_[winner] == y[sample_idx] else -1.0
                self.prototypes_[winner] += (
                    direction * eta * (x - self.prototypes_[winner])
                )

        return self

    def predict(self, X):
        
        X = as_float_matrix(X)
        d2 = squared_distances(X, self.prototypes_)
        return self.labels_[np.argmin(d2, axis=1)]


LVQ_PARAM_GRID = {
    "n_prototypes": [1, 3, 5],
    "learning_rate": [0.05, 0.1],
}