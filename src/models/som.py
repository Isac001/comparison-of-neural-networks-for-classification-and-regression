from __future__ import annotations
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from .common import as_float_matrix, as_target_vector, squared_distances


class SOMClassifier(ClassifierMixin, BaseEstimator):

    def __init__(self, grid_size=4, sigma0=1.0, epochs=30,
                 random_state=42):
        
        self.grid_size = grid_size
        self.sigma0 = sigma0
        self.epochs = epochs
        self.random_state = random_state

    def fit(self, X, y):

        X = as_float_matrix(X)
        y = as_target_vector(y, n_samples=len(X))

        if self.grid_size < 1 or self.epochs < 1:
            raise ValueError("grid_size e epochs devem ser positivos.")
        
        if self.sigma0 < 0.5:
            raise ValueError("sigma0 deve ser maior ou igual ao raio final 0.5.")

        self.classes_, y_index = np.unique(y, return_inverse=True)
        rng = np.random.default_rng(self.random_state)
        n_samples = len(X)
        n_neurons = self.grid_size ** 2

        grid = np.array(
            [(row, col)
             for row in range(self.grid_size)
             for col in range(self.grid_size)],
            dtype=float,
        )
        grid_d2 = squared_distances(grid, grid)

        initial_idx = rng.choice(
            n_samples, size=n_neurons, replace=n_neurons > n_samples
        )
        self.weights_ = X[initial_idx].copy()

        for epoch in range(self.epochs):

            fraction = epoch / (self.epochs - 1) if self.epochs > 1 else 0.0
            sigma = self.sigma0 + (0.5 - self.sigma0) * fraction

            sample_neuron_d2 = squared_distances(X, self.weights_)
            bmu = np.argmin(sample_neuron_d2, axis=1)

            H = np.exp(-grid_d2[:, bmu] / (2.0 * sigma ** 2))

            denominator = np.sum(H, axis=1, keepdims=True)
            numerator = H @ X
            new_weights = self.weights_.copy()
            occupied = denominator[:, 0] > 0.0
            new_weights[occupied] = (
                numerator[occupied] / denominator[occupied]
            )
            self.weights_ = new_weights

        final_bmu = np.argmin(squared_distances(X, self.weights_), axis=1)
        votes = np.zeros((n_neurons, len(self.classes_)), dtype=int)
        np.add.at(votes, (final_bmu, y_index), 1)
        neuron_class_index = np.argmax(votes, axis=1)

        empty = np.sum(votes, axis=1) == 0
        labeled_neurons = np.flatnonzero(~empty)
        if np.any(empty):
            nearest_labeled = np.argmin(
                squared_distances(
                    self.weights_[empty], self.weights_[labeled_neurons]
                ),
                axis=1,
            )
            neuron_class_index[empty] = neuron_class_index[
                labeled_neurons[nearest_labeled]
            ]

        self.labels_ = self.classes_[neuron_class_index]
        return self

    def predict(self, X):
        X = as_float_matrix(X)
        bmu = np.argmin(squared_distances(X, self.weights_), axis=1)
        return self.labels_[bmu]


SOM_PARAM_GRID = {
    "grid_size": [4, 6, 8],
    "sigma0": [1.0, 2.0],
}