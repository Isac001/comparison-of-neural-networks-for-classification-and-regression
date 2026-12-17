from __future__ import annotations
import numpy as np


def as_float_matrix(X: np.ndarray, name: str = "X") -> np.ndarray:

    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError(f"{name} deve ser uma matriz 2D; recebido ndim={X.ndim}.")
    
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f"{name} nao pode estar vazio.")
    
    if not np.all(np.isfinite(X)):
        raise ValueError(f"{name} contem NaN ou valores infinitos.")
    
    return X


def as_target_vector(y: np.ndarray, n_samples: int | None = None) -> np.ndarray:

    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.ravel()

    if y.ndim != 1:
        raise ValueError("y deve ser um vetor 1D ou uma matriz de uma coluna.")
    
    if n_samples is not None and len(y) != n_samples:
        raise ValueError("X e y possuem quantidades diferentes de amostras.")
    
    if len(y) == 0:
        raise ValueError("y nao pode estar vazio.")
    
    return y


def squared_distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:

    A = as_float_matrix(A, "A")
    B = as_float_matrix(B, "B")

    if A.shape[1] != B.shape[1]:
        raise ValueError("A e B devem possuir a mesma quantidade de atributos.")

    d2 = (
        np.sum(A * A, axis=1)[:, None]
        + np.sum(B * B, axis=1)[None, :]
        - 2.0 * (A @ B.T)
    )

    return np.maximum(d2, 0.0)


def one_hot(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:

    y = as_target_vector(y)
    classes, y_index = np.unique(y, return_inverse=True)
    targets = np.eye(len(classes), dtype=float)[y_index]
    return classes, targets


def kmeans(
    X: np.ndarray,
    n_clusters: int,
    rng: np.random.Generator,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> np.ndarray:
    
    X = as_float_matrix(X)
    n_samples = len(X)

    if not isinstance(n_clusters, (int, np.integer)) or n_clusters < 1:
        raise ValueError("n_clusters deve ser um inteiro positivo.")
    
    if n_clusters > n_samples:

        raise ValueError(
            f"K={n_clusters} excede o numero de amostras de treino ({n_samples})."
        )
    
    if max_iter < 1:

        raise ValueError("max_iter deve ser positivo.")

    initial_idx = rng.choice(n_samples, size=n_clusters, replace=False)

    centers = X[initial_idx].copy()

    for _ in range(max_iter):

        assignments = np.argmin(squared_distances(X, centers), axis=1)

        new_centers = centers.copy()

        for cluster_id in range(n_clusters):

            members = X[assignments == cluster_id]

            if len(members) > 0:

                new_centers[cluster_id] = np.mean(members, axis=0)

        shift = np.linalg.norm(new_centers - centers)

        centers = new_centers

        if shift <= tol:

            break

    return centers


def rbf_width(centers: np.ndarray, factor: float) -> float:

    centers = as_float_matrix(centers, "centers")

    if factor <= 0:
        raise ValueError("width_factor deve ser positivo.")

    n_centers = len(centers)

    if n_centers < 1:
        raise ValueError("E necessario ao menos um centro RBF.")

    pairwise_d2 = squared_distances(centers, centers)

    d_max = float(np.sqrt(np.max(pairwise_d2)))

    sigma = factor * d_max / np.sqrt(2.0 * n_centers)

    return max(float(sigma), 1e-12)


def solve_ridge(H: np.ndarray, T: np.ndarray, reg: float) -> np.ndarray:

    H = as_float_matrix(H, "H")
    T = np.asarray(T, dtype=float)

    if T.ndim == 1:
        T = T[:, None]

    if T.ndim != 2 or T.shape[0] != H.shape[0]:
        raise ValueError("T deve ter o mesmo numero de linhas que H.")
    
    if reg < 0:
        raise ValueError("reg nao pode ser negativo.")
    
    if not np.all(np.isfinite(T)):
        raise ValueError("T contem NaN ou valores infinitos.")

    identity = np.eye(H.shape[1], dtype=float)

    lhs = H.T @ H + reg * identity

    rhs = H.T @ T
    
    return np.linalg.solve(lhs, rhs)