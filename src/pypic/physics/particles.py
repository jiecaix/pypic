"""Particle-beam analysis helpers."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans


def calculate_emittance_spot(
    ux: np.ndarray,
    uy: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[float, float, float, float]:
    """Estimate the minimum spot size from transverse emittance."""

    emittance_x = np.sqrt(np.mean(x**2) * np.mean(ux**2) - np.mean(x * ux) ** 2)
    emittance_y = np.sqrt(np.mean(y**2) * np.mean(uy**2) - np.mean(y * uy) ** 2)

    beta_x = np.mean(x**2) / emittance_x
    beta_y = np.mean(y**2) / emittance_y
    sigma_x_min = np.sqrt(emittance_x * beta_x)
    sigma_y_min = np.sqrt(emittance_y * beta_y)
    return float(sigma_x_min), float(sigma_y_min), float(emittance_x), float(emittance_y)


def extract_accelerated_electrons(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    uz: np.ndarray,
    features: np.ndarray | None = None,
    n_clusters: int = 2,
) -> dict[str, np.ndarray]:
    """Cluster particles and return the cluster with the highest momentum centroid."""

    if len(x) != len(ux):
        raise ValueError("Input arrays must have the same length.")

    if features is None:
        features = np.column_stack((uz,))
    elif features.shape[0] != len(x):
        raise ValueError("features must have the same number of rows as particles.")

    kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init="auto")
    labels = kmeans.fit_predict(features)
    centroids = kmeans.cluster_centers_.squeeze()

    if np.ndim(centroids) > 1:
        accelerated_label = int(np.argmax(np.linalg.norm(centroids, axis=-1)))
    else:
        accelerated_label = int(np.argmax(np.atleast_1d(centroids)))

    indices = np.where(labels == accelerated_label)[0]
    return {
        "centroids": centroids,
        "indices": indices,
        "labels": labels,
        "ux": ux[indices],
        "uy": uy[indices],
        "uz": uz[indices],
        "x": x[indices],
        "y": y[indices],
        "z": z[indices],
    }


__all__ = ["calculate_emittance_spot", "extract_accelerated_electrons"]
