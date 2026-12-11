"""Final regression-kernel BADGE selector.

Selectors receive features and observed identities, never candidate responses or holdout.
"""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cholesky, solve_triangular


def posterior_features(features, observed, sigma=0.1):
    features = np.asarray(features, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    gram = np.eye(features.shape[1]) + observed.T @ observed / (sigma * sigma)
    lower = cholesky(gram, lower=True)
    result = solve_triangular(lower, features.T, lower=True).T
    assert np.isfinite(result).all()
    return result


def d2_weights(pool, centers):
    if len(centers) == 0:
        return np.ones(len(pool), dtype=float)
    return np.maximum(cdist(pool, centers, metric="sqeuclidean").min(axis=1), 0.0)


def badge_pick(pool, centers, rng):
    # Continue k-means++ seeding across acquisition rounds. The initial center
    # is uniform, as in the regression BMDAL/ITERPERT implementation.
    weights = d2_weights(pool, centers)
    if not np.isfinite(weights).all():
        raise ValueError("Nonfinite D2 distances")
    p = weights / weights.sum() if weights.sum() > 1e-20 else None
    i = int(rng.choice(len(pool), p=p))
    return i, float(weights[i])
