"""Linear classifier (logistic regression) and gradient math.

Weights are stored as ``[bias, w1, w2, w3, w4]`` in float64.  Each worker
computes the mean cross-entropy gradient over its own contiguous record slice;
the coordinator combines slice gradients with the slice sample counts.  This
gives exactly the same full-batch gradient as a single worker running over the
whole batch, up to floating-point summation order (well below the tolerance
used by the checks).
"""

import numpy as np

FEATURE_DIM = 4
WEIGHT_LEN = FEATURE_DIM + 1


def initial_weights() -> np.ndarray:
    return np.zeros(WEIGHT_LEN, dtype=np.float64)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def slice_gradient(weights, features, labels) -> np.ndarray:
    """Mean binary cross-entropy gradient on one record slice."""
    w = np.asarray(weights, dtype=np.float64)
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != FEATURE_DIM or y.shape != (x.shape[0],):
        raise ValueError("feature/label shape mismatch")
    if x.shape[0] == 0:
        raise ValueError("empty record slice")

    residual = sigmoid(x @ w[1:] + w[0]) - y
    gradient = np.empty(WEIGHT_LEN, dtype=np.float64)
    gradient[0] = residual.mean()
    gradient[1:] = x.T @ residual / x.shape[0]
    return gradient


def combine_slice_gradients(slice_gradients, slice_counts) -> np.ndarray:
    """Count-weighted mean of slice gradients, summed in canonical shard order."""
    total = 0
    combined = np.zeros(WEIGHT_LEN, dtype=np.float64)
    for gradient, count in zip(slice_gradients, slice_counts):
        combined += np.asarray(gradient, dtype=np.float64) * count
        total += count
    if total == 0:
        raise ValueError("cannot combine zero samples")
    return combined / total
