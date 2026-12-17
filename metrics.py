"""Geometric tracking metrics; these do not measure completion."""
import numpy as np

def tracking_errors(states, path):
    x = np.asarray(states, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or len(x) == 0:
        raise ValueError('Expected nonempty (N,3) states')
    return np.array([path.project(p[:2]).distance for p in x])

def tracking_rmse(states, path):
    return float(np.sqrt(np.mean(tracking_errors(states, path)**2)))
