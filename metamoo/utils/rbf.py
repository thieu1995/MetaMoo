"""Radial basis model with an affine tail for vector responses."""

import numpy as np
from scipy.spatial.distance import cdist


class RBF:
    def __init__(self, kernel="gaussian"):
        if kernel not in ("gaussian", "cubic"):
            raise ValueError("Expected gaussian or cubic kernel")
        self.kernel = kernel

    def design(self, x):
        z = (x - self.center) / self.scale
        dist = cdist(z, self.nodes)
        basis = np.exp2(-(dist**2)) if self.kernel == "gaussian" else dist**3
        return basis, np.column_stack((np.ones(len(x)), z))

    def fit(self, x, y):
        x = np.asarray(x, float)
        self.center = 0.5 * (x.max(axis=0) + x.min(axis=0))
        span = np.ptp(x, axis=0)
        self.scale = np.where(span > 0, span / 2, 1.0)
        self.nodes = (x - self.center) / self.scale
        phi, p = self.design(x)
        # Reduce dependent affine directions before forming the saddle-point system.
        _, _, self.axes = np.linalg.svd(p, full_matrices=False)
        q = np.dot(p, self.axes.T)
        n = q.shape[1]
        a = np.block([[phi, q], [q.T, np.zeros((n, n))]])
        b = np.concatenate((y, np.zeros((n, *np.shape(y)[1:]))))
        self.weights = np.linalg.lstsq(a, b, rcond=None)[0]
        return self

    def predict(self, x):
        phi, p = self.design(np.asarray(x, float))
        return np.dot(np.column_stack((phi, np.dot(p, self.axes.T))), self.weights)
