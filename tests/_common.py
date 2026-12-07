"""Shared helpers for the unittest suite (adds python/ to sys.path, small fixtures)."""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, 'python'))

import numpy as np  # noqa: E402
import math_engine as me  # noqa: E402

_DS = None


def tree():
    """The full 2032-component dataset from data/gmm.json (cached)."""
    global _DS
    if _DS is None:
        _DS = me.load_dataset()
    return _DS


def rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def small_dataset():
    """A small, overlapping two-class anisotropic GMM fixture (3 + 2 components)."""
    def cov(l1, l2, th):
        R = rot(th)
        return R @ np.diag([l1, l2]) @ R.T
    A = me.GMM([0.5, 0.3, 0.2],
               [[0.6, 0.4], [1.0, 0.1], [0.2, 0.9]],
               [cov(0.04, 0.005, 0.3), cov(0.02, 0.01, -0.7), cov(0.03, 0.002, 1.2)], name='A')
    B = me.GMM([0.6, 0.4],
               [[-0.3, -0.2], [0.3, 0.3]],
               [cov(0.05, 0.01, 0.9), cov(0.01, 0.004, 0.1)], name='B')
    return me.Dataset(A, B, (0.5, 0.5))


def near_tree_points(ds, sigma, n, seed, spread=0.2):
    """Points from p_sigma (unconditional) plus a block of perturbed off-manifold points."""
    rng = np.random.default_rng(seed)
    x = me.sample_gmm(n, sigma, 'u', ds, rng)
    k = n // 4
    x[:k] += rng.normal(size=(k, 2)) * spread
    return x
