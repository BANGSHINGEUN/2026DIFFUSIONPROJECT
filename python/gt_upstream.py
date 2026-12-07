# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/
#
# Modified by the 2026DIFFUSIONPROJECT authors (2026).
# Adapted from gt() in toy_example.py of https://github.com/NVlabs/edm2 at
# commit 4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc (pinned, unmodified copy in
# third_party/edm2/toy_example.py).
# Changes from upstream:
#   - NumPy only: no torch, no dnnlib, no GaussianMixture wrapper.
#   - Returns the raw float64 component parameters (phi, mu, Sigma) of BOTH
#     classes plus the class label and branch depth of each component, instead
#     of a float32 GaussianMixture normalized over the selected classes.
#     Per-class normalization (and the balanced class prior) is applied by
#     python/generate_dataset.py.
#   - The branch geometry, the RNG (np.random.RandomState(seed)) and the order
#     of every RNG call are unchanged, so the numbers are identical to upstream
#     before upstream's float32 cast (checked by tests/test_dataset.py).

"""NumPy port of the ground-truth 2D tree GMM `gt()` from NVlabs/edm2."""

import numpy as np

UPSTREAM_REPO = 'https://github.com/NVlabs/edm2'
UPSTREAM_COMMIT = '4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc'
UPSTREAM_FILE = 'toy_example.py'
DEFAULT_SEED = 2
DEFAULT_ORIGIN = (0.0030, 0.0325)
DEFAULT_SCALE = (1.3136, 1.3844)


def gt_components(seed=DEFAULT_SEED, origin=DEFAULT_ORIGIN, scale=DEFAULT_SCALE):
    """Return all components of both classes, in upstream order (A first, then B).

    Returns a dict with
      cls   : (K,) array of 'A'/'B'
      depth : (K,) int branch depth (0..6)
      phi   : (K,) raw (unnormalized) float64 weights
      mu    : (K, 2) float64 means
      Sigma : (K, 2, 2) float64 covariances
    """
    origin = np.asarray(origin, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)
    rnd = np.random.RandomState(seed)
    comps = []

    # Recursive function to generate a given branch of the distribution.
    def recurse(cls, depth, pos, angle):
        if depth >= 7:
            return

        # Choose parameters for the current branch.
        dir = np.array([np.cos(angle), np.sin(angle)])
        dist = 0.292 * (0.8 ** depth) * (rnd.randn() * 0.2 + 1)
        thick = 0.2 * (0.8 ** depth) / dist
        size = scale * dist * 0.06

        # Represent the current branch as a sequence of Gaussian components.
        for t in np.linspace(0.07, 0.93, num=8):
            phi = dist * (0.5 ** depth)
            mu = (pos + dir * dist * t) * scale
            Sigma = (np.outer(dir, dir) + (np.eye(2) - np.outer(dir, dir)) * (thick ** 2)) * np.outer(size, size)
            comps.append((cls, depth, phi, mu, Sigma))

        # Generate each child branch.
        for sign in [1, -1]:
            recurse(cls=cls, depth=(depth + 1), pos=(pos + dir * dist), angle=(angle + sign * (0.7 ** depth) * (rnd.randn() * 0.2 + 1)))

    # Generate each class.
    recurse(cls='A', depth=0, pos=origin, angle=(np.pi * 0.25))
    recurse(cls='B', depth=0, pos=origin, angle=(np.pi * 1.25))

    return dict(
        cls=np.array([c[0] for c in comps]),
        depth=np.array([c[1] for c in comps], dtype=np.int64),
        phi=np.array([c[2] for c in comps], dtype=np.float64),
        mu=np.array([c[3] for c in comps], dtype=np.float64),
        Sigma=np.array([c[4] for c in comps], dtype=np.float64),
    )
