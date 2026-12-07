"""Sampler tests: EDM schedule, Heun vs closed-form PF-ODE flow, parallel determinism, tilted rejection init."""
import unittest

import numpy as np
from scipy import stats

from _common import rot, small_dataset, tree
import math_engine as me
import sampler


class TestSchedule(unittest.TestCase):
    def test_edm_schedule(self):
        s = sampler.edm_schedule()
        self.assertEqual(len(s), 129)
        self.assertEqual(s[0], 5.0)
        self.assertEqual(s[127], 0.002)
        self.assertEqual(s[128], 0.0)
        self.assertTrue(np.all(np.diff(s) < 0))
        i = np.arange(128)
        ref = (5 ** (1 / 7) + i / 127 * (0.002 ** (1 / 7) - 5 ** (1 / 7))) ** 7
        np.testing.assert_allclose(s[:-1], ref, rtol=1e-14)


class TestHeunClosedForm(unittest.TestCase):
    """Single anisotropic Gaussian N(mu, Sigma): x_sigma = mu + Q diag(sqrt((l+s^2)/(l+T^2))) Q^T (x_T - mu)."""

    def setUp(self):
        self.mu = np.array([0.3, -0.2])
        self.Q = rot(0.6)
        self.lam = np.array([0.003 ** 2, 0.05 ** 2])  # includes the tree's smallest component scale
        self.g = me.GMM([1.0], [self.mu], [self.Q @ np.diag(self.lam) @ self.Q.T])
        rng = np.random.default_rng(5)
        self.xT = self.mu + rng.normal(size=(200, 2)) * 5.0

    def exact(self, sigma, T=5.0):
        f = np.sqrt((self.lam + sigma ** 2) / (self.lam + T ** 2))
        return self.mu + ((self.xT - self.mu) @ self.Q) * f @ self.Q.T

    def integrate(self, n):
        sig = sampler.edm_schedule(n)
        fn = lambda x, s: me.mixture_eval(x, s * s, self.g)['s']
        return sig, sampler.heun_integrate(self.xT, sig, fn)

    def test_heun_states_match_closed_form(self):
        sig, states = self.integrate(128)
        errs = []
        for k in range(len(sig) - 1):  # all nonzero noise levels
            scale = np.sqrt(self.lam.max() + sig[k] ** 2)
            errs.append(np.max(np.linalg.norm(states[k] - self.exact(sig[k]), axis=1)) / scale)
        # Measured: max relative error 1.58e-3 at sigma_min along the 0.003-sd axis for N = 128
        # (3.9e-4 at N = 256, 9.7e-5 at N = 512: clean O(N^-2)).
        self.assertLess(max(errs), 2e-3)

    def test_second_order_convergence(self):
        e = {}
        for n in (32, 64, 128):
            sig, states = self.integrate(n)
            e[n] = np.max(np.linalg.norm(states[-2] - self.exact(sig[-2]), axis=1))  # state at sigma_min
        self.assertGreater(e[32] / e[64], 3.0)
        self.assertGreater(e[64] / e[128], 3.0)

    def test_final_euler_step(self):
        """Last step is Euler to sigma = 0: x0 = mu + Q diag(l / (l + s_min^2)) Q^T (x_min - mu)."""
        sig, states = self.integrate(128)
        smin = sig[-2]
        f = self.lam / (self.lam + smin ** 2)
        expect = self.mu + ((states[-2] - self.mu) @ self.Q) * f @ self.Q.T
        np.testing.assert_allclose(states[-1], expect, rtol=0, atol=1e-12)
        # its deviation from the exact flow at sigma = 0 is the known O(s_min^2 / l) Euler error
        dev = np.max(np.linalg.norm(states[-1] - self.exact(0.0), axis=1))
        self.assertLess(dev, 0.2 * np.sqrt(self.lam[0] + smin ** 2) * 4)


class TestParallel(unittest.TestCase):
    def test_workers_agree_with_serial(self):
        ds = tree()
        x0 = me.sample_gmm(600, sampler.SIGMA_MAX, 'A', ds, 3)
        sig = sampler.edm_schedule(32)
        a, pa = sampler.run_cfg(x0, 'A', 4.0, sigmas=sig, ds=ds, workers=1)
        b, pb = sampler.run_cfg(x0, 'A', 4.0, sigmas=sig, workers=3, chunk_particles=200)
        self.assertEqual(a.shape, (33, 600, 2))
        self.assertLess(np.max(np.abs(a - b)), 1e-9)
        np.testing.assert_array_equal(a[0], x0)

    def test_w1_is_conditional_flow(self):
        ds = tree()
        x0 = me.sample_gmm(200, sampler.SIGMA_MAX, 'B', ds, 4)
        sig = sampler.edm_schedule(16)
        a, _ = sampler.run_cfg(x0, 'B', 1.0, sigmas=sig, ds=ds)
        b = sampler.heun_integrate(x0, sig, lambda x, s: me.score(x, s, 'B', ds))
        self.assertLess(np.max(np.abs(a - b)), 1e-12)


def grid_tilt(ds, c, w, sigma, half, h):
    """Normalized tilt density on a midpoint grid (for the KS reference)."""
    g1 = np.arange(-half + h / 2, half, h)
    X, Y = np.meshgrid(g1, g1)
    x = np.stack([X.ravel(), Y.ravel()], axis=1)
    f = me.class_fields(x, sigma ** 2, ds)
    lu = me.unconditional_from_classes(f, ds)['logp']
    lt = w * f['logp' + c] + (1 - w) * lu
    m = lt.max()
    dens = np.exp(lt - m).reshape(X.shape)
    Z = dens.sum() * h * h
    return g1, dens / Z, f, lu, (m + np.log(Z))


def ks_marginals(test, x, g1, dens, h):
    for axis in (0, 1):
        marg = dens.sum(axis=axis) * h  # dens is [y, x]: sum over the other coordinate
        edges = np.concatenate([[g1[0] - h / 2], g1 + h / 2])
        cdf_e = np.concatenate([[0.0], np.cumsum(marg) * h])
        cdf = lambda z: np.interp(z, edges, cdf_e)
        p = stats.kstest(x[:, axis], cdf).pvalue
        with test.subTest(axis=axis):
            test.assertGreater(p, 1e-3)


class TestTiltedRejection(unittest.TestCase):
    def check(self, ds, c, w, sigma, half, h, n, seed):
        x, info = sampler.sample_tilted(n, c, w, sigma, ds, seed)
        self.assertEqual(x.shape, (n, 2))
        g1, dens, f, lu, logZ = grid_tilt(ds, c, w, sigma, half, h)
        ks_marginals(self, x, g1, dens, h)
        # acceptance rate vs quadrature: E_proposal[P(c|x)^e]
        lpost = me.log_posterior(f, ds, c)
        if w >= 1:
            lprop, e = f['logp' + c], w - 1
        else:
            lprop, e = lu, w
        expect = np.sum(np.exp(lprop + e * lpost)) * h * h
        sd = np.sqrt(expect * (1 - expect) / info['proposals'])
        self.assertLess(abs(info['acceptance'] - expect), 5 * sd + 1e-12)
        return info

    def test_small_fixture_w4(self):
        self.check(small_dataset(), 'A', 4.0, 0.3, 3.0, 0.01, 20_000, 1)

    def test_small_fixture_w_half(self):
        self.check(small_dataset(), 'B', 0.5, 0.3, 3.0, 0.01, 20_000, 2)

    def test_tree_sigma_max_w4(self):
        info = self.check(tree(), 'A', 4.0, sampler.SIGMA_MAX, 30.0, 0.2, 20_000, 3)
        self.assertGreater(info['acceptance'], 0.05)

    def test_w0_w1_are_direct(self):
        ds = small_dataset()
        x, info = sampler.sample_tilted(100, 'A', 1.0, 0.3, ds, 9)
        np.testing.assert_array_equal(x, me.sample_gmm(100, 0.3, 'A', ds, 9))
        self.assertEqual(info['acceptance'], 1.0)
        x, info = sampler.sample_tilted(100, 'A', 0.0, 0.3, ds, 9)
        np.testing.assert_array_equal(x, me.sample_gmm(100, 0.3, 'u', ds, 9))


if __name__ == '__main__':
    unittest.main()
