"""Engine tests: fast vs reference evaluator, derivatives vs finite differences, identities, culling."""
import math
import unittest

import numpy as np
from scipy import stats
from scipy.stats import multivariate_normal

from _common import near_tree_points, small_dataset, tree
import math_engine as me

SIGMAS = [0.01, 0.03, 0.1, 0.5, 2.0]


def length_scale(sigma, lam_min=1e-5):
    return math.sqrt(lam_min + sigma * sigma)


class TestFastVsReference(unittest.TestCase):
    def test_tree_all_sigmas(self):
        ds = tree()
        for sigma in [5.0, 1.0, 0.1, 0.03, 0.01, 0.002, 0.0]:
            x = near_tree_points(ds, sigma, 1024, seed=1)
            t = sigma * sigma
            for c in 'AB':
                ref = me.mixture_eval_reference(x, t, ds.gmm(c), want_D=True)
                for cull in (False, True):
                    f = me.mixture_eval(x, t, ds.gmm(c), want_D=True, cull=cull)
                    ell = length_scale(sigma)
                    with self.subTest(sigma=sigma, c=c, cull=cull):
                        self.assertLess(np.max(np.abs(f['logp'] - ref['logp'])), 1e-10)
                        es = np.linalg.norm(f['s'] - ref['s'], axis=1) / (np.linalg.norm(ref['s'], axis=1) + 1 / ell)
                        self.assertLess(es.max(), 1e-10)
                        eD = np.abs(f['D'] - ref['D']) / (np.abs(ref['D']) + 1 / ell ** 2)
                        self.assertLess(eD.max(), 1e-10)

    def test_small_fixture_vs_scipy(self):
        """Independent check of log p against scipy.stats.multivariate_normal."""
        ds = small_dataset()
        rng = np.random.default_rng(3)
        x = rng.uniform(-2, 2, size=(500, 2))
        for t in [0.0, 0.01, 0.3]:
            for c in 'AB':
                g = ds.gmm(c)
                pdf = sum(w * multivariate_normal(m, S + t * np.eye(2)).pdf(x) for w, m, S in zip(g.w, g.mu, g.S))
                f = me.mixture_eval(x, t, g)
                np.testing.assert_allclose(f['logp'], np.log(pdf), rtol=0, atol=1e-11)


class TestDerivatives(unittest.TestCase):
    """Analytic score / D / Laplacian against central finite differences on the full tree."""

    @classmethod
    def setUpClass(cls):
        cls.ds = tree()

    def _logp(self, x, t, c):
        return me.mixture_eval(x, t, self.ds.gmm(c), want_score=False)['logp']

    def test_score_vs_fd(self):
        for sigma in SIGMAS:
            t, ell = sigma ** 2, length_scale(sigma)
            x = near_tree_points(self.ds, sigma, 300, seed=11)
            h = 1e-4 * ell
            for c in 'AB':
                s = me.mixture_eval(x, t, self.ds.gmm(c))['s']
                fd = np.stack([(self._logp(x + h * e, t, c) - self._logp(x - h * e, t, c)) / (2 * h)
                               for e in np.eye(2)], axis=1)
                err = np.linalg.norm(fd - s, axis=1) / (np.linalg.norm(s, axis=1) + 1 / ell)
                with self.subTest(sigma=sigma, c=c):
                    self.assertLess(err.max(), 1e-6)

    def test_half_D_vs_time_fd(self):
        for sigma in SIGMAS:
            t, ell = sigma ** 2, length_scale(sigma)
            x = near_tree_points(self.ds, sigma, 300, seed=12)
            eps = 1e-4 * t
            for c in 'AB':
                D = me.mixture_eval(x, t, self.ds.gmm(c), want_D=True)['D']
                fd = (self._logp(x, t + eps, c) - self._logp(x, t - eps, c)) / (2 * eps)
                err = np.abs(fd - 0.5 * D) / (0.5 * np.abs(D) + 1 / ell ** 2)
                with self.subTest(sigma=sigma, c=c):
                    self.assertLess(err.max(), 1e-6)

    def _lap_grad(self, x, t, c, h):
        """Richardson-extrapolated 5-point Laplacian and central gradient (h and h/2): O(h^4) truncation.

        log p has sharp responsibility transitions far from the data (|log p| ~ 1e3), so a plain O(h^2)
        stencil cannot satisfy a tight tolerance with any single h; extrapolation removes the h^2 term.
        """
        def raw(hh):
            l0 = self._logp(x, t, c)
            lap = (sum(self._logp(x + hh * e, t, c) + self._logp(x - hh * e, t, c) for e in np.eye(2)) - 4 * l0) / hh ** 2
            g = np.stack([(self._logp(x + hh * e, t, c) - self._logp(x - hh * e, t, c)) / (2 * hh) for e in np.eye(2)], 1)
            return lap, g
        l1, g1 = raw(h)
        l2, g2 = raw(h / 2)
        return (4 * l2 - l1) / 3, (4 * g2 - g1) / 3

    def test_laplacian_vs_stencil(self):
        for sigma in SIGMAS:
            t, ell = sigma ** 2, length_scale(sigma)
            x = near_tree_points(self.ds, sigma, 300, seed=13)
            for c in 'AB':
                f = me.mixture_eval(x, t, self.ds.gmm(c), want_D=True)
                lap = f['D'] - np.sum(f['s'] ** 2, axis=1)
                st, _ = self._lap_grad(x, t, c, 2e-3 * ell)
                err = np.abs(st - lap) / (np.abs(lap) + 1 / ell ** 2)
                with self.subTest(sigma=sigma, c=c):
                    self.assertLess(err.max(), 1e-5)

    def test_heat_equation_log_form(self):
        """d/dt log p = (Laplacian log p + |grad log p|^2) / 2, using independent FDs for both sides."""
        for sigma in [0.03, 0.3]:
            t, ell = sigma ** 2, length_scale(sigma)
            x = near_tree_points(self.ds, sigma, 200, seed=14)
            eps = 1e-4 * t
            for c in 'AB':
                lhs = (self._logp(x, t + eps, c) - self._logp(x, t - eps, c)) / (2 * eps)
                lap, g = self._lap_grad(x, t, c, 2e-3 * ell)
                rhs = 0.5 * (lap + np.sum(g ** 2, axis=1))
                with self.subTest(sigma=sigma, c=c):
                    self.assertLess(np.max(np.abs(lhs - rhs) / (np.abs(lhs) + 1 / ell ** 2)), 1e-5)


class TestGuidanceIdentities(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = tree()

    def test_bayes_identity_and_stable_form(self):
        """G_c (stable form) = s_c - s_u = grad log P(c|x) (finite differences)."""
        for sigma in SIGMAS:
            t, ell = sigma ** 2, length_scale(sigma)
            x = near_tree_points(self.ds, sigma, 300, seed=21)
            f = me.class_fields(x, t, self.ds)
            su = me.unconditional_from_classes(f, self.ds)['s']
            h = 1e-4 * ell
            for c in 'AB':
                G = me.guidance_from_fields(f, self.ds, c)
                diff = f['s' + c] - su
                scale = np.linalg.norm(f['sA'], axis=1) + np.linalg.norm(f['sB'], axis=1) + 1 / ell
                lp = lambda y: me.log_posterior(me.class_fields(y, t, self.ds), self.ds, c)
                fd = np.stack([(lp(x + h * e) - lp(x - h * e)) / (2 * h) for e in np.eye(2)], axis=1)
                with self.subTest(sigma=sigma, c=c):
                    self.assertLess(np.max(np.linalg.norm(G - diff, axis=1) / scale), 1e-13)
                    self.assertLess(np.max(np.linalg.norm(G - fd, axis=1) / scale), 1e-6)

    def test_cfg_convention(self):
        sigma = 0.05
        x = near_tree_points(self.ds, sigma, 400, seed=22)
        f = me.class_fields(x, sigma ** 2, self.ds)
        su = me.unconditional_from_classes(f, self.ds)['s']
        scale = np.linalg.norm(f['sA'], axis=1) + np.linalg.norm(f['sB'], axis=1) + 1
        for c in 'AB':
            G = me.guidance_from_fields(f, self.ds, c)
            self.assertTrue(np.array_equal(me.cfg_from_fields(f, self.ds, c, 1.0), f['s' + c]))
            self.assertLess(np.max(np.linalg.norm(me.cfg_from_fields(f, self.ds, c, 0.0) - su, axis=1) / scale), 1e-13)
            for w in [2.0, 4.0, 8.0]:
                cfg = me.cfg_from_fields(f, self.ds, c, w)
                resid = np.linalg.norm(cfg - (su + w * G), axis=1) / scale
                self.assertLess(resid.max(), 1e-13)

    def test_spec_api_consistency(self):
        sigma, w, c = 0.1, 4.0, 'A'
        x = near_tree_points(self.ds, sigma, 200, seed=23)
        f = me.class_fields(x, sigma ** 2, self.ds)
        np.testing.assert_array_equal(me.cfg_score(x, sigma, w, c, self.ds), me.cfg_from_fields(f, self.ds, c, w))
        np.testing.assert_array_equal(me.guidance_vector(x, sigma, c, self.ds), me.guidance_from_fields(f, self.ds, c))
        np.testing.assert_allclose(me.class_posterior(x, sigma, 'A', self.ds) + me.class_posterior(x, sigma, 'B', self.ds),
                                   1.0, atol=1e-15)
        # score-free path uses a different matrix product, so equality is up to round-off
        np.testing.assert_allclose(me.log_density(x, sigma, 'A', self.ds), f['logpA'], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(me.score(x, sigma, 'B', self.ds), f['sB'])


class TestUnconditionalAndCulling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = tree()

    def test_posterior_pu_vs_direct_mixture(self):
        for sigma in [0.0, 0.01, 0.1, 1.0, 5.0]:
            t, ell = sigma ** 2, length_scale(sigma)
            x = near_tree_points(self.ds, sigma, 600, seed=31)
            u = me.unconditional_from_classes(me.class_fields(x, t, self.ds, want_D=True), self.ds)
            d = me.mixture_eval(x, t, self.ds.U, want_D=True)
            with self.subTest(sigma=sigma):
                self.assertLess(np.max(np.abs(u['logp'] - d['logp'])), 1e-10)
                self.assertLess(np.max(np.linalg.norm(u['s'] - d['s'], axis=1) / (np.linalg.norm(d['s'], axis=1) + 1 / ell)), 1e-10)
                self.assertLess(np.max(np.abs(u['D'] - d['D']) / (np.abs(d['D']) + 1 / ell ** 2)), 1e-10)

    def test_culling_on_vs_off_fine_grid(self):
        """Fine grids over a branch region at low noise: culling must drop work but not change results."""
        g1 = np.linspace(0.2, 0.8, 160)
        X, Y = np.meshgrid(g1, g1 + 0.3)
        x = np.stack([X.ravel(), Y.ravel()], axis=1)
        for sigma in [0.0, 0.002, 0.01, 0.03]:
            t, ell = sigma ** 2, length_scale(sigma)
            for c in 'AB':
                st = {}
                on = me.mixture_eval(x, t, self.ds.gmm(c), want_D=True, cull=True, stats=st)
                off = me.mixture_eval(x, t, self.ds.gmm(c), want_D=True, cull=False)
                with self.subTest(sigma=sigma, c=c):
                    self.assertLess(st['pairs'], 0.5 * st['pairs_full'])
                    self.assertLess(np.max(np.abs(on['logp'] - off['logp'])), 1e-11)
                    self.assertLess(np.max(np.linalg.norm(on['s'] - off['s'], axis=1) / (np.linalg.norm(off['s'], axis=1) + 1 / ell)), 1e-11)
                    self.assertLess(np.max(np.abs(on['D'] - off['D']) / (np.abs(off['D']) + 1 / ell ** 2)), 1e-11)


class TestNormalizationAndSampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = tree()

    def test_density_integrates_to_one(self):
        """Midpoint quadrature of p_sigma(x|c) and p_u over a box covering the tails."""
        for sigma, h in [(0.02, 0.01), (0.1, 0.04), (1.0, 0.25)]:
            half = 1.5 + 8 * sigma
            g1 = np.arange(-half + h / 2, half, h)
            X, Y = np.meshgrid(g1, g1)
            x = np.stack([X.ravel(), Y.ravel()], axis=1)
            f = me.class_fields(x, sigma ** 2, self.ds)
            lu = me.unconditional_from_classes(f, self.ds)['logp']
            for name, lp in [('A', f['logpA']), ('B', f['logpB']), ('u', lu)]:
                mass = np.exp(lp).sum() * h * h
                with self.subTest(sigma=sigma, cls=name):
                    self.assertAlmostEqual(mass, 1.0, delta=1e-8)

    def test_sample_moments(self):
        rng = np.random.default_rng(41)
        n = 200_000
        for c in 'AB':
            g = self.ds.gmm(c)
            for sigma in [0.0, 0.1]:
                x = me.sample_gmm(n, sigma, c, self.ds, rng)
                C = g.covariance(sigma ** 2)
                se = np.sqrt(np.diag(C) / n)
                with self.subTest(c=c, sigma=sigma):
                    self.assertTrue(np.all(np.abs(x.mean(0) - g.mean()) < 5 * se))
                    np.testing.assert_allclose(np.cov(x.T), C, rtol=0.02, atol=1e-4)

    def test_sample_marginal_ks(self):
        """Exact 1D marginal CDF (mixture of normals) vs samples, for both axes and for 'u'."""
        rng = np.random.default_rng(42)
        for cls in ['A', 'B', 'u']:
            for sigma in [0.0, 0.05]:
                x = me.sample_gmm(20_000, sigma, cls, self.ds, rng)
                g = self.ds.gmm(cls)
                for k, var in [(0, g.sxx), (1, g.syy)]:
                    sd = np.sqrt(var + sigma ** 2)
                    cdf = lambda z: np.sum(g.w * stats.norm.cdf((np.asarray(z)[:, None] - g.mu[:, k]) / sd), axis=1)
                    p = stats.kstest(x[:, k], cdf).pvalue
                    with self.subTest(cls=cls, sigma=sigma, axis=k):
                        self.assertGreater(p, 1e-3)

    def test_sampler_seed_determinism(self):
        a = me.sample_gmm(1000, 0.3, 'u', self.ds, 7)
        b = me.sample_gmm(1000, 0.3, 'u', self.ds, 7)
        np.testing.assert_array_equal(a, b)


if __name__ == '__main__':
    unittest.main()
