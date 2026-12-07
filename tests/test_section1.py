"""Section 1 data tests: manifest integrity, stored states = actual solver states, contours."""
import json
import os
import unittest

import numpy as np

from _common import REPO_ROOT, tree
import math_engine as me
import precompute as pc
import sampler

MANIFEST = os.path.join(REPO_ROOT, 'data', 'manifest.json')


def load(rel):
    with open(os.path.join(REPO_ROOT, rel)) as f:
        return json.load(f)


def states(c, w):
    return np.fromfile(os.path.join(REPO_ROOT, 'data', 'section1', f'{c}_w{w}.f32'), dtype='<f4').reshape(129, 1024, 2)


class TestManifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load('data/manifest.json')

    def test_files_and_hashes(self):
        s1 = self.m['section1']
        self.assertEqual((s1['nStates'], s1['nParticles']), (129, 1024))
        for c in pc.CLASSES:
            for w in pc.PRESETS:
                e = s1['files'][c][str(w)]
                path = os.path.join(REPO_ROOT, e['bin'])
                self.assertEqual(os.path.getsize(path), 129 * 1024 * 2 * 4)
                self.assertEqual(pc.sha256(path), e['sha256'])
                meta = load(e['meta'])
                self.assertEqual(meta['sha256'], e['sha256'])
                self.assertEqual((meta['cls'], meta['w']), (c, w))
                # meta records the exact levels used. edm_schedule() calls pow, which can differ by
                # 1 ulp across platforms (np.power vs libm pow already disagree in 5 of 128 levels
                # on the exporting machine), so allow a few ulp here.
                np.testing.assert_allclose(meta['sigmas'], sampler.edm_schedule(), rtol=1e-15, atol=0)
                self.assertEqual(len(meta['meanPosterior']), 129)

    def test_relative_urls(self):
        text = json.dumps(self.m)
        self.assertNotIn('http://', text)
        self.assertNotIn('https://', text)
        for c in pc.CLASSES:
            for w in pc.PRESETS:
                self.assertFalse(self.m['section1']['files'][c][str(w)]['bin'].startswith('/'))

    def test_subsets(self):
        s1 = self.m['section1']
        trails, arrows = pc.subsets()
        self.assertEqual(s1['trailIds'], trails)
        self.assertEqual(s1['arrowIds'], arrows)
        self.assertEqual((len(trails), len(arrows)), (150, 24))
        self.assertTrue(set(arrows) <= set(trails))


class TestStoredStates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = tree()

    def test_common_initialization(self):
        for c in pc.CLASSES:
            x0 = pc.sec1_initial(c, self.ds).astype('<f4')
            for w in pc.PRESETS:
                np.testing.assert_array_equal(states(c, w)[0], x0)

    def test_states_are_solver_states(self):
        """Re-integrate a 32-particle subset; stored Float32 states equal float64 solver states to 1 ulp."""
        sig = sampler.edm_schedule()
        ids = np.arange(0, 1024, 32)
        for c, w in [('A', 4), ('B', 8), ('A', 0), ('B', 1)]:
            st = states(c, w)[:, ids].astype(np.float64)
            x0 = pc.sec1_initial(c, self.ds)[ids]
            re, _ = sampler.run_cfg(x0, c, float(w), sigmas=sig, ds=self.ds, chunk=pc.TRAJ_CHUNK)
            tol = 1.2e-7 * np.abs(re) + 1e-9
            with self.subTest(c=c, w=w):
                self.assertTrue(np.all(np.abs(re - st) <= tol), f'max excess {np.max(np.abs(re - st) - tol):.3e}')

    def test_w1_is_conditional_and_presets_differ(self):
        for c in pc.CLASSES:
            s1, s4 = states(c, 1), states(c, 4)
            self.assertGreater(np.max(np.abs(s1[-1] - s4[-1])), 0.01)

    def test_mean_posterior(self):
        for c, w in [('A', 1), ('B', 4)]:
            meta = load(f'data/section1/{c}_w{w}.json')
            st = states(c, w).astype(np.float64)
            for k in [0, 64, 120]:
                s = meta['sigmas'][k]
                f = me.class_fields(st[k], s * s, self.ds)
                mp = float(np.mean(np.exp(me.log_posterior(f, self.ds, c))))
                with self.subTest(c=c, w=w, k=k):
                    self.assertAlmostEqual(mp, meta['meanPosterior'][k], delta=1e-5)


class TestContours(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ct = load('data/contours.json')
        cls.ds = tree()

    def test_recorded_mass_and_convergence(self):
        for c in pc.CLASSES:
            d = self.ct['classes'][c]
            self.assertAlmostEqual(d['massInside'], 0.99, delta=1e-4)
            self.assertGreater(d['capturedMass'], 1 - 1e-9)
            self.assertLess(d['coarseCheck']['relativeLevelDifference'], 0.01)
            self.assertLessEqual(d['simplification']['tolerance'], 0.5 * self.ct['grid']['h'] + 1e-15)
            self.assertGreaterEqual(d['nLoops'], 1)

    def test_level_independently(self):
        """Mass of {p_0(x|c) >= level} on an independent, offset coarser grid is 0.99 within quadrature error."""
        h = 0.004
        gx = np.arange(-1.55 + 0.37 * h, 1.50, h)
        gy = np.arange(-1.55 + 0.61 * h, 1.65, h)
        X, Y = np.meshgrid(gx, gy)
        x = np.stack([X.ravel(), Y.ravel()], axis=1)
        for c in pc.CLASSES:
            lp = me.mixture_eval(x, 0.0, self.ds.gmm(c), want_score=False)['logp']
            level = self.ct['classes'][c]['logLevel']
            inside = float(np.exp(lp[lp >= level]).sum() * h * h)
            total = float(np.exp(lp).sum() * h * h)
            with self.subTest(c=c):
                self.assertAlmostEqual(total, 1.0, delta=1e-3)
                self.assertAlmostEqual(inside, 0.99, delta=3e-3)


if __name__ == '__main__':
    unittest.main()
