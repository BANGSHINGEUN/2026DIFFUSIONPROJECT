"""Dataset tests: line-for-line parity with pinned upstream gt(), and data/gmm.json contents."""
import ast
import json
import os
import unittest

import numpy as np

from _common import REPO_ROOT, tree  # noqa: F401  (sets sys.path)
import generate_dataset
import gt_upstream

def _read(path):
    with open(path) as f:
        return f.read()


UPSTREAM = os.path.join(REPO_ROOT, 'third_party', 'edm2', 'toy_example.py')
GMM_JSON = os.path.join(REPO_ROOT, 'data', 'gmm.json')


def load_upstream_gt():
    """Execute the *unmodified* upstream gt() source with minimal stand-ins for torch/dnnlib.

    The function body is taken verbatim from third_party/edm2/toy_example.py via the AST; only
    the module-level dependencies are stubbed: dnnlib.EasyDict (attribute dict), torch.device
    (default argument), and GaussianMixture (records its float64 inputs instead of casting).
    """
    src = _read(UPSTREAM)
    mod = ast.parse(src)
    fn = next(n for n in mod.body if isinstance(n, ast.FunctionDef) and n.name == 'gt')
    fn.decorator_list = []  # drop functools.lru_cache
    code = compile(ast.Module(body=[fn], type_ignores=[]), UPSTREAM, 'exec')

    class EasyDict(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    class Recorder:
        def __init__(self, phi, mu, Sigma):
            self.phi_raw = np.asarray(phi, dtype=np.float64)
            self.phi = self.phi_raw / np.sum(self.phi_raw)  # upstream normalization, before float32 cast
            self.mu = np.asarray(mu, dtype=np.float64)
            self.Sigma = np.asarray(Sigma, dtype=np.float64)

        def to(self, device):
            return self

    class Torch:
        @staticmethod
        def device(name):
            return name

    ns = {'np': np, 'torch': Torch, 'dnnlib': type('dnnlib', (), {'EasyDict': EasyDict}),
          'GaussianMixture': Recorder}
    exec(code, ns)
    return ns['gt']


class TestUpstreamParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gt = staticmethod(load_upstream_gt())
        cls.port = gt_upstream.gt_components()

    def test_ab_identical(self):
        up = self.gt('AB', device='cpu')
        self.assertTrue(np.array_equal(up.phi_raw, self.port['phi']))
        self.assertTrue(np.array_equal(up.mu, self.port['mu']))
        self.assertTrue(np.array_equal(up.Sigma, self.port['Sigma']))

    def test_per_class_identical(self):
        for c in 'AB':
            up = self.gt(c, device='cpu')
            sel = self.port['cls'] == c
            self.assertEqual(len(up.phi), 1016)
            self.assertTrue(np.array_equal(up.mu, self.port['mu'][sel]))
            self.assertTrue(np.array_equal(up.Sigma, self.port['Sigma'][sel]))
            # json weights equal upstream per-class normalization exactly
            w = np.asarray(json.loads(_read(GMM_JSON))['classes'][c]['weights'])
            self.assertTrue(np.array_equal(w, up.phi))

    def test_upstream_combined_prior(self):
        up = self.gt('AB', device='cpu')
        pA = up.phi_raw[:1016].sum() / up.phi_raw.sum()
        self.assertAlmostEqual(pA, 0.4770, places=4)


class TestGmmJson(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = json.loads(_read(GMM_JSON))

    def test_matches_fresh_export(self):
        fresh = json.loads(json.dumps(generate_dataset.build_dataset()))
        self.assertEqual(fresh, self.d)

    def test_validation_passes(self):
        generate_dataset.validate_dataset(self.d)

    def test_counts_priors_provenance(self):
        self.assertEqual(self.d['componentsPerClass'], {'A': 1016, 'B': 1016})
        self.assertEqual(self.d['classPriors'], {'A': 0.5, 'B': 0.5})
        self.assertEqual(self.d['provenance']['commit'], '4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc')
        self.assertEqual(self.d['provenance']['seed'], 2)

    def test_reference_facts(self):
        """Facts recorded in docs/REFERENCE_NOTES.md section 5."""
        A, B = self.d['classes']['A'], self.d['classes']['B']
        self.assertAlmostEqual(A['rawPhiSum'], 8.32551, places=5)
        self.assertAlmostEqual(B['rawPhiSum'], 9.12799, places=5)
        muA, muB = np.asarray(A['means']), np.asarray(B['means'])
        np.testing.assert_allclose([muA[:, 0].min(), muA[:, 0].max(), muA[:, 1].min(), muA[:, 1].max()],
                                   [-0.479, 1.281, -0.615, 1.450], atol=5e-4)
        np.testing.assert_allclose([muB[:, 0].min(), muB[:, 0].max(), muB[:, 1].min(), muB[:, 1].max()],
                                   [-1.354, 0.651, -1.361, 0.668], atol=5e-4)
        sA = np.sqrt(np.asarray(A['covarianceEigenvalues']))
        sB = np.sqrt(np.asarray(B['covarianceEigenvalues']))
        self.assertAlmostEqual(sA.min(), 0.0039, places=4)
        self.assertAlmostEqual(sB.min(), 0.0031, places=4)
        self.assertLess(max(sA.max(), sB.max()), 0.024)

    def test_depth_structure(self):
        for c in 'AB':
            depth = np.asarray(self.d['classes'][c]['depth'])
            counts = np.bincount(depth)
            self.assertEqual(counts.tolist(), [8 * 2 ** k for k in range(7)])  # 127 branches x 8

    def test_symmetrization_is_roundoff_only(self):
        raw = gt_upstream.gt_components()['Sigma']
        S = np.concatenate([np.asarray(self.d['classes'][c]['covariances']) for c in 'AB'])
        self.assertLessEqual(np.max(np.abs(S - raw) / np.abs(raw).max(axis=(1, 2))[:, None, None]), 1e-15)


if __name__ == '__main__':
    unittest.main()
