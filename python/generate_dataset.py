"""Export the ground-truth fractal tree GMM to data/gmm.json.

Usage:
    python python/generate_dataset.py            # write data/gmm.json
    python python/generate_dataset.py --check    # verify the committed file matches a fresh export

The geometry comes from python/gt_upstream.py (a NumPy port of NVlabs/edm2 gt(),
commit 4bf8162). Weights are normalized WITHIN each class; the class prior is
balanced, P(A) = P(B) = 0.5, which is a documented deviation from upstream
gt('AB') (which normalizes raw weights over both classes, giving P(A) ~ 0.477).
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gt_upstream  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(REPO_ROOT, 'data', 'gmm.json')
FORMAT = 'cfg-gmm-v1'
CLASSES = ('A', 'B')
CLASS_PRIORS = {'A': 0.5, 'B': 0.5}


def build_dataset(seed=gt_upstream.DEFAULT_SEED):
    comps = gt_upstream.gt_components(seed=seed)
    raw_sums = {c: float(comps['phi'][comps['cls'] == c].sum()) for c in CLASSES}
    classes = {}
    for c in CLASSES:
        sel = comps['cls'] == c
        phi = comps['phi'][sel]
        Sigma = comps['Sigma'][sel]
        # Symmetrize exactly (upstream construction is symmetric up to rounding).
        Sigma = 0.5 * (Sigma + Sigma.transpose(0, 2, 1))
        eig = np.linalg.eigvalsh(Sigma)  # ascending
        classes[c] = dict(
            count=int(sel.sum()),
            rawPhiSum=raw_sums[c],
            weights=(phi / phi.sum()).tolist(),
            means=comps['mu'][sel].tolist(),
            covariances=Sigma.tolist(),
            covarianceEigenvalues=eig.tolist(),
            depth=comps['depth'][sel].tolist(),
        )
    upstream_prior_A = raw_sums['A'] / (raw_sums['A'] + raw_sums['B'])
    return {
        'format': FORMAT,
        'description': ('Fractal-like 2D tree Gaussian mixture from Karras et al. (2024), '
                        'Appendix C, exported from a NumPy port of NVlabs/edm2 gt(). '
                        'Per-class mixtures p(x|c) = sum_i weights[i] N(x; means[i], covariances[i]).'),
        'provenance': {
            'repository': gt_upstream.UPSTREAM_REPO,
            'commit': gt_upstream.UPSTREAM_COMMIT,
            'file': gt_upstream.UPSTREAM_FILE,
            'function': 'gt',
            'seed': seed,
            'origin': list(gt_upstream.DEFAULT_ORIGIN),
            'scale': list(gt_upstream.DEFAULT_SCALE),
            'port': 'python/gt_upstream.py',
            'upstreamDtype': 'float32 (GaussianMixture buffers)',
            'exportDtype': 'float64',
            'componentSampling': 'exact categorical over normalized per-class weights (no lookup table)',
            'license': 'CC BY-NC-SA 4.0 (adapted from NVIDIA EDM2 toy_example.py)',
        },
        'coordinateConvention': ('Data coordinates; x to the right, y up; means and covariances in data '
                                 'units, covariance[i] = [[xx, xy], [xy, yy]]. Diffused density at noise '
                                 'variance t = sigma^2 uses covariance + t*I.'),
        'classPriors': CLASS_PRIORS,
        'upstreamCombinedPriorA': upstream_prior_A,
        'componentsPerClass': {c: classes[c]['count'] for c in CLASSES},
        'classes': classes,
    }


def validate_dataset(ds):
    """Raise AssertionError if the dataset violates the spec's data checks."""
    errors = []
    pri = ds['classPriors']
    if abs(pri['A'] + pri['B'] - 1.0) > 1e-15:
        errors.append('class priors do not sum to 1')
    for c in CLASSES:
        d = ds['classes'][c]
        w = np.asarray(d['weights'])
        mu = np.asarray(d['means'])
        S = np.asarray(d['covariances'])
        if d['count'] != 1016 or len(w) != 1016 or mu.shape != (1016, 2) or S.shape != (1016, 2, 2):
            errors.append(f'{c}: wrong component count/shape')
        if not (np.all(np.isfinite(w)) and np.all(np.isfinite(mu)) and np.all(np.isfinite(S))):
            errors.append(f'{c}: non-finite values')
        if np.any(w <= 0) or abs(w.sum() - 1.0) > 1e-12:
            errors.append(f'{c}: weights not positive / not summing to 1 (sum={w.sum()!r})')
        if np.max(np.abs(S - S.transpose(0, 2, 1))) != 0.0:
            errors.append(f'{c}: covariances not symmetric')
        eig = np.linalg.eigvalsh(S)
        if np.any(eig <= 0):
            errors.append(f'{c}: covariance not positive definite')
    if errors:
        raise AssertionError('; '.join(errors))


def _comparable(ds):
    return json.loads(json.dumps(ds))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--check', action='store_true', help='compare a fresh export with the existing file')
    args = ap.parse_args()

    ds = build_dataset()
    validate_dataset(ds)
    if args.check:
        with open(args.out) as f:
            old = json.load(f)
        if _comparable(ds) != old:
            print(f'MISMATCH: {args.out} differs from a fresh export')
            sys.exit(1)
        print(f'OK: {args.out} matches a fresh export')
        return
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(ds, f, separators=(',', ':'))
        f.write('\n')
    for c in CLASSES:
        d = ds['classes'][c]
        mu = np.asarray(d['means'])
        std = np.sqrt(np.asarray(d['covarianceEigenvalues']))
        print(f"class {c}: {d['count']} comps, raw phi sum {d['rawPhiSum']:.5f}, "
              f"x in [{mu[:, 0].min():.3f}, {mu[:, 0].max():.3f}], y in [{mu[:, 1].min():.3f}, {mu[:, 1].max():.3f}], "
              f"comp std in [{std.min():.4f}, {std.max():.4f}]")
    print(f"upstream gt('AB') prior P(A) = {ds['upstreamCombinedPriorA']:.4f}; used prior = {ds['classPriors']}")
    print(f'wrote {args.out} ({os.path.getsize(args.out)} bytes)')


if __name__ == '__main__':
    main()
