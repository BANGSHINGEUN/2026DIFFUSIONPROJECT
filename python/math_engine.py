"""Exact analytical GMM engine (float64) for the CFG visual essay.

Conventions
-----------
* Heat diffusion: p_t(x|c) = sum_i pi_i N(x; mu_i, Sigma_i + t I), with t = sigma^2
  the noise VARIANCE. Core routines take `t`; the spec-level API takes `sigma`.
* Unconditional density p_u = P(A) p_A + P(B) p_B (balanced prior 0.5/0.5).
* Guidance G_c = s_c - s_u = grad log P(c|x) = P(cbar|x) (s_c - s_cbar).
* CFG score s_CFG = s_c + (w - 1) G_c   (w = 0 unconditional, w = 1 conditional).

Core evaluator
--------------
`mixture_eval(x, t, gmm)` returns log p, the score s = sum_i r_i v_i with
v_i = C_i^{-1}(mu_i - x), and optionally D = sum_i r_i (|v_i|^2 - tr C_i^{-1}),
where C_i = Sigma_i + t I and r_i are the responsibilities. Then
d/dt log p = D/2 and Laplacian(log p) = D - |s|^2.

Points are processed in spatially sorted chunks. Within a chunk all quadratic
forms are expanded around the chunk centre, so the (point, component) work is
two small matrix products plus one exp. Components are culled per chunk with a
rigorous bound (see `_cull`): a dropped component has
pi_i N_i(x) / p(x) < exp(-margin) for every x in the chunk's bounding box.

`mixture_eval_reference` is a deliberately simple, unculled, difference-form
implementation used only to validate the fast path.
"""

import json
import math
import os

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_GMM_PATH = os.path.join(REPO_ROOT, 'data', 'gmm.json')
LOG_2PI = math.log(2.0 * math.pi)
DEFAULT_CHUNK = 256
DEFAULT_MARGIN = 50.0


# ---------------------------------------------------------------------------
# Mixture containers

class GMM:
    """A 2D Gaussian mixture with weights summing to 1."""

    def __init__(self, weights, means, covs, name=''):
        self.w = np.ascontiguousarray(weights, dtype=np.float64)
        self.mu = np.ascontiguousarray(means, dtype=np.float64)
        self.S = np.ascontiguousarray(covs, dtype=np.float64)
        self.name = name
        K = len(self.w)
        assert self.mu.shape == (K, 2) and self.S.shape == (K, 2, 2)
        self.K = K
        self.logw = np.log(self.w)
        self.sxx = self.S[:, 0, 0].copy()
        self.sxy = self.S[:, 0, 1].copy()
        self.syy = self.S[:, 1, 1].copy()
        eig = np.linalg.eigvalsh(self.S)
        self.lam_min = eig[:, 0].copy()
        self.lam_max = eig[:, 1].copy()
        self._cdf = None

    def params(self, t):
        """Per-component quantities for C = Sigma + t I (all shape (K,))."""
        a = self.sxx + t
        b = self.sxy
        c = self.syy + t
        det = a * c - b * b
        ia, ib, ic = c / det, -b / det, a / det
        return dict(
            ia=ia, ib=ib, ic=ic,
            lc=self.logw - LOG_2PI - 0.5 * np.log(det),
            tr=ia + ic,
            # P = C^{-2} for |v|^2
            p11=ia * ia + ib * ib, p12=ib * (ia + ic), p22=ib * ib + ic * ic,
            lmin=self.lam_min + t, lmax=self.lam_max + t,
            a=a, b=b, c=c,
        )

    def mean(self):
        return self.w @ self.mu

    def covariance(self, t=0.0):
        m = self.mean()
        d = self.mu - m
        return np.einsum('k,kij->ij', self.w, self.S) + np.einsum('k,ki,kj->ij', self.w, d, d) + t * np.eye(2)


class Dataset:
    """Class-conditional mixtures A, B with class priors, plus the direct 2032-component p_u."""

    def __init__(self, A, B, priors=(0.5, 0.5), meta=None):
        self.A, self.B = A, B
        self.prior = {'A': float(priors[0]), 'B': float(priors[1])}
        self.log_prior = {k: math.log(v) for k, v in self.prior.items()}
        self.meta = meta or {}
        self.U = GMM(np.concatenate([self.prior['A'] * A.w, self.prior['B'] * B.w]),
                     np.concatenate([A.mu, B.mu]), np.concatenate([A.S, B.S]), name='u_direct')

    def gmm(self, cls):
        return {'A': self.A, 'B': self.B, 'u': self.U}[cls]


def load_dataset(path=DEFAULT_GMM_PATH):
    with open(path) as f:
        d = json.load(f)
    mk = lambda c: GMM(d['classes'][c]['weights'], d['classes'][c]['means'], d['classes'][c]['covariances'], name=c)
    pri = d['classPriors']
    return Dataset(mk('A'), mk('B'), (pri['A'], pri['B']), meta=d)


def other(c):
    return {'A': 'B', 'B': 'A'}[c]


# ---------------------------------------------------------------------------
# Spatial chunking and culling

def spatial_chunks(x, chunk=DEFAULT_CHUNK):
    """Split point indices into spatially compact chunks of at most `chunk` points (strip tiling)."""
    n = len(x)
    if n <= chunk:
        return [np.arange(n)]
    n_chunks = -(-n // chunk)
    n_strips = int(math.ceil(math.sqrt(n_chunks)))
    order_x = np.argsort(x[:, 0], kind='stable')
    out = []
    for strip in np.array_split(order_x, n_strips):
        oy = strip[np.argsort(x[strip, 1], kind='stable')]
        out.extend(np.array_split(oy, -(-len(oy) // chunk)))
    return out


def _cull(P, mu, lo, hi, margin):
    """Indices of components that may contribute more than exp(-margin) relative mass on the box [lo, hi].

    For x in the box: log(pi_i N_i(x)) <= U_i = lc_i - d_min^2 / (2 lmax_i) and
    >= L_i = lc_i - d_max^2 / (2 lmin_i). L* = max_j L_j <= log p(x) on the box,
    so dropping every i with U_i < L* - margin keeps pi_i N_i / p < e^{-margin}.
    """
    dxmin = np.maximum(np.maximum(lo[0] - mu[:, 0], mu[:, 0] - hi[0]), 0.0)
    dymin = np.maximum(np.maximum(lo[1] - mu[:, 1], mu[:, 1] - hi[1]), 0.0)
    dxmax = np.maximum(np.abs(mu[:, 0] - lo[0]), np.abs(mu[:, 0] - hi[0]))
    dymax = np.maximum(np.abs(mu[:, 1] - lo[1]), np.abs(mu[:, 1] - hi[1]))
    U = P['lc'] - 0.5 * (dxmin * dxmin + dymin * dymin) / P['lmax']
    L = P['lc'] - 0.5 * (dxmax * dxmax + dymax * dymax) / P['lmin']
    return np.flatnonzero(U >= L.max() - margin)


# ---------------------------------------------------------------------------
# Core evaluator

def _eval_chunk(y, m, P, keep, want_score, want_D):
    """Evaluate one chunk. y: points relative to the chunk centre, m: means relative to it."""
    if keep is not None:
        P = {k: v[keep] for k, v in P.items()}
        m = m[keep]
    ia, ib, ic = P['ia'], P['ib'], P['ic']
    mx, my = m[:, 0], m[:, 1]
    Amx = ia * mx + ib * my
    Amy = ib * mx + ic * my
    mAm = mx * Amx + my * Amy
    yx, yy = y[:, 0], y[:, 1]
    # log(pi_i N_i) = lc - q/2,  q = mAm - 2 y.Am + y^T A y
    F = np.stack([np.ones_like(yx), yx, yy, yx * yx, yx * yy, yy * yy], axis=1)
    coef = np.stack([P['lc'] - 0.5 * mAm, Amx, Amy, -0.5 * ia, -ib, -0.5 * ic], axis=0)
    L = F @ coef
    lmax = L.max(axis=1)
    L -= lmax[:, None]
    np.exp(L, out=L)
    cols = [np.ones_like(ia)]
    if want_score:
        cols += [Amx, Amy, ia, ib, ic]
    if want_D:
        p11, p12, p22 = P['p11'], P['p12'], P['p22']
        Pmx = p11 * mx + p12 * my
        Pmy = p12 * mx + p22 * my
        cols += [mx * Pmx + my * Pmy - P['tr'], Pmx, Pmy, p11, p12, p22]
    g = L @ np.stack(cols, axis=1)
    Z = g[:, 0]
    out = {'logp': lmax + np.log(Z)}
    k = 1
    if want_score:
        g1, g2, g3, g4, g5 = (g[:, k + j] for j in range(5))
        out['s'] = np.stack([(g1 - g3 * yx - g4 * yy) / Z, (g2 - g4 * yx - g5 * yy) / Z], axis=1)
        k += 5
    if want_D:
        h0, h1, h2, h3, h4, h5 = (g[:, k + j] for j in range(6))
        out['D'] = (h0 - 2.0 * (yx * h1 + yy * h2) + h3 * yx * yx + 2.0 * h4 * yx * yy + h5 * yy * yy) / Z
    return out


def mixture_eval(x, t, gmm, want_score=True, want_D=False, cull=True, margin=DEFAULT_MARGIN,
                 chunk=DEFAULT_CHUNK, chunks=None, stats=None):
    """Exact log p_t, score and D for mixture `gmm` at points x (N, 2), noise variance t.

    Returns dict with 'logp' (N,), 's' (N, 2) if want_score, 'D' (N,) if want_D.
    `stats`, if a dict, accumulates 'pairs' (evaluated point-component pairs) and 'pairs_full'.
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1, 2)
    N = len(x)
    P = gmm.params(t)
    logp = np.empty(N)
    s = np.empty((N, 2)) if want_score else None
    D = np.empty(N) if want_D else None
    if chunks is None:
        chunks = spatial_chunks(x, chunk)
    pairs = 0
    for idx in chunks:
        if len(idx) == 0:
            continue
        xc = x[idx]
        lo, hi = xc.min(axis=0), xc.max(axis=0)
        ctr = 0.5 * (lo + hi)
        keep = _cull(P, gmm.mu, lo, hi, margin) if cull else None
        r = _eval_chunk(xc - ctr, gmm.mu - ctr, P, keep, want_score, want_D)
        pairs += len(idx) * (gmm.K if keep is None else len(keep))
        logp[idx] = r['logp']
        if want_score:
            s[idx] = r['s']
        if want_D:
            D[idx] = r['D']
    if stats is not None:
        stats['pairs'] = stats.get('pairs', 0) + pairs
        stats['pairs_full'] = stats.get('pairs_full', 0) + N * gmm.K
    out = {'logp': logp}
    if want_score:
        out['s'] = s
    if want_D:
        out['D'] = D
    return out


def mixture_eval_reference(x, t, gmm, want_D=False, block=512):
    """Simple unculled difference-form evaluator (validation only)."""
    x = np.asarray(x, dtype=np.float64).reshape(-1, 2)
    P = gmm.params(t)
    ia, ib, ic = P['ia'], P['ib'], P['ic']
    logp = np.empty(len(x))
    s = np.empty((len(x), 2))
    D = np.empty(len(x))
    for i0 in range(0, len(x), block):
        xb = x[i0:i0 + block]
        dx = gmm.mu[None, :, 0] - xb[:, None, 0]
        dy = gmm.mu[None, :, 1] - xb[:, None, 1]
        vx = ia * dx + ib * dy
        vy = ib * dx + ic * dy
        L = P['lc'] - 0.5 * (dx * vx + dy * vy)
        m = L.max(axis=1, keepdims=True)
        E = np.exp(L - m)
        Z = E.sum(axis=1)
        logp[i0:i0 + block] = m[:, 0] + np.log(Z)
        s[i0:i0 + block, 0] = (E * vx).sum(axis=1) / Z
        s[i0:i0 + block, 1] = (E * vy).sum(axis=1) / Z
        if want_D:
            D[i0:i0 + block] = (E * (vx * vx + vy * vy - P['tr'])).sum(axis=1) / Z
    out = {'logp': logp, 's': s}
    if want_D:
        out['D'] = D
    return out


# ---------------------------------------------------------------------------
# Two-class fields

def class_fields(x, t, ds, want_D=False, cull=True, margin=DEFAULT_MARGIN, chunk=DEFAULT_CHUNK, stats=None):
    """log p, score (and D) of both classes at x, sharing one spatial chunking.

    Returns dict with keys logpA, logpB, sA, sB (and DA, DB).
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1, 2)
    chunks = spatial_chunks(x, chunk)
    out = {}
    for c in ('A', 'B'):
        r = mixture_eval(x, t, ds.gmm(c), want_score=True, want_D=want_D, cull=cull, margin=margin,
                         chunks=chunks, stats=stats)
        out['logp' + c] = r['logp']
        out['s' + c] = r['s']
        if want_D:
            out['D' + c] = r['D']
    return out


def _log_post_pair(f, ds):
    """(log P(A|x), log P(B|x)) via the log-odds d = log(pi_A p_A) - log(pi_B p_B).

    Using the difference avoids the absolute rounding error of the large-magnitude log-sum-exp
    (|log p| ~ 1e3 off the data at small t), so P(A) + P(B) = 1 holds to rounding.
    """
    d = (ds.log_prior['A'] + f['logpA']) - (ds.log_prior['B'] + f['logpB'])
    return -np.logaddexp(0.0, -d), -np.logaddexp(0.0, d)


def log_posterior(f, ds, c):
    """log P(c|x) from class fields (stable)."""
    lA, lB = _log_post_pair(f, ds)
    return lA if c == 'A' else lB


def unconditional_from_classes(f, ds):
    """log p_u, s_u (and D_u) from the class fields via posteriors."""
    lse = np.logaddexp(ds.log_prior['A'] + f['logpA'], ds.log_prior['B'] + f['logpB'])
    lA, lB = _log_post_pair(f, ds)
    PA = np.exp(lA)
    PB = np.exp(lB)
    out = {'logp': lse, 's': PA[:, None] * f['sA'] + PB[:, None] * f['sB']}
    if 'DA' in f:
        out['D'] = PA * f['DA'] + PB * f['DB']
    return out


def guidance_from_fields(f, ds, c):
    """Stable G_c = P(cbar|x) (s_c - s_cbar)."""
    cb = other(c)
    Pbar = np.exp(log_posterior(f, ds, cb))
    return Pbar[:, None] * (f['s' + c] - f['s' + cb])


def cfg_from_fields(f, ds, c, w):
    return f['s' + c] + (w - 1.0) * guidance_from_fields(f, ds, c)


# ---------------------------------------------------------------------------
# Spec-level API (sigma = noise standard deviation)

def log_density(x, sigma, cls, ds, **kw):
    """log p_sigma(x | cls), cls in {'A', 'B', 'u'} ('u' = unconditional via class posteriors)."""
    t = float(sigma) ** 2
    if cls == 'u':
        return unconditional_from_classes(class_fields(x, t, ds, **kw), ds)['logp']
    return mixture_eval(x, t, ds.gmm(cls), want_score=False, **kw)['logp']


def score(x, sigma, cls, ds, **kw):
    t = float(sigma) ** 2
    if cls == 'u':
        return unconditional_from_classes(class_fields(x, t, ds, **kw), ds)['s']
    return mixture_eval(x, t, ds.gmm(cls), **kw)['s']


def class_posterior(x, sigma, c, ds, **kw):
    return np.exp(log_posterior(class_fields(x, float(sigma) ** 2, ds, **kw), ds, c))


def guidance_vector(x, sigma, c, ds, **kw):
    return guidance_from_fields(class_fields(x, float(sigma) ** 2, ds, **kw), ds, c)


def cfg_score(x, sigma, w, c, ds, **kw):
    return cfg_from_fields(class_fields(x, float(sigma) ** 2, ds, **kw), ds, c, w)


def _sample_mixture(n, t, gmm, rng):
    """Exact sampling: categorical component choice, then N(mu, Sigma + t I) via closed-form 2x2 Cholesky."""
    comp = rng.choice(gmm.K, size=n, p=gmm.w)
    z = rng.standard_normal((n, 2))
    a = gmm.sxx[comp] + t
    b = gmm.sxy[comp]
    c = gmm.syy[comp] + t
    l11 = np.sqrt(a)
    l21 = b / l11
    l22 = np.sqrt(c - l21 * l21)
    out = gmm.mu[comp].copy()
    out[:, 0] += l11 * z[:, 0]
    out[:, 1] += l21 * z[:, 0] + l22 * z[:, 1]
    return out


def sample_gmm(n, sigma, cls, ds, rng):
    """Draw n exact samples of p_sigma(x | cls), cls in {'A', 'B', 'u'}.

    `rng` is a numpy Generator or an int seed (PCG64).
    For 'u', the class is drawn first from the prior, then the component within the class.
    """
    if not isinstance(rng, np.random.Generator):
        rng = np.random.Generator(np.random.PCG64(rng))
    t = float(sigma) ** 2
    if cls in ('A', 'B'):
        return _sample_mixture(n, t, ds.gmm(cls), rng)
    isA = rng.random(n) < ds.prior['A']
    out = np.empty((n, 2))
    nA = int(isA.sum())
    out[isA] = _sample_mixture(nA, t, ds.A, rng)
    out[~isA] = _sample_mixture(n - nA, t, ds.B, rng)
    return out
