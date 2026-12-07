"""Precompute the static site's data assets (resumable, one job per (class, w)).

Usage:
    python python/precompute.py section1 [--workers N] [--force]   # trajectories, data/section1/
    python python/precompute.py contours [--h 0.0015] [--force]    # 99% HDR contours, data/contours.json
    python python/precompute.py manifest                           # data/manifest.json from job metadata
    python python/precompute.py all [--workers N]                  # everything implemented so far

Section 1 (spec section 4, plan Phase 2)
  For each class c: one common set of N_DISPLAY points drawn from the exact p_T(x | c),
  T = sigma_max^2, with a fixed seed. For each guidance preset w the CFG PF-ODE is integrated
  with the 128-step EDM/Heun schedule and ALL 129 solver states are stored:
      data/section1/{c}_w{w}.f32   Float32 little-endian, C order [state, particle, xy]
      data/section1/{c}_w{w}.json  metadata: exact sigma per state, mean P_t(c|x) per state,
                                   seed, solver, sha256 of the binary, timings
  A job is skipped when both files exist and the binary's sha256 matches its metadata.
  No interpolation and no morphing between presets: every stored state is a solver state.
"""

import os

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import math_engine as me  # noqa: E402
import sampler  # noqa: E402

REPO_ROOT = me.REPO_ROOT
DATA = os.path.join(REPO_ROOT, 'data')
SEC1 = os.path.join(DATA, 'section1')
CONTOURS = os.path.join(DATA, 'contours.json')
MANIFEST = os.path.join(DATA, 'manifest.json')

PRESETS = [0, 1, 2, 4, 6, 8]
CLASSES = ['A', 'B']
N_DISPLAY = 1024
SEC1_SEED = {'A': 202612071, 'B': 202612072}
SUBSET_SEED = 20261207
N_TRAILS = 150
N_ARROWS = 24
TRAJ_CHUNK = 128          # spatial chunk size: fastest in validation/benchmark.json
HDR_MASS = 0.99


def rel(path):
    return os.path.relpath(path, REPO_ROOT).replace(os.sep, '/')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json_atomic(path, obj, indent=None):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=indent, separators=None if indent else (',', ':'))
        f.write('\n')
    os.replace(tmp, path)


def versions():
    import scipy
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                machine=platform.machine())


# ---------------------------------------------------------------------------
# Section 1

def sec1_paths(c, w):
    stem = os.path.join(SEC1, f'{c}_w{w}')
    return stem + '.f32', stem + '.json'


def sec1_initial(c, ds):
    return me.sample_gmm(N_DISPLAY, sampler.SIGMA_MAX, c, ds, SEC1_SEED[c])


def sec1_job_done(c, w):
    fbin, fmeta = sec1_paths(c, w)
    if not (os.path.exists(fbin) and os.path.exists(fmeta)):
        return False
    with open(fmeta) as f:
        meta = json.load(f)
    return meta.get('sha256') == sha256(fbin)


def mean_posterior_per_state(states, sigmas, c, ds):
    out = []
    for k, s in enumerate(sigmas):
        f = me.class_fields(states[k], float(s) ** 2, ds)
        out.append(float(np.mean(np.exp(me.log_posterior(f, ds, c)))))
    return out


def run_section1(workers, force=False, classes=CLASSES, presets=PRESETS):
    os.makedirs(SEC1, exist_ok=True)
    ds = me.load_dataset()
    sigmas = sampler.edm_schedule()
    pool = sampler.make_pool(workers) if workers > 1 else None
    try:
        for c in classes:
            x0 = sec1_initial(c, ds)
            for w in presets:
                fbin, fmeta = sec1_paths(c, w)
                if not force and sec1_job_done(c, w):
                    print(f'section1 {c} w={w}: done (sha256 verified), skipping', flush=True)
                    continue
                t0 = time.time()
                states, pairs = sampler.run_cfg(x0, c, float(w), sigmas=sigmas, ds=ds, workers=workers,
                                                pool=pool, chunk=TRAJ_CHUNK,
                                                chunk_particles=-(-N_DISPLAY // max(workers, 1)))
                t_traj = time.time() - t0
                assert states.shape == (len(sigmas), N_DISPLAY, 2) and np.all(np.isfinite(states))
                assert np.array_equal(states[0], x0)
                mp = mean_posterior_per_state(states, sigmas, c, ds)
                tmp = fbin + '.tmp'
                states.astype('<f4').tofile(tmp)
                os.replace(tmp, fbin)
                disp = np.linalg.norm(states[-1] - states[-2], axis=1)
                meta = dict(
                    section=1, cls=c, w=w, file=rel(fbin), dtype='float32', byteOrder='little',
                    shape=[len(sigmas), N_DISPLAY, 2], layout='[state, particle, xy], C order',
                    sha256=sha256(fbin),
                    sigmas=sigmas.tolist(), t=(sigmas ** 2).tolist(),
                    meanPosterior=mp,
                    initialization=dict(method='exact samples of p_T(x|c), T = sigma_max^2 (common to all w)',
                                        seed=SEC1_SEED[c], rng='numpy Generator(PCG64)', n=N_DISPLAY,
                                        sigma=sampler.SIGMA_MAX),
                    solver=dict(name='Heun (2nd order) on dx/dsigma = -sigma s_CFG; Euler on the final step to 0',
                                schedule='EDM', n_nonzero=sampler.N_STEPS, sigma_max=sampler.SIGMA_MAX,
                                sigma_min=sampler.SIGMA_MIN, rho=sampler.RHO, score_evaluations=2 * sampler.N_STEPS - 1),
                    cfg=dict(convention='s_CFG = s_c + (w - 1) G, G = s_c - s_u; w=0 unconditional, w=1 conditional',
                             classPriors=ds.prior),
                    stats=dict(trajectory_seconds=t_traj, pairs_evaluated=int(pairs),
                               pairs_full=int(N_DISPLAY * (2 * sampler.N_STEPS - 1) * 2 * 1016),
                               last_step_displacement_median=float(np.median(disp))),
                    versions=versions(),
                )
                write_json_atomic(fmeta, meta, indent=None)
                print(f'section1 {c} w={w}: {t_traj:.1f} s trajectories, mean P(c|x) final {mp[-1]:.4f}', flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()


# ---------------------------------------------------------------------------
# Contours (99% highest-density region of each class at sigma = 0)

def douglas_peucker(pts, tol):
    """Simplify a polyline (n, 2) keeping endpoints; max deviation <= tol."""
    n = len(pts)
    if n < 3:
        return pts
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = pts[i], pts[j]
        ab = b - a
        L = np.hypot(*ab)
        seg = pts[i + 1:j] - a
        if L == 0:
            d = np.hypot(seg[:, 0], seg[:, 1])
        else:
            d = np.abs(seg[:, 0] * ab[1] - seg[:, 1] * ab[0]) / L
        k = int(np.argmax(d))
        if d[k] > tol:
            m = i + 1 + k
            keep[m] = True
            stack.append((i, m))
            stack.append((m, j))
    return pts[keep]


def hdr_level(logp, cell_area, mass=HDR_MASS):
    """Density level tau with sum_{p >= tau} p * area = mass * (captured mass); returns (log tau, captured)."""
    lp = np.sort(logp.ravel())[::-1]
    m = np.exp(lp) * cell_area
    cum = np.cumsum(m)
    captured = float(cum[-1])
    k = int(np.searchsorted(cum, mass * captured))
    return float(lp[k]), captured


def run_contours(h=0.0015, force=False, workers=1):
    if os.path.exists(CONTOURS) and not force:
        print('contours: exists, skipping (use --force to recompute)')
        return
    import contourpy
    ds = me.load_dataset()
    lo = np.array([-1.55, -1.55])
    hi = np.array([1.50, 1.65])
    gx = np.arange(lo[0] + h / 2, hi[0], h)
    gy = np.arange(lo[1] + h / 2, hi[1], h)
    out = dict(description=('Numerical 99% highest-density-region (HDR) contours of p_0(x|c) for each class, '
                            'from midpoint quadrature on a uniform grid (exact GMM log density, culled evaluator). '
                            'level = log density threshold; polylines in data coordinates, closed loops; '
                            'fill with the even-odd rule.'),
               mass=HDR_MASS, sigma=0.0, grid=dict(h=h, x=[float(gx[0]), float(gx[-1])], y=[float(gy[0]), float(gy[-1])],
                                                   nx=len(gx), ny=len(gy)),
               classes={}, versions=versions())
    t_all = time.time()
    for c in CLASSES:
        t0 = time.time()
        logp = np.empty((len(gy), len(gx)))
        rows = 64
        for i0 in range(0, len(gy), rows):
            X, Y = np.meshgrid(gx, gy[i0:i0 + rows])
            pts = np.stack([X.ravel(), Y.ravel()], axis=1)
            logp[i0:i0 + rows] = me.mixture_eval(pts, 0.0, ds.gmm(c), want_score=False)['logp'].reshape(X.shape)
        t_eval = time.time() - t0
        level, captured = hdr_level(logp, h * h)
        # grid-convergence check: same domain, every other point = midpoint grid with spacing 2h
        coarse = logp[::2, ::2]
        level2, captured2 = hdr_level(coarse, (2 * h) ** 2)
        inside = float(np.exp(logp[logp >= level]).sum() * h * h)
        gen = contourpy.contour_generator(gx, gy, logp, line_type=contourpy.LineType.Separate)
        lines = gen.lines(level)
        tol = 0.5 * h
        polys, n_raw, n_simp = [], 0, 0
        for ln in lines:
            n_raw += len(ln)
            s = douglas_peucker(np.asarray(ln, dtype=np.float64), tol)
            if len(s) < 3:
                continue
            n_simp += len(s)
            polys.append(np.round(s, 5).tolist())
        out['classes'][c] = dict(
            logLevel=level, level=float(np.exp(level)), capturedMass=captured, massInside=inside,
            coarseCheck=dict(h=2 * h, logLevel=level2, capturedMass=captured2,
                             relativeLevelDifference=float(abs(np.exp(level2) - np.exp(level)) / np.exp(level))),
            simplification=dict(method='Douglas-Peucker', tolerance=tol, verticesRaw=n_raw, verticesKept=n_simp),
            nLoops=len(polys), loops=polys, evalSeconds=t_eval)
        print(f'contours {c}: level log p = {level:.4f}, captured {captured:.8f}, inside {inside:.6f}, '
              f'coarse rel. level diff {out["classes"][c]["coarseCheck"]["relativeLevelDifference"]:.2e}, '
              f'{len(polys)} loops, {n_raw} -> {n_simp} vertices, eval {t_eval:.1f} s', flush=True)
    out['seconds'] = time.time() - t_all
    write_json_atomic(CONTOURS, out)
    print(f'wrote {rel(CONTOURS)} ({os.path.getsize(CONTOURS)} bytes)')


# ---------------------------------------------------------------------------
# Manifest

def subsets():
    rng = np.random.Generator(np.random.PCG64(SUBSET_SEED))
    perm = rng.permutation(N_DISPLAY)
    trails = np.sort(perm[:N_TRAILS]).tolist()
    arrows = np.sort(perm[:N_ARROWS]).tolist()  # arrow particles are a subset of the trail particles
    return trails, arrows


def run_manifest():
    with open(os.path.join(DATA, 'gmm.json')) as f:
        gmm = json.load(f)
    trails, arrows = subsets()
    sigmas = sampler.edm_schedule()
    files = {}
    for c in CLASSES:
        files[c] = {}
        for w in PRESETS:
            fbin, fmeta = sec1_paths(c, w)
            if not sec1_job_done(c, w):
                raise SystemExit(f'section1 job {c} w={w} missing or corrupt; run `precompute.py section1` first')
            with open(fmeta) as f:
                meta = json.load(f)
            files[c][str(w)] = dict(bin=rel(fbin), meta=rel(fmeta), sha256=meta['sha256'],
                                    bytes=os.path.getsize(fbin))
    manifest = dict(
        format='cfg-manifest-v1',
        dataset=dict(path='data/gmm.json', format=gmm['format'], commit=gmm['provenance']['commit'],
                     seed=gmm['provenance']['seed'], classPriors=gmm['classPriors'],
                     componentsPerClass=gmm['componentsPerClass']),
        convention=dict(time='t = sigma^2 (noise variance)', cfg='s_CFG = s_c + (w - 1) G = s_u + w G',
                        w='w = 0 unconditional, w = 1 conditional, w > 1 extrapolation'),
        presets=PRESETS, classes=CLASSES, defaultClass='A',
        schedule=dict(name='EDM', n_nonzero=sampler.N_STEPS, sigma_max=sampler.SIGMA_MAX, sigma_min=sampler.SIGMA_MIN,
                      rho=sampler.RHO, sigmas=sigmas.tolist()),
        contours=rel(CONTOURS) if os.path.exists(CONTOURS) else None,
        section1=dict(nParticles=N_DISPLAY, nStates=len(sigmas), dtype='float32', byteOrder='little',
                      layout='[state, particle, xy]', trailIds=trails, arrowIds=arrows,
                      subsetSeed=SUBSET_SEED, files=files),
    )
    write_json_atomic(MANIFEST, manifest, indent=1)
    print(f'wrote {rel(MANIFEST)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['section1', 'contours', 'manifest', 'all'])
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--h', type=float, default=0.0015, help='contour grid spacing')
    args = ap.parse_args()
    t0 = time.time()
    if args.stage in ('contours', 'all'):
        run_contours(h=args.h, force=args.force)
    if args.stage in ('section1', 'all'):
        run_section1(args.workers, force=args.force)
    if args.stage in ('manifest', 'all'):
        run_manifest()
    print(f'total {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
