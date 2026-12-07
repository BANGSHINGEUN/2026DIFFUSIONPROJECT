"""Benchmark the engine on THIS machine and project every precompute stage.

Usage:
    python python/benchmark.py [--workers N] [--quick] [--out validation/benchmark.json]

Measures (all real timings, nothing assumed):
  1. evaluator throughput (both classes, score) per noise level: reference (unculled,
     difference form), fast unculled, fast culled, on particle clouds drawn from p_sigma;
  2. full 128-step Heun CFG trajectories, serial and with a multiprocessing pool;
  3. rejection-sampling acceptance and cost of the exact tilted initialization at sigma_max;
  4. fine-grid quadrature cost (log p, score and D of both classes) for every candidate
     section 2/3 frame, by timing random 64x64 tiles of the actual fine grid.
Then projects sections 1-3 and chooses N_stat and the frame stride with the rule documented
in `choose_settings`.
"""

import os

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')  # measured: single-threaded BLAS is faster for these small GEMMs

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import math_engine as me  # noqa: E402
import sampler  # noqa: E402

REPO_ROOT = me.REPO_ROOT
DEFAULT_OUT = os.path.join(REPO_ROOT, 'validation', 'benchmark.json')
PRESETS = [0.0, 1.0, 2.0, 4.0, 6.0, 8.0]
CLASSES = ['A', 'B']
N_DISPLAY = 1024           # section 1 particles per class (plan)
N_BINS = 128               # section 2 histogram bins per axis (plan)
DISPLAY_GRID = 256         # section 3 display grid per axis (plan)
BUDGET_S = 40 * 60         # plan: add numba only if the full precompute exceeds ~40 min
NSTAT_CANDIDATES = [20_000, 30_000, 40_000, 50_000]
M1PRO_NS_PER_PAIR = 18.0   # docs/REFERENCE_NOTES.md section 5
TOTAL_K = 2032


def timeit(fn, repeats=3):
    best = float('inf')
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def env_info(workers):
    cfg = {}
    try:
        cfg = np.show_config(mode='dicts')['Build Dependencies']['blas']
    except Exception:  # pragma: no cover
        pass
    return dict(platform=platform.platform(), machine=platform.machine(), processor=platform.processor(),
                cpu_count=os.cpu_count(), workers=workers, python=platform.python_version(),
                numpy=np.__version__, blas=dict(name=cfg.get('name'), version=cfg.get('version')),
                blas_threads=os.environ.get('OPENBLAS_NUM_THREADS'))


# ---------------------------------------------------------------------------

def bench_eval(ds, quick):
    """ns per (point, component) pair over all 2032 components, for both classes with score."""
    rng = np.random.default_rng(0)
    n = 2048 if quick else 4096
    rows = []
    for sigma in [5.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.002]:
        x = me.sample_gmm(n, sigma, 'u', ds, rng)
        t = sigma * sigma
        full = n * TOTAL_K
        st = {}
        me.class_fields(x, t, ds, stats=st)
        row = dict(sigma=sigma, points=n,
                   reference_ns=timeit(lambda: [me.mixture_eval_reference(x, t, ds.gmm(c)) for c in CLASSES], 1 if quick else 2) / full * 1e9,
                   fast_unculled_ns=timeit(lambda: me.class_fields(x, t, ds, cull=False)) / full * 1e9,
                   fast_culled_ns=timeit(lambda: me.class_fields(x, t, ds)) / full * 1e9,
                   kept_fraction=st['pairs'] / st['pairs_full'])
        rows.append(row)
        print(f"  eval sigma={sigma:<6} ref {row['reference_ns']:6.2f}  fast {row['fast_unculled_ns']:5.2f}  "
              f"culled {row['fast_culled_ns']:5.2f} ns/pair  (kept {row['kept_fraction']:.3f})", flush=True)
    return rows


def bench_trajectories(ds, workers, quick):
    sig = sampler.edm_schedule()
    n_serial = 256 if quick else 512
    x0 = me.sample_gmm(n_serial, sampler.SIGMA_MAX, 'A', ds, 1)
    t0 = time.perf_counter()
    _, pairs = sampler.run_cfg(x0, 'A', 4.0, sigmas=sig, ds=ds, workers=1, store=False)
    dt = time.perf_counter() - t0
    serial = dict(particles=n_serial, w=4.0, seconds=dt, s_per_particle=dt / n_serial,
                  kept_fraction=pairs / (n_serial * 255 * TOTAL_K),
                  ns_per_full_pair=dt / (n_serial * 255 * TOTAL_K) * 1e9)
    print(f"  serial: {n_serial} particles x 128 steps (w=4): {dt:.2f} s -> {serial['s_per_particle']*1e3:.3f} ms/particle "
          f"({serial['ns_per_full_pair']:.2f} ns/full pair, kept {serial['kept_fraction']:.3f})", flush=True)
    pool_rows = []
    per_worker = 1024 if quick else 2048
    n_pool = per_worker * workers
    pool = sampler.make_pool(workers)
    try:
        sampler.run_cfg(x0[:workers * 4], 'A', 1.0, sigmas=sampler.edm_schedule(4), pool=pool)  # warm-up
        for chunk in [128, 256]:
            for w in ([4.0] if quick else [1.0, 4.0, 8.0]):
                xp = me.sample_gmm(n_pool, sampler.SIGMA_MAX, 'A', ds, 2)
                t0 = time.perf_counter()
                _, pairs = sampler.run_cfg(xp, 'A', w, sigmas=sig, pool=pool, store=True, chunk=chunk,
                                           chunk_particles=per_worker)
                dt = time.perf_counter() - t0
                r = dict(particles=n_pool, workers=workers, chunk=chunk, w=w, seconds=dt, s_per_particle=dt / n_pool,
                         kept_fraction=pairs / (n_pool * 255 * TOTAL_K),
                         ns_per_full_pair=dt / (n_pool * 255 * TOTAL_K) * 1e9)
                pool_rows.append(r)
                print(f"  pool({workers}) chunk={chunk} w={w}: {n_pool} particles {dt:.2f} s -> "
                      f"{r['s_per_particle']*1e3:.3f} ms/particle effective ({r['ns_per_full_pair']:.2f} ns/full pair, "
                      f"kept {r['kept_fraction']:.3f})", flush=True)
    finally:
        pool.close()
        pool.join()
    return serial, pool_rows


def bench_rejection(ds, quick):
    rows = []
    n = 500 if quick else 2000
    for c in CLASSES:
        for w in [2.0, 4.0, 6.0, 8.0]:
            t0 = time.perf_counter()
            _, info = sampler.sample_tilted(n, c, w, sampler.SIGMA_MAX, ds, 10)
            dt = time.perf_counter() - t0
            rows.append(dict(c=c, w=w, accepted=n, proposals=info['proposals'], acceptance=info['acceptance'],
                             s_per_proposal=dt / info['proposals']))
            print(f"  reject c={c} w={w}: acceptance {info['acceptance']:.4f} ({info['proposals']} proposals, "
                  f"{dt/info['proposals']*1e6:.2f} us/proposal)", flush=True)
    return rows


def frame_indices(stride, n=sampler.N_STEPS):
    idx = set(range(0, n + 1, stride)) | {0, n - 1, n}  # sigma_max, sigma_min and 0 always included
    return sorted(idx)


def fine_grid(sigma, lam_min, bins=N_BINS):
    """Plan: domain half-width 1.5 + 7 sigma, bins supersampled s x s so that h <= ell/2."""
    half = 1.5 + 7.0 * sigma
    ell = math.sqrt(lam_min + sigma * sigma)
    s = max(1, math.ceil((2 * half / bins) / (ell / 2)))
    n_side = bins * s
    return dict(half=half, ell=ell, supersample=s, n_side=n_side, h=2 * half / n_side, points=n_side * n_side)


def bench_grids(ds, quick):
    lam_min = float(min(ds.A.lam_min.min(), ds.B.lam_min.min()))
    sig = sampler.edm_schedule()
    rng = np.random.default_rng(7)
    tile = 64
    n_tiles = 8 if quick else 24
    rows = []
    for k in frame_indices(2):
        sigma = float(sig[k])
        g = fine_grid(sigma, lam_min)
        n_side, h, half = g['n_side'], g['h'], g['half']
        tiles_per_side = n_side // tile
        times = []
        for _ in range(n_tiles):
            i0, j0 = rng.integers(0, tiles_per_side, size=2) * tile
            gx = -half + (np.arange(j0, j0 + tile) + 0.5) * h
            gy = -half + (np.arange(i0, i0 + tile) + 0.5) * h
            X, Y = np.meshgrid(gx, gy)
            x = np.stack([X.ravel(), Y.ravel()], axis=1)
            t0 = time.perf_counter()
            me.class_fields(x, sigma * sigma, ds, want_D=True)
            times.append(time.perf_counter() - t0)
        times = np.asarray(times)
        per_point = times.mean() / tile ** 2
        se = times.std(ddof=1) / math.sqrt(n_tiles) / tile ** 2
        g.update(index=k, sigma=sigma, s_per_point=per_point, s_per_point_se=se,
                 seconds_full_grid=per_point * g['points'])
        rows.append(g)
        print(f"  grid frame {k:3d} sigma={sigma:.4g}: {g['n_side']}^2 pts (s={g['supersample']}, h={h:.3g}) "
              f"-> {per_point*1e6:.3f} us/pt, {g['seconds_full_grid']:.1f} s/frame (1 proc)", flush=True)
    return rows, lam_min


# ---------------------------------------------------------------------------

def project(meas, workers, n_stat, stride):
    traj = min(meas['pool'], key=lambda r: r['s_per_particle'] if r['w'] == 4.0 else 1e9)
    # use the slowest measured w at the best chunk size, to stay conservative
    best_chunk = traj['chunk']
    s_part = max(r['s_per_particle'] for r in meas['pool'] if r['chunk'] == best_chunk)
    rej = {(r['c'], r['w']): r for r in meas['rejection']}
    s_prop = max(r['s_per_proposal'] for r in meas['rejection'])
    sec1 = N_DISPLAY * len(PRESETS) * len(CLASSES) * s_part
    sec2_traj = n_stat * len(PRESETS) * len(CLASSES) * s_part
    proposals = 0.0
    for c in CLASSES:
        for w in PRESETS:
            if w in (0.0, 1.0):
                continue
            proposals += n_stat / rej[(c, w)]['acceptance']
    sec2_rej = proposals * s_prop / workers
    grid_rows = {r['index']: r for r in meas['grids']}
    frames = frame_indices(stride)
    grid = sum(grid_rows[k]['seconds_full_grid'] for k in frames) / workers
    sec3_display = len(frames) * DISPLAY_GRID ** 2 * np.mean([r['s_per_point'] for r in meas['grids']]) / workers
    # section 3 validation: refine h -> h/2 (4x points) and enlarge the domain x1.5 (2.25x points)
    fp_refine = grid * (4.0 + 2.25)
    total = sec1 + sec2_traj + sec2_rej + grid + sec3_display + fp_refine
    return dict(n_stat=n_stat, frame_stride=stride, frames=len(frames), workers=workers,
                trajectory_chunk=best_chunk, s_per_particle_effective=s_part,
                section1_s=sec1, section2_trajectories_s=sec2_traj, section2_rejection_s=sec2_rej,
                fine_grids_s=grid, section3_display_grids_s=sec3_display, fp_refinement_validation_s=fp_refine,
                total_s=total,
                total_min=total / 60)


def choose_settings(meas, workers):
    """Rule: largest N_stat in NSTAT_CANDIDATES with total <= BUDGET_S at stride 4;
    then stride 2 if that still fits. Numba is recommended only if even N_stat = 20k at
    stride 4 exceeds the budget."""
    proj = {(n, s): project(meas, workers, n, s) for n in NSTAT_CANDIDATES for s in (4, 2)}
    ok4 = [n for n in NSTAT_CANDIDATES if proj[(n, 4)]['total_s'] <= BUDGET_S]
    n_stat = max(ok4) if ok4 else NSTAT_CANDIDATES[0]
    stride = 2 if proj[(n_stat, 2)]['total_s'] <= BUDGET_S else 4
    return dict(n_stat=n_stat, frame_stride=stride, frames=frame_indices(stride),
                numba_recommended=not ok4, budget_s=BUDGET_S,
                rule=('largest N_stat in %s whose projected total at frame stride 4 is <= %d s; then frame '
                      'stride 2 if it still fits; numba only if N_stat=20k at stride 4 exceeds the budget'
                      % (NSTAT_CANDIDATES, BUDGET_S)),
                chosen_projection=proj[(n_stat, stride)],
                all_projections=[proj[k] for k in sorted(proj)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--quick', action='store_true', help='smaller sizes (smoke run, not for decisions)')
    ap.add_argument('--out', default=DEFAULT_OUT)
    args = ap.parse_args()

    t_start = time.time()
    ds = me.load_dataset()
    meas = dict(environment=env_info(args.workers), quick=args.quick)
    print('environment:', json.dumps(meas['environment']), flush=True)
    print('1. evaluator throughput', flush=True)
    meas['eval'] = bench_eval(ds, args.quick)
    print('2. trajectories', flush=True)
    meas['serial'], meas['pool'] = bench_trajectories(ds, args.workers, args.quick)
    print('3. rejection initialization', flush=True)
    meas['rejection'] = bench_rejection(ds, args.quick)
    print('4. fine grids', flush=True)
    meas['grids'], meas['lambda_min'] = bench_grids(ds, args.quick)

    ref_pairs = (N_DISPLAY * len(PRESETS) * len(CLASSES) * 255 * TOTAL_K)
    meas['m1pro_comparison'] = dict(
        reference_ns_per_pair_m1pro=M1PRO_NS_PER_PAIR,
        reference_ns_per_pair_here_median=float(np.median([r['reference_ns'] for r in meas['eval']])),
        section1_pairs=ref_pairs,
        section1_m1pro_single_thread_s=ref_pairs * M1PRO_NS_PER_PAIR * 1e-9)
    meas['decision'] = choose_settings(meas, args.workers)
    meas['benchmark_wall_s'] = time.time() - t_start

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(meas, f, indent=1)
        f.write('\n')
    d = meas['decision']
    print('\nprojections (minutes, %d workers):' % args.workers)
    print('  N_stat  stride frames  sec1  sec2traj  sec2rej  grids  sec3disp  fp_refine  total')
    for p in d['all_projections']:
        print('  %6d  %6d %6d %5.1f %9.1f %8.1f %6.1f %9.2f %10.1f %6.1f' % (
            p['n_stat'], p['frame_stride'], p['frames'], p['section1_s'] / 60, p['section2_trajectories_s'] / 60,
            p['section2_rejection_s'] / 60, p['fine_grids_s'] / 60, p['section3_display_grids_s'] / 60,
            p['fp_refinement_validation_s'] / 60, p['total_min']))
    print(f"decision: N_stat={d['n_stat']}, frame stride={d['frame_stride']} ({len(d['frames'])} frames), "
          f"projected total {d['chosen_projection']['total_min']:.1f} min, numba recommended: {d['numba_recommended']}")
    print(f"benchmark wall time {meas['benchmark_wall_s']:.0f} s; wrote {args.out}")


if __name__ == '__main__':
    main()
