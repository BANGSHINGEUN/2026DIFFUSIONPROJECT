"""EDM-schedule Heun sampler for the guided PF-ODE, and exact tilted initialization.

PF-ODE in noise standard deviation sigma (heat diffusion, t = sigma^2):
    dx/dsigma = f(x, sigma) = -sigma * s_CFG(x, sigma^2; w)
Heun's method on every step except the last one (Euler to sigma = 0), as in
spec section 3.4 and upstream do_sample().
"""

import math
import os
from multiprocessing import Pool

import numpy as np

import math_engine as me

SIGMA_MAX = 5.0
SIGMA_MIN = 0.002
RHO = 7.0
N_STEPS = 128


def edm_schedule(n=N_STEPS, sigma_max=SIGMA_MAX, sigma_min=SIGMA_MIN, rho=RHO):
    """n nonzero EDM noise levels (descending) followed by 0; length n + 1."""
    assert n >= 2
    i = np.arange(n, dtype=np.float64)
    s = (sigma_max ** (1 / rho) + i / (n - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    s[0], s[-1] = sigma_max, sigma_min  # remove pow round-off at the endpoints
    return np.concatenate([s, [0.0]])


def heun_integrate(x0, sigmas, score_fn, store=True):
    """Integrate dx/dsigma = -sigma * score_fn(x, sigma) along `sigmas` (descending, last = 0).

    Returns all states (len(sigmas), N, 2) if store, else only the final state.
    score_fn(x, sigma) -> (N, 2) is never called at sigma = 0.
    """
    x = np.array(x0, dtype=np.float64)
    states = [x.copy()] if store else None
    n = len(sigmas) - 1
    for i in range(n):
        s_cur, s_next = float(sigmas[i]), float(sigmas[i + 1])
        h = s_next - s_cur
        d_cur = -s_cur * score_fn(x, s_cur)
        x_next = x + h * d_cur
        if s_next > 0.0:
            d_prime = -s_next * score_fn(x_next, s_next)
            x_next = x + h * (0.5 * d_cur + 0.5 * d_prime)
        x = x_next
        if store:
            states.append(x.copy())
    return np.stack(states) if store else x


def cfg_score_fn(ds, c, w, stats=None, chunk=me.DEFAULT_CHUNK):
    def fn(x, sigma):
        f = me.class_fields(x, sigma * sigma, ds, stats=stats, chunk=chunk)
        return me.cfg_from_fields(f, ds, c, w)
    return fn


# ---------------------------------------------------------------------------
# Parallel CFG trajectories

_WORKER_DS = None


def _init_worker(gmm_path):
    global _WORKER_DS
    _WORKER_DS = me.load_dataset(gmm_path)


def _run_chunk(args):
    x0, sigmas, c, w, store, chunk = args
    st = {}
    out = heun_integrate(x0, sigmas, cfg_score_fn(_WORKER_DS, c, w, stats=st, chunk=chunk), store=store)
    return out, st.get('pairs', 0)


def run_cfg(x0, c, w, sigmas=None, ds=None, workers=1, gmm_path=me.DEFAULT_GMM_PATH, store=True,
            chunk_particles=None, pool=None, chunk=me.DEFAULT_CHUNK):
    """Integrate the CFG PF-ODE for all particles in x0. Deterministic for a given `workers`.

    Returns (states, pairs) with states (len(sigmas), N, 2) if store else (N, 2).
    Each particle's trajectory depends mathematically only on its own initial point. Changing the
    particle partition changes the chunk centres used in the expanded quadratic forms, so results
    for different `workers` agree to floating-point round-off (tested), not bit for bit.
    """
    if sigmas is None:
        sigmas = edm_schedule()
    x0 = np.asarray(x0, dtype=np.float64)
    if workers <= 1 and pool is None:
        if ds is None:
            ds = me.load_dataset(gmm_path)
        st = {}
        out = heun_integrate(x0, sigmas, cfg_score_fn(ds, c, w, stats=st, chunk=chunk), store=store)
        return out, st.get('pairs', 0)
    if chunk_particles is None:
        # one job per worker keeps each job's particle cloud dense, which makes spatial culling effective
        chunk_particles = max(256, -(-len(x0) // max(workers, 1)))
    parts = [x0[i:i + chunk_particles] for i in range(0, len(x0), chunk_particles)]
    jobs = [(p, sigmas, c, w, store, chunk) for p in parts]
    if pool is not None:
        res = pool.map(_run_chunk, jobs)
    else:
        with Pool(workers, initializer=_init_worker, initargs=(gmm_path,)) as p:
            res = p.map(_run_chunk, jobs)
    axis = 1 if store else 0
    return np.concatenate([r[0] for r in res], axis=axis), sum(r[1] for r in res)


def make_pool(workers, gmm_path=me.DEFAULT_GMM_PATH):
    return Pool(workers, initializer=_init_worker, initargs=(gmm_path,))


# ---------------------------------------------------------------------------
# Exact tilted initialization by rejection

def sample_tilted(n, c, w, sigma, ds, rng, batch=None, max_proposals=None):
    """Exact samples of the CFG tilt p~_t(x) ∝ p_t(x|c)^w p_t(x)^(1-w) at noise level sigma.

    w >= 1: propose x ~ p_t(.|c), accept with prob P_t(c|x)^(w-1).
    w <  1: propose x ~ p_t,      accept with prob P_t(c|x)^w.
    (Both follow from Bayes' rule with the class prior.)
    Returns (samples (n, 2), info dict with proposals, accepted, acceptance rate).
    """
    if not isinstance(rng, np.random.Generator):
        rng = np.random.Generator(np.random.PCG64(rng))
    t = float(sigma) ** 2
    if w >= 1.0:
        proposal, expo = c, w - 1.0
    else:
        proposal, expo = 'u', w
    if expo == 0.0:
        x = me.sample_gmm(n, sigma, proposal, ds, rng)
        return x, dict(proposals=n, accepted=n, acceptance=1.0, proposal=proposal, exponent=expo)
    batch = batch or max(1024, 2 * n)
    max_proposals = max_proposals or 10_000 * n
    out, total = [], 0
    have = 0
    while have < n:
        if total >= max_proposals:
            raise RuntimeError('rejection sampler exceeded max_proposals')
        xp = me.sample_gmm(batch, sigma, proposal, ds, rng)
        u = rng.random(batch)
        f = me.class_fields(xp, t, ds)
        logacc = expo * me.log_posterior(f, ds, c)
        acc = np.log(u) < logacc
        total += batch
        out.append(xp[acc])
        have += int(acc.sum())
    x = np.concatenate(out)[:n]
    # Acceptance statistics over all proposals made (the surplus is discarded in order, which
    # keeps the kept samples i.i.d. exact draws).
    return x, dict(proposals=total, accepted=have, acceptance=have / total, proposal=proposal, exponent=expo)
