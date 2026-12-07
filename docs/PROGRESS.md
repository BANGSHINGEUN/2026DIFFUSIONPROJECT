# Progress log

## 2026-12-07 — Cloud smoke test (branch `claude/cloud-smoke-test-e2azvk`)

- **What was done:** an environment check only, with nothing implemented. Results are in `docs/CLOUD_SMOKE_TEST.md`.
- **Machine:** 4 cores, 15 GiB RAM, Ubuntu 24.04, Python 3.13.18, Node 22.
- **Network:** the agent proxy blocks `cdn.jsdelivr.net`, `creativecommons.org` and `playwright.azureedge.net`. PyPI, the npm registry and raw.githubusercontent.com are reachable.
- **Headless browser:** Puppeteer and Playwright both work with the preinstalled Chrome/Chromium 158.
- **Smoke-test benchmark:** about 60 ns/pair single-process and about 16.7 ns/pair effective with `Pool(4)`.

## 2026-12-07 — Phase 1: mathematical engine, dataset, unit tests, benchmark

**Done**

- `python/gt_upstream.py` is a NumPy port of upstream `gt()`, keeping the NVIDIA header and a "Modified by" note.
- `python/generate_dataset.py` writes `data/gmm.json`: 1016 + 1016 components, per-class normalized float64 weights, balanced prior, and provenance.
- `python/math_engine.py` is the float64 engine.
  - Chunked evaluation with log-sum-exp gives log p, the score and D, with rigorous e⁻⁵⁰ spatial culling.
  - Unconditional density via class posteriors, plus a direct 2032-component mixture.
  - Stable guidance and the CFG score.
  - Exact categorical sampling.
  - The spec API: `log_density`, `score`, `class_posterior`, `guidance_vector`, `cfg_score`, `sample_gmm`.
- `python/sampler.py` holds the integration and initialization code.
  - EDM schedule: 128 levels plus 0.
  - Heun integration, with Euler for the final step to 0.
  - Parallel trajectories through a `multiprocessing` pool.
  - Exact tilted rejection initialization.
- `python/benchmark.py` writes `validation/benchmark.json`.
- `NOTICE.md` and the README "Deviations" section were added.

**Verified (run in this session)**

The full suite, `python3 -m unittest discover -s tests`, ran **34 tests, OK, in 30.1 s**.

| Check | Result |
|---|---|
| Upstream parity | The unmodified upstream `gt()` source, run via AST with stubs, matches the port **bit for bit** for `phi`, `mu`, `Sigma` and the per-class normalized weights. |
| Dataset facts (REFERENCE_NOTES §5) | Raw φ sums 8.32551 / 9.12799; upstream P(A) = 0.4770; the mean ranges match; min component sd 0.0039 (A) / 0.0031 (B); depth counts are 8·2^k. |
| Fast vs reference evaluator (σ = 5 … 0) | Within 1e-10, the test bound. Observed: log p ≤ 2.4e-12 absolute; score and D ≤ 1e-11 relative. |
| Culling on vs off | ≤ 1e-11 on fine grids at σ ∈ {0, 0.002, 0.01, 0.03}, with fewer than 50% of pairs evaluated. |
| Small fixture vs `scipy.stats.multivariate_normal` | log p within 1e-11. |
| Score vs central FD | Relative error below 1e-6 at σ ∈ {0.01, 0.03, 0.1, 0.5, 2}. |
| ½D vs FD in variance-time t | Relative error below 1e-6. |
| Δ log p vs 5-point stencil | Relative error below 1e-5, using Richardson extrapolation. A plain stencil cannot reach 1e-4 at off-manifold points where \|log p\| ≈ 1e3, so the stencil was made O(h⁴). |
| Heat equation in log form | Checked with independent FDs on both sides; error below 1e-5. |
| Bayes identity | Stable G matches s_c − s_u to 1e-13 and ∇log P(c\|x) by FD to 1e-6. |
| CFG convention | w = 1 gives exactly s_c; w = 0 gives s_u to 1e-13. |
| Unconditional p_u | Posterior-based p_u matches the direct mixture (log p, score, D) to 1e-10. |
| Normalization | Midpoint quadrature mass − 1 is at most 1.8e-15 at σ = 0.02, 0.1 and 1.0. |
| Sampler moments and KS | Moments and exact-marginal KS (p > 1e-3) pass for A, B and u at σ = 0 and 0.05. |
| Heun vs closed-form single-Gaussian flow | Max relative error at N = 128 is 1.58e-3, at σ_min on the 0.003-sd axis. It is 3.9e-4 at N = 256 and 9.7e-5 at N = 512, a clean O(N⁻²) convergence. The final Euler step matches its analytic map to 1e-12. |
| Parallel vs serial trajectories | Agree to within 1e-9 (w = 4, 600 particles). w = 1 CFG equals the conditional flow. |
| Tilted rejection vs numerical tilt (KS) | Fixture, w = 4: p = 0.34 / 0.80. Fixture, w = 0.5: p = 0.65 / 0.67. Tree at σ = 5, w = 4: p = 0.81 / 0.91. |
| Acceptance vs quadrature | 0.5448 vs 0.5433; 0.6392 vs 0.6396; tree 0.1316 vs 0.1324. |

**Benchmark** (`python/benchmark.py`, 4 workers, BLAS single-threaded)

- **Evaluator throughput** (both classes plus score, per full pair):
  - unculled reference: 21–31 ns;
  - fast unculled: 3.9–14 ns;
  - fast culled: 3.2–5.1 ns.
- **Real 128-step CFG trajectories:**
  - serial: 2.98 ms per particle;
  - `Pool(4)`, chunk 128: 0.56–0.61 ms per particle effective, about 1.1 ns per full pair (chunk 256 is slower, 0.70–0.76 ms).
- **Rejection acceptance at σ = 5** (A / B):

  | w | A | B |
  |---|---|---|
  | 2 | 0.508 | 0.510 |
  | 4 | 0.130 | 0.130 |
  | 6 | 0.0357 | 0.0354 |
  | 8 | 0.0100 | 0.0101 |

  Each proposal costs about 11 µs.
- **Fine grids:** up to 2048² points at σ = 0 (s = 16, h = 0.00146). That takes about 7.8 s per frame on a single process.
- **Projection and decision** (rule in `choose_settings`):
  - Projected total precompute: **9.2 min**. This covers §1, §2 trajectories and rejection, fine grids, §3 display grids and the FP refinement validation.
  - Chosen settings: **N_stat = 50,000** per (class, w) and **frame stride 2** (66 frames, including σ_max, σ_min and 0).
  - Numba is not needed.
  - For comparison, the M1 Pro reference projects §1 at 115 s single-thread.

**Remaining**

- Phase 1 spec item "initial Section 1 data for class A, presets 0, 1, 4": not done. It was scoped out of this run, per the plan's Phase 1 list.
- Phases 2–5.
- Solver 128 vs 256/512 convergence on the tree's marginals: this belongs to `validate.py`, Phase 3.

## 2026-12-07 — Phase 1 re-verification from a fresh clone

- **Fresh clone:** cloned the pushed branch (head `993ff6c`) into a scratch directory and ran the README commands there.
  - `generate_dataset.py --check`: OK.
  - Unit tests: **34 tests OK** (30.9 s).
  - `benchmark.py --out <scratch>`: same decision as the committed run. N_stat = 50,000, frame stride 2, projected total **9.1 min** (committed run: 9.2 min).
  - Rejection acceptance rates were identical (same seeds).
  - Serial trajectory cost varied between runs: 4.04 vs 2.98 ms per particle. Pool(4) was stable: 0.55–0.74 vs 0.56–0.76 ms.
  - The clone's working tree stayed clean.
- **Fix:** running a single module, e.g. `python3 -m unittest tests.test_dataset`, failed with `ModuleNotFoundError: _common` because `tests/` was not a package. Added `tests/__init__.py`.
  - Now `python3 -m unittest tests.test_dataset` (9 OK), `python3 -m unittest tests.test_sampler.TestHeunClosedForm` (3 OK), `python3 -m unittest discover -s tests` (34 OK) and `python3 -m unittest` (34 OK) all pass.
