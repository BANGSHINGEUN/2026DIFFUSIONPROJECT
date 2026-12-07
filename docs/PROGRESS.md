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

## 2026-12-07 — Phase 2: Section 1 Integrated Sampling Explorer

**Done**

- **Precompute** (`python/precompute.py all --workers 4`, **46.4 s** total). Each (class, w) is a resumable job; a job is skipped when its sha256 verifies.
  - **Trajectories:** for each class, 1,024 common initial points drawn exactly from p_T(x|c) at σ = 5 (seeds 202612071 / 202612072).
  - All 129 solver states are stored for w ∈ {0, 1, 2, 4, 6, 8}: Float32 little-endian `[state, particle, xy]`, 1.06 MB per (class, w).
  - Each job's metadata stores the exact σ and E[P_t(c|x)] per state.
  - **Contours:** 99% HDR at σ = 0 on a 2033 × 2133 grid (h = 0.0015).
    - A: log level −1.8549, 2 loops; B: log level −1.8870, 1 loop.
    - Mass inside 0.990000; captured mass 1.00000000.
    - Halving the grid resolution changes the level by 1.4e-3 (A) and 2.7e-4 (B) relative.
    - Douglas–Peucker with tolerance h/2 reduces about 22.7k vertices to about 900 per class.
  - `data/` total: 13.25 MB.
- **Site:**
  - Files: `index.html`, `style.css`, `.nojekyll`, and `js/{math,data,state,colors,render,section1,main}.js`.
  - KaTeX 0.16.47 and D3 7.9.0 are vendored from npm.
  - Section 1 has two synchronized panels (left w = 1, right w = preset), contours (target orange, other grey) and trails of 150 fixed particles.
  - Four independent arrow overlays are computed live in `js/math.js` at 24 fixed particles plus the selected one, with one κ(σ) per frame and clip markers.
  - Controls: play / reset / final / scrubber, auto or fixed zoom, class A/B, the inspector, and a tip-to-tail mini-diagram.
- **Engine change:** posteriors now come from log-odds, in both Python and JS (see README Deviations). The Section 1 data were regenerated afterwards.

**Verified (run in this session)**

- **Python:** `python3 -m unittest` ran **43 tests, OK** (32.2 s). The 9 new Section 1 data tests check:
  - sha256 hashes, relative URLs and subsets;
  - that the common state 0 is identical across presets;
  - that the stored states are solver states: re-integrating 32 particles for (A,4), (B,8), (A,0) and (B,1) matches within 1 ulp (max |Δ| 9.3e-7 at |x| ≈ 20, and 5.7e-8 at σ = 0);
  - the mean posterior (to 1e-5);
  - the contour level on an independent, offset grid with h = 0.004 (mass 0.99 ± 0.003).
- **JS–Python parity:** `node tests/parity.mjs`: **ALL PASS** over 1,760 (point, σ) pairs × 2 classes × 6 presets. Worst errors: log p 1.16e-10, vectors 1.10e-11 relative, posterior 1.73e-13, identity residual 1.96e-15 relative.
- **Browser:** `node tests/browser_smoke.mjs`: **21/21** checks pass (Playwright, Chromium 158). Puppeteer is not resolvable from the repo.
  - w = 1: the right panel's bg, pts and ov layers and its positions are identical to the left at states 0, 64 and 128.
  - Overlay toggles leave the particle layers and positions unchanged.
  - κ does not depend on w or the toggles.
  - Preset switching keeps the state index; state 0 is shared and the trajectories differ.
  - In the inspector, the identity residual is 4.97e-16 (1.65e-16 relative).
  - The selection persists while scrubbing, and clicking an empty point selects a shared coordinate.
  - The zoom toggle works, Play advances, Final reaches σ = 0, and class B loads.
  - At 390 px width there is no horizontal overflow.
  - No console errors, page errors or failed requests.
- **Screenshots** were inspected: both classes, w = 1 and 4, states 0, 90 and 128, plus the page top and the narrow layout. One fix came out of this: the first display equation overflowed the text column and was split into two lines.
- **Observed values:** E[P_0(c|x)] at the final state.

  | w | A | B |
  |---|---|---|
  | 0 | 0.5596 | 0.5456 |
  | 1 | 0.9955 | 0.9907 |
  | 2, 4, 6, 8 | 1.0000 | 1.0000 |

  In the screenshots, the w = 4 final states leave the class trunk near the shared root (where the classes overlap) largely unpopulated. This is a visual observation; it has not been quantified yet. Section 2 will measure it against the tilted density.

**Remaining**

- Phase 3 (Section 2: tilt vs actual, JS divergence; includes `validate.py` with the 128/256/512 solver convergence check), Phase 4 (Section 3), Phase 5 (integration, README results, deployment).
- Optional spec items not done: a direct-sample reference inset, and custom w.

## 2026-12-07: Cross-platform test tolerances (for running on the owner's Mac)

**Done**

- The owner's first local run (macOS, zsh) failed because my suggested commands had inline `#` comments. Interactive zsh passed them as arguments, so `git checkout` never ran. This was not a code problem. The README command blocks no longer have inline comments.
- **Problem:** three checks compared files committed from this Linux machine with values recomputed locally, bit for bit:
  - `generate_dataset.py --check`;
  - `test_matches_fresh_export` (plus the json weights in `test_per_class_identical`);
  - the stored σ levels in `test_files_and_hashes`.

  libm and LAPACK differ across platforms in the last ulp. Even on this machine, `np.power` (SIMD) and libm `pow` disagree by 1 ulp in 5 of the 128 EDM levels.
- **Fix:**
  - New `generate_dataset.compare_datasets`: keys, strings, integers and shapes must be exact, and float arrays must agree to ≤ 1e-14 · max|value|. `--check` reports "bit for bit" or the max difference.
  - Stored σ levels: rtol 1e-15.
  - `test_symmetrization_is_roundoff_only` now compares a fresh export with the raw port on the same machine.
  - Comparisons on the same machine stay bit-exact: port vs unmodified upstream `gt()`, and the state-0 particles.
  - New test `test_compare_detects_real_changes`: a 1e-12 shift in a mean, a 1e-9 relative change in a covariance, a dropped weight, a depth change, string/key changes and a 1e-13 change in a scalar are all rejected, while a 1-ulp change is accepted.

**Verified (this session)**

- **Size of platform round-off:**
  - Nudging every `randn`/`cos`/`sin` output by a random ±1–2 ulp (20 trials each) moves the exported arrays by at most 6.3e-16 normwise, against the 1e-14 tolerance.
  - Injecting 1e-15 relative noise into every score evaluation changes the re-integrated Section 1 states by at most 8.9e-12 relative. The test tolerance is 1.2e-7; the current max |re − st|/tol is 0.49 with and without the noise.
- **Default environment (Python 3.13.18, NumPy 2.5.3):**
  - `python3 -m unittest`: **44 tests OK**;
  - `generate_dataset.py --check`: bit for bit.
- **The owner's versions (Python 3.11.18, NumPy 1.26.4, SciPy 1.13.1, contourpy 1.3.0, matplotlib 3.9.2, in a venv on Linux):**
  - **44 tests OK** (30.3 s);
  - `--check`: bit for bit;
  - `node tests/parity.mjs`: ALL PASS. Worst errors: log p 1.16e-10, vectors 1.10e-11, posterior 1.73e-13, residual 1.96e-15.
- `--check` on a copy with a 1-ulp change: OK (1.91e-17). On a copy with a 1e-9 covariance change: MISMATCH, exit 1.

**Not verified**

- Nothing was run on macOS from here. The owner's local run is the real test.

**Remaining:** unchanged (Phase 3–5).
