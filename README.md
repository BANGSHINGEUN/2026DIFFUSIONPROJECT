# Classifier-Free Guidance: From Score Fields to Sampling Distributions

An interactive scientific visual essay about classifier-free guidance (CFG). It is built on the fractal-like 2D Gaussian-mixture distribution from Karras et al., *Guiding a Diffusion Model with a Bad Version of Itself* (NeurIPS 2024), and uses exact analytical scores, so no neural networks are involved. This is a course project for *Mathematical Principles of Diffusion Models* (Fall 2026).

> Guidance specifies a score field at each time, not the distribution that sampling ends at.

**Status:**

- **Phase 1** (mathematical engine, dataset, unit tests, benchmark): complete.
- **Phase 2** (Section 1, the integrated sampling explorer): complete.
- **Sections 2 and 3:** not built yet.
- **Deployment:** the site has not been deployed.

See [`docs/PROGRESS.md`](docs/PROGRESS.md).

The site has three sections:

1. **How does CFG work?** An integrated sampling explorer showing trajectories together with conditional, unconditional, guidance and CFG score vectors.
2. **What distribution does CFG actually sample?** The implied tilted density compared with the actual guided PF-ODE marginal, measured by Jensen–Shannon divergence over time.
3. **Does CFG satisfy the Fokker–Planck equation?** A direct evaluation of the Lecture 6 condition (slide 16/24), with a residual heatmap and its magnitude across noise levels.

## Documents

- [Project specification (v2)](CFG_Visualization_Project_Spec_v2.md), which is the source of truth.
- [Implementation plan](docs/IMPLEMENTATION_PLAN.md).
- [Reference notes](docs/REFERENCE_NOTES.md), which condense the paper, the lecture and the upstream code.

## Viewing the site locally

From the repository root, run

```bash
python3 -m http.server 8000
```

and open http://localhost:8000/.

The page loads modules and binary assets with `fetch()`, so open it over HTTP rather than `file://`. Every URL is relative, and D3 and KaTeX are vendored under `vendor/`, so no CDN is needed.

**Section 1 in five steps:**

1. Press **Play** with w = 4. The cloud of noise becomes the tree.
2. Turn on the **Guidance** and **CFG** arrows.
3. Scrub to state 90 (σ ≈ 0.054). Compare the panels with the mean class posterior above each one.
4. Press **Final**. Click a particle to inspect its vectors.
5. Switch to w = 1: the two panels become identical.

## Reproducing

Run these from the repository root. They carry no inline `#` comments because zsh, the macOS default shell, does not treat `#` as a comment when you type commands interactively.

```bash
python3 -m pip install -r requirements.txt
python3 python/generate_dataset.py --check
python3 python/benchmark.py
python3 python/precompute.py all --workers 4
python3 -m unittest -v
node tests/parity.mjs
node tests/browser_smoke.mjs
```

1. Install the dependencies.
2. Verify the committed `data/gmm.json` against a fresh export. Drop `--check` to rewrite it.
3. Benchmark: writes `validation/benchmark.json`.
4. Contours, Section 1 and the manifest. This step is resumable and takes about 46 s here.
5. 44 Python tests.
6. JS engine vs Python engine.
7. Headless browser checks, with screenshots in `validation/figures/`.

**Other platforms.** The committed data were generated on Linux x86-64 (Python 3.13, NumPy 2.5.3). libm (`log` inside `RandomState.randn`, `cos`, `sin`, `pow`) and LAPACK are not bit-identical across systems, so a fresh export elsewhere can differ in the last ulp.
- Checks that compare *committed* files with values recomputed on another machine therefore allow round-off:
  - `generate_dataset.py --check` and `test_matches_fresh_export`: max |Δ| ≤ 1e-14 · max |value| per array. Even after every `randn`/`cos`/`sin` result is nudged by up to ±2 ulp, the measured difference stays below 7e-16.
  - The stored σ levels: rtol 1e-15.
  - Re-integrated trajectories: Float32 rounding. Injecting 1e-15 relative noise into every score evaluation moves the states by at most 9e-12 relative.
- Comparisons on the same machine stay bit-exact: the port vs the unmodified upstream `gt()`, and the state-0 particles.
- The full suite and parity also pass under Python 3.11.18 with NumPy 1.26.4, SciPy 1.13.1 and contourpy 1.3.0 (on Linux). They have not been run on macOS from here.

`browser_smoke.mjs` uses puppeteer if Node can resolve it, and otherwise Playwright. In this cloud environment puppeteer is not installed in the repository, so it ran with the preinstalled Playwright Chromium.

| Asset | Size |
|---|---|
| `data/gmm.json`: 2 × 1016 components, float64, with provenance | 0.43 MB |
| `data/section1/`: 2 classes × 6 presets × 129 states × 1024 particles, Float32, plus JSON metadata | 12.8 MB (1.06 MB per binary) |
| `data/contours.json`: 99% HDR loops at σ = 0 | 0.04 MB |
| `data/` total | **13.25 MB** |
| `vendor/`: KaTeX 0.16.47 and D3 7.9.0 | 1.66 MB |
| `validation/figures/`: browser-test screenshots | 3.87 MB |

Versions used for the committed outputs: Python 3.13.18, NumPy 2.5.3 (OpenBLAS 0.3.34), SciPy 1.18.1, contourpy 1.4.0, Node 22.23.5, and Chromium 158 through Playwright. The machine was a 4-core x86_64 Linux cloud container.

## Deviations

Deviations from the spec or the implementation plan, with reasons:

- **Balanced class prior.** P(A) = P(B) = 0.5, as the spec requires. Upstream `gt('AB')` normalizes the raw weights over both classes, which gives P(A) = 0.4770 (recorded as `upstreamCombinedPriorA` in `data/gmm.json`).
- **Float64 parameters and exact categorical sampling.** Upstream stores float32 buffers and samples components through a 64K lookup table. We keep float64 and use `Generator.choice` over the normalized weights, then a closed-form 2×2 Cholesky factor.
- **Covariance symmetrization.** Each exported covariance is replaced by (Σ + Σᵀ)/2. This changes entries by round-off only: at most 1e-15 relative, as tested.
- **Upstream parity without torch.** torch is not installed here, so the plan's optional CPU-torch parity check was replaced. `tests/test_dataset.py` instead executes the *unmodified* upstream `gt()` source, taken from `third_party/edm2/toy_example.py` via the AST, with stand-ins for `torch.device`, `dnnlib.EasyDict` and `GaussianMixture`. On the same machine, the port is bit-for-bit identical (`phi`, `mu`, `Sigma`). The weights in the committed `data/gmm.json` match upstream's per-class normalization exactly on the exporting machine, and within 1e-14 (normwise) on other platforms. See *Other platforms* above.
- **Evaluator formulation.** Quadratic forms are expanded around each spatial chunk's centre, so a chunk costs two small matrix products and one `exp`.
  - Results agree with a plain difference-form reference to ≤ 1e-10. Observed: ≤ 2.4e-12 absolute in log p, and ≤ 1e-11 relative in score and D at σ = 0.
  - Consequently, trajectories computed with different worker partitions agree to round-off (≤ 1e-9, tested), not bit for bit.
- **Bounded culling.** A component is skipped for a chunk only if π_i N_i(x)/p(x) < e⁻⁵⁰ is guaranteed on the chunk's bounding box. Culled and unculled results agree to ≤ 1e-11 (tested at σ ∈ {0, 0.002, 0.01, 0.03}).
- **Final solver step.** The last step to σ = 0 is Euler, as in upstream. On a single Gaussian whose narrowest axis has sd 0.003, it deviates from the exact flow by the known O(σ_min²/λ) amount (tested).

- **Posteriors from log-odds.** Both engines compute P(A|x) and P(B|x) from d = log(π_A p_A) − log(π_B p_B), not as exp(log(π_c p_c) − log p_u).
  - The latter loses about 1e-13 absolute where |log p| ≈ 10³ (off the data at small σ). That made P(A) + P(B) drift from 1, giving the CFG identity residual 1.3e-12 relative. With log-odds it is 2e-15.
  - Section 1 data were regenerated after this change.
- **Section 1 arrow scale.** For each frame and class, κ(σ) is chosen so that the median ‖s_c‖ of the 24 arrow particles in the left (w = 1) panel is drawn at 5% of the auto-zoom diameter, 2·(1.7 + 3σ).
  - κ depends only on σ and the class, not on w, the toggles or the zoom mode.
  - Arrows longer than 2.5× that length are clipped and marked with a bar, and the clipped count is shown.
- **Section 1 identity residual.** The inspector computes s_CFG = s_u + w(s_c − s_u) (lecture form, with the direct difference) and compares it with s_c + (w − 1)G, where G is the stable P(c̄|x)(s_c − s_c̄). The two are computed along different code paths, so the residual is not zero by construction.
- **KaTeX 0.16.47.** This is the latest 0.16.x on npm on 2026-12-07; the plan allows any 0.16.x. Both libraries come from npm tarballs, because jsDelivr is blocked here (see `vendor/README.md`).
- **Browser test driver.** The plan prefers puppeteer with Chrome for Testing. puppeteer is not a repository dependency, so the test ran on Playwright. The test supports both.

## Licence and attribution

The repository is licensed under [CC BY-NC-SA 4.0](LICENSE). The dataset geometry is adapted from NVIDIA's [EDM2 `toy_example.py`](https://github.com/NVlabs/edm2/blob/4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc/toy_example.py) (© 2024 NVIDIA CORPORATION & AFFILIATES, CC BY-NC-SA 4.0). A pinned, unmodified copy is kept in [`third_party/edm2/`](third_party/edm2/). Attribution is recorded in [`NOTICE.md`](NOTICE.md).
