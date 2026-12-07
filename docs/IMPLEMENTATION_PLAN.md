# Implementation plan — CFG: From Score Fields to Sampling Distributions

Status: **approved plan, implementation not started** (2026-12-07).
Source of truth: [`CFG_Visualization_Project_Spec_v2.md`](../CFG_Visualization_Project_Spec_v2.md). This plan only fixes concrete choices *within* the spec. Background from the PDFs is in [`REFERENCE_NOTES.md`](REFERENCE_NOTES.md).

## Fixed decisions (by the project owner)

- **Hosting:** repo root = site root, served by GitHub Pages from `main` / root. Add `.nojekyll`.
- **Licence:** the whole repository is under **CC BY-NC-SA 4.0** (`LICENSE`). Attribution goes in `NOTICE.md`. Upstream EDM2 code is pinned in `third_party/edm2/`.
- **Language:** the site narrative is in English.
- **Reference PDFs:** never commit them (copyright). Use `docs/REFERENCE_NOTES.md`.
- **Stack:** HTML, CSS and vanilla JS (ES modules), Canvas 2D, D3 v7.9.0, KaTeX 0.16.x. Vendor both libraries under `vendor/` with their licence files, so there are no CDN dependencies. Use Python 3 with NumPy and SciPy for offline computation (matplotlib/contourpy only for contour extraction and validation figures). There is no React, no build step and no backend.
- **Class priors:** balanced, P(A) = P(B) = 0.5 (upstream `gt('AB')` gives 0.477; document this).
- **Guidance convention:** w = 0 unconditional, w = 1 conditional, w > 1 extrapolation. Presets are {0, 1, 2, 4, 6, 8}. The default target class is A, and class B is computed too.

## Repository layout

```
index.html  style.css  .nojekyll  README.md  NOTICE.md  LICENSE  CLAUDE.md  requirements.txt
js/      math.js data.js state.js render.js colors.js charts.js section1.js section2.js section3.js main.js results.js
vendor/  d3@7.9.0/  katex@0.16.x/            (+ licence files)
python/  gt_upstream.py  generate_dataset.py  math_engine.py  sampler.py  grids.py
         fp_residual.py  precompute.py  validate.py  benchmark.py
data/    gmm.json  manifest.json  contours.json  section1/  section2/  section3/
tests/   test_dataset.py test_engine.py test_sampler.py test_fp.py   (stdlib unittest)
         parity.mjs (JS vs Python)  browser_smoke.mjs (headless browser)
validation/ results.json  report.md  figures/      (generated, never hand-edited)
docs/    REFERENCE_NOTES.md  IMPLEMENTATION_PLAN.md
third_party/edm2/  toy_example.py  LICENSE.txt  README.md   (pinned upstream, unmodified)
```

`python/gt_upstream.py` is an **adapted** port of upstream `gt()`. It keeps the NVIDIA copyright and licence header and adds a "modified by" note (NumPy only, float64, exact categorical sampling).

---

## Phase 1 — Mathematical engine and dataset

1. **Dataset (`generate_dataset.py`).** Port `gt()` line for line: seed 2, and A before B in the same RNG stream. Write `data/gmm.json`:
   - per-class normalized weights, means, full 2×2 covariances and their eigenvalues, all in float64;
   - provenance: repo, commit `4bf8162`, seed, origin and scale;
   - the coordinate convention and the class priors.

   Validate the counts (1016 per class), Σ weights = 1 per class, positive definiteness and finiteness. Optionally check parity against the pinned upstream `gt()` using CPU torch, if torch is available.
2. **Engine (`math_engine.py`).** Float64, chunked, with log-sum-exp everywhere.
   - **Core:** `mixture_eval(x, t, gmm, want_D)` returns log p, the score $s=\sum_i r_iv_i$ (with $v_i=C_i^{-1}(\mu_i-x)$) and $D=\sum_ir_i(\|v_i\|^2-\operatorname{tr}C_i^{-1})$, where $C_i=\Sigma_i+tI$. The inverses and log determinants are precomputed per $t$.
   - **Spec API:** `logDensity`, `score`, `classPosterior`, `guidanceVector`, `cfgScore`, `sampleGMM`.
     - `guidanceVector` uses the stable form $G_c=P(\bar c\mid x)(s_c-s_{\bar c})$, verified against $s_c-s_u$.
     - `cfgScore` is $s_c+(w-1)G$.
     - `sampleGMM` does exact categorical sampling with `np.random.Generator(PCG64)` and no lookup table.
   - **Unconditional density:** $p_u=\tfrac12p_A+\tfrac12p_B$ is built from the class fields. A separate direct 2032-component mixture path is kept for independent checks.
   - **Rigorous spatial culling** (needed for fine grids at low σ). Process points in spatially sorted chunks, and for each chunk take its bounding box $B$. Define:
     - $U_i$: an upper bound of $\log\pi_i\mathcal N_i$ over $B$, computed from $d_{\min}(\mu_i,B)^2/\lambda_{\max}(C_i)$;
     - $L^*=\max_jL_j$: a lower bound of $\log p$ on $B$, where each $L_j$ is computed from $d_{\max}^2/\lambda_{\min}$.

     Drop component $i$ if $U_i<L^*-50$. This keeps the relative error below 2032·e⁻⁵⁰. Validate against the un-culled evaluation.
3. **Sampler (`sampler.py`).**
   - **Schedule:** EDM schedule with σmax = 5, σmin = 0.002, ρ = 7, N = 128 nonzero points, and σ = 0 appended, giving 129 states.
   - **Integration:** $f=-\sigma\,s_{\text{CFG}}$, using Heun's method with Euler for the final step to 0 (as in spec §3.4 and upstream). Run with `multiprocessing` over particle chunks.
   - **Tilted rejection initialization:** for w ≥ 1, propose from $p_T(\cdot\mid c)$ and accept with probability $P_T(c\mid x)^{w-1}$. For w < 1, propose from $p_T$ and accept with probability $P_T(c\mid x)^w$. Work in log space and record the acceptance rate.
4. **Unit tests** (stdlib `unittest`, small 1D/2D fixtures first, then the tree):
   - the score against central finite differences;
   - ½D against a finite difference in t;
   - Δ log p against a 5-point stencil;
   - the Bayes identity $G=\nabla\log P(c\mid x)$;
   - the CFG convention (w = 0 gives $s_u$, w = 1 gives $s_c$);
   - culling on vs off;
   - posterior-based $p_u$ vs the direct mixture;
   - Heun against the closed-form single-Gaussian PF-ODE flow $x_\sigma=\mu+(x_T-\mu)\sqrt{(s^2+\sigma^2)/(s^2+T^2)}$;
   - the rejection sampler against the numerical tilt (KS test).
5. **Benchmark (`benchmark.py`).** Time culled and un-culled evaluation across σ, and project the cost of every precompute stage on *this* machine. M1 Pro reference figures: 18 ns per pair; §1 takes about 2 min single-thread; §2 at N = 20k takes about 7 min on 6 cores. Choose N_stat (20k–50k) and the §2/§3 frame density from the measured numbers. Add numba only if the full precompute would exceed about 40 min. Write `validation/benchmark.json`.

## Phase 2 — §1 Integrated Sampling Explorer

- **Data.**
  - For each class, draw one common set of **1024** points from exact $p_T(x\mid c)$ with a fixed seed.
  - For each w preset, store **all 129 solver states** as Float32 `[state, particle, xy]`, little-endian, about 1 MB per (class, w), lazily loaded. Store the exact σ per state and $\mathbb E[P_t(c\mid x)]$.
  - There is no interpolation and no morphing between presets.
- **Contours.** Compute the ground-truth 99% HDR level per class at σ = 0 numerically on a fine culled grid (h ≈ 0.0015). Extract polylines with contourpy, simplify them at sub-cell tolerance, and write `data/contours.json`. Draw the target class in orange and the other class in grey.
- **UI.**
  - **Panels.** Two HiDPI canvases with identical coordinates. The left panel is always w = 1; the right panel uses the chosen preset.
  - **Layers.** Particles in neutral dark. Trails for a fixed 150-particle subset plus the selected particle. Contours.
  - **Playback.** Play/pause, reset, final, and a scrubber over the actual states. Show σ, t = σ², the step and w.
  - **Zoom.** Auto (radius ≈ 1.7 + 3σ) or a fixed data view.
  - **Preset switching.** Switching swaps to that preset's own array at the same state index.
  - **Vector toggles.** Each toggle is independent; any combination can be shown.

    | Field | Colour |
    |---|---|
    | $s_c$ | #299765 |
    | $s_u$ | #CB6255 |
    | $G$ | #397FC5 |
    | CFG | #9865C4 |

    Arrows are computed live in `js/math.js` at the actual particle positions and σ, for 24 stable particles plus the selected one. The CFG arrow uses each panel's own w.
  - **Arrow scale.** One shared per-frame scale κ(σ), taken from the median ‖s_c‖ of the w = 1 panel's arrow particles. It is independent of w and of the toggles. Clipped tips are marked and κ is displayed. Toggles affect rendering only.
- **Inspector.**
  - **Selection.** A click picks the nearest particle within 8 px, or otherwise the clicked point. The selected ID persists while scrubbing and its trail is highlighted.
  - **Per-panel values.** Show coordinates, σ, the applied w, $P(c\mid x)$, and the components and norms of $s_c$, $s_u$, $G$ and $s_{\text{CFG}}$, plus the identity residual $\|s_{\text{CFG}}-(s_c+(w-1)G)\|$ and a tip-to-tail mini-diagram.
  - **Score vs arrow vs displacement.** Distinguish the raw score, the display arrow (κ·s) and the actual stored displacement $x_{k+1}-x_k$.
  - **Panel note.** Explain that the same particle ID sits at different positions in the two panels.
- **Acceptance.**
  - The right panel at w = 1 is identical to the left.
  - Toggles never move particles.
  - The identity residual is about 1e-16.
  - `tests/parity.mjs` passes (JS against Python).

## Phase 3 — §2 What distribution does CFG actually sample?

- **Frames.** §2 and §3 share a subset of actual solver states: every 4th state (33 frames), or every 2nd if the budget allows. σmax, σmin and 0 are always included.
- **Domains.** Each frame uses one domain for both classes, centred on the data, with half-width 1.5 + 7σ. It has 128² bins plus an overflow bin.
- **Fine quadrature (`grids.py`).** Supersample the bins s×s so that h ≤ ℓ(σ)/2, where ℓ = √(λ_min + σ²). Midpoint quadrature converges spectrally for these Gaussian-scale integrands.
  - **Per frame.** One culled pass computes log p_{A,B}, s_{A,B} and D_{A,B}. The same pass is reused by §3.
  - **Per (c, w).**
    - The tilt log-density $w\log p_c+(1-w)\log p_u$.
    - $\log Z$, by log-sum-exp with the cell areas.
    - The captured mass, which must be verified, not renormalized away.
    - The reference cell masses on the bins.
- **Matched-initialization runs.**
  - Each (c, w) gets its own rejection-sampled exact $\tilde p_T$ samples, with N_stat chosen by benchmark.
  - They use the same solver and schedule as §1.
  - Store Uint16 histograms per frame plus a 500-particle display subset.
  - Do not reuse the §1 samples.
- **Metrics.** JS divergence in nats over the bins plus the overflow bin, with zero terms by continuity. Two floors are computed:
  - a **multinomial floor**: Multinomial(N, reference masses), 32 repetitions, mean ± sd;
  - the spec's **direct-sample baseline**: independent direct GMM samples at w = 0 and w = 1 compared against the same bins.

  Every value is measured; none is hard-coded.
- **UI.**
  - **Panels.** Three aligned canvases: tilted $\tilde p$ (cell density), actual (histogram density, with an optional particle subset) and difference $\hat q-\tilde p$.
  - **Colour scales.** The first two share axes and a power-scale density normalization with a labelled colour bar. The difference uses symmetric RdBu (red = over-represented, blue = under-represented), with units and clipping disclosed.
  - **Readout.** Show the JS divergence and its floor at the current frame.
  - **Chart.** A D3 chart of JS against σ on a log axis, with σ = 0 placed explicitly. It has a current-frame marker, the w = 0/1 baselines and the floor band, and can compare presets.
  - **Note.** A one-sentence note on matched initialization.
- **Acceptance.**
  - w = 0/1 sit at the floor within the measured error.
  - At least one verified nontrivial preset is shown.
  - If the effect is weak, report that rather than inventing one.

## Phase 4 — §3 Fokker–Planck Consistency Explorer

- **Offline, on the same fine grid, per (c, w, frame).** Compute:
  - $M=\|G\|^2$;
  - the full-domain $\bar M=\sum_jm_jM_j$ (never a visible-region average);
  - $\mathcal R=\tfrac12w(1-w)(M-\bar M)$;
  - $F=\tilde p\mathcal R$;
  - $\mathcal E_{FP}=\sum_jm_j|\mathcal R_j|$;
  - the signed mean.
- **Direct evaluator (`fp_residual.py`).** Evaluate the lecture LHS term by term:

  $w(a_c-a_u)-w\,s_u\cdot G-\tfrac w2(b_c-b_u)-\tfrac{w^2}2\|G\|^2-\mathbb E_{\tilde p}[w a_c+(1-w)a_u]$

  - Here $a=\tfrac12D$ and $b=D-\|s\|^2$.
  - $p_u$ is the direct mixture.
  - The simplified $Z'/Z$ is never substituted.
- **Independent finite-difference checks** (needed because $a$ and $b$ share $D$; see the notes §6):
  - $\log Z(t\pm\varepsilon)$ on a fixed domain;
  - $\partial_t\log h$ and $\Delta\log h$ at probe points.
- **Report.** Weighted MAE, max |error| over the 99.9% tilt-HDR region, the signed mean, and the tolerance atol + rtol·Σ|terms|.
- **Refinement.** Refine the grid (h → h/2) and enlarge the domain (×1.5). Together these give a per-(c, w, frame) tolerance `tol_FP`.
- **Display assets.**
  - Per frame, 256² point-evaluated grids of log p_A, log p_B and ‖s_A − s_B‖², shared by both classes.
  - The browser derives $M_c=P(\bar c\mid x)^2\|\Delta s\|^2$ and computes R and F for any w.
  - It uses the stored $\bar M$, log Z, $\mathcal E_{FP}$ and `tol_FP`.
- **UI.**
  - **Shared controls.** Class, preset and frame are shared with §2.
  - **Equations.** Show the specialized lecture equation and the boxed simplified form. The general slide-15/16 derivation goes in `<details>`.
  - **Left panel.** M in log-scale Blues (matching the blue G arrows).
  - **Right panel.** R in RdBu, with a fixed per-σ limit across w ∈ {2, 4, 6, 8}, so w = 0/1 render neutral. A toggle switches to F (secondary view). An optional low-density render mask has a stated threshold and never affects quadrature.
  - **Inspector.**
    - Clicking selects the same coordinate in both panels.
    - It shows exact JS values of M(x), $\bar M$, ½w(1−w), R, F and $\tilde p$, with the density context.
    - Three labelled probe points (on-branch, near the shared root/overlap, off-manifold) appear in a table across w.
  - **Status.**
    - "Consistent by theory" for w ∈ {0, 1}, shown together with the measured direct-evaluator floor.
    - "Nonzero residual detected" when $\mathcal E_{FP}>$ `tol_FP`.
    - "Below numerical resolution" otherwise.
  - **Chart.** $\mathcal E_{FP}$ against σ on log-log axes for all presets, with a synchronized marker. The σ = 0 endpoint is handled explicitly.

## Phase 5 — Integration, design, documentation

- **Page structure.** One scrolling serif article typeset with KaTeX: key message → Setup (dataset render, GMM score, CFG convention) → §1 → §2 → §3 → Conclusion → Methods & Validation → References.
- **Numbers.** Every number in the text is injected from `validation/results.json` by `js/results.js`.
- **Colours.** Use one scheme everywhere:
  - orange for the target class and grey for the other class;
  - the vector colours above;
  - Purples for densities, since the CFG score arrow is purple;
  - RdBu for signed quantities;
  - Blues for M.
- **State.** A common pub/sub store holds the dataset, class, w, frames, overlays, selection and zoom. Class and w are global, and §2 and §3 share the frame. Lazy loading shows an indicator, and stale data is never drawn.
- **README.** Cover:
  - the mathematics;
  - how to use the site, with a 5-minute demo path;
  - reproducible commands;
  - **actual** timings and results, with N, h and seeds;
  - the deviations and limitations;
  - GitHub Pages steps.
- **NOTICE.** Cover:
  - the EDM2 commit, what was adapted (only `gt()`; ToyModel and training are unused), and the CC BY-NC-SA terms;
  - credits for the paper, the lecture, D3 (ISC) and KaTeX (MIT).
- **Deviations to document.**
  - Balanced prior instead of the upstream 0.477.
  - Categorical sampling instead of the lookup table.
  - Float64 parameters.
  - The §2/§3 frame subset.
  - The per-frame shared arrow scale.
  - Bounded culling.
  - The multinomial floor.
  - Out-of-scope items: custom continuous w, the Tilt→Diffuse UI, trajectory residual integration.

## Verification commands

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python python/generate_dataset.py
python python/benchmark.py
python python/precompute.py all --workers N      # resumable per (class, w); run in background
python python/validate.py                        # solver 128/256/512 convergence; w=0/1 baselines vs floor;
                                                 # direct-vs-simplified FP; logZ FD; grid/domain refinement
node tests/parity.mjs
python -m http.server 8000 &  node tests/browser_smoke.mjs   # console errors, controls, screenshots
```

Inspect screenshots for both classes, w = 1 and 4, at high and low σ, and fix issues. Report only measured results. Claim deployment only after the Pages URL has loaded.
