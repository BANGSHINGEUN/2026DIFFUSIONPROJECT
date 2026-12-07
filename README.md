# Classifier-Free Guidance: From Score Fields to Sampling Distributions

An interactive scientific visual essay about classifier-free guidance (CFG). It is built on the fractal-like 2D Gaussian-mixture distribution from Karras et al., *Guiding a Diffusion Model with a Bad Version of Itself* (NeurIPS 2024), and uses exact analytical scores, so no neural networks are involved. This is a course project for *Mathematical Principles of Diffusion Models* (Fall 2026).

> Guidance specifies a score field at each time, not the distribution that sampling ends at.

**Status:** Phase 1 (mathematical engine, dataset, unit tests, benchmark) is complete. No site UI or section assets exist yet. See [`docs/PROGRESS.md`](docs/PROGRESS.md).

The site has three sections:

1. **How does CFG work?** An integrated sampling explorer showing trajectories together with conditional, unconditional, guidance and CFG score vectors.
2. **What distribution does CFG actually sample?** The implied tilted density compared with the actual guided PF-ODE marginal, measured by Jensen–Shannon divergence over time.
3. **Does CFG satisfy the Fokker–Planck equation?** A direct evaluation of the Lecture 6 condition (slide 16/24), with a residual heatmap and its magnitude across noise levels.

## Documents

- [Project specification (v2)](CFG_Visualization_Project_Spec_v2.md), which is the source of truth.
- [Implementation plan](docs/IMPLEMENTATION_PLAN.md).
- [Reference notes](docs/REFERENCE_NOTES.md), which condense the paper, the lecture and the upstream code.

## Reproducing Phase 1

```bash
python3 -m pip install -r requirements.txt
python3 python/generate_dataset.py            # writes data/gmm.json (--check verifies the committed file)
python3 -m unittest discover -s tests -v      # 34 tests
python3 python/benchmark.py                   # writes validation/benchmark.json
```

| Phase 1 output | Size |
|---|---|
| `data/gmm.json` (2 × 1016 components, float64, provenance) | 425,908 bytes; `data/` total 420 KB |

Versions used for the committed Phase 1 outputs: Python 3.13.18, NumPy 2.5.3 (OpenBLAS 0.3.34), SciPy 1.18.1, on a 4-core x86_64 Linux cloud container.

## Deviations

Deviations from the spec or the implementation plan, with reasons:

- **Balanced class prior.** P(A) = P(B) = 0.5, as the spec requires. Upstream `gt('AB')` normalizes the raw weights over both classes, which gives P(A) = 0.4770 (recorded as `upstreamCombinedPriorA` in `data/gmm.json`).
- **Float64 parameters and exact categorical sampling.** Upstream stores float32 buffers and samples components through a 64K lookup table. We keep float64 and use `Generator.choice` over the normalized weights, then a closed-form 2×2 Cholesky factor.
- **Covariance symmetrization.** Each exported covariance is replaced by (Σ + Σᵀ)/2. This changes entries by round-off only: at most 1e-15 relative, as tested.
- **Upstream parity without torch.** torch is not installed here, so the plan's optional CPU-torch parity check was replaced. `tests/test_dataset.py` instead executes the *unmodified* upstream `gt()` source, taken from `third_party/edm2/toy_example.py` via the AST, with stand-ins for `torch.device`, `dnnlib.EasyDict` and `GaussianMixture`. The port is bit-for-bit identical (`phi`, `mu`, `Sigma`, and the per-class normalized weights).
- **Evaluator formulation.** Quadratic forms are expanded around each spatial chunk's centre, so a chunk costs two small matrix products and one `exp`.
  - Results agree with a plain difference-form reference to ≤ 1e-10. Observed: ≤ 2.4e-12 absolute in log p, and ≤ 1e-11 relative in score and D at σ = 0.
  - Consequently, trajectories computed with different worker partitions agree to round-off (≤ 1e-9, tested), not bit for bit.
- **Bounded culling.** A component is skipped for a chunk only if π_i N_i(x)/p(x) < e⁻⁵⁰ is guaranteed on the chunk's bounding box. Culled and unculled results agree to ≤ 1e-11 (tested at σ ∈ {0, 0.002, 0.01, 0.03}).
- **Final solver step.** The last step to σ = 0 is Euler, as in upstream. On a single Gaussian whose narrowest axis has sd 0.003, it deviates from the exact flow by the known O(σ_min²/λ) amount (tested).

## Licence and attribution

The repository is licensed under [CC BY-NC-SA 4.0](LICENSE). The dataset geometry is adapted from NVIDIA's [EDM2 `toy_example.py`](https://github.com/NVlabs/edm2/blob/4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc/toy_example.py) (© 2024 NVIDIA CORPORATION & AFFILIATES, CC BY-NC-SA 4.0). A pinned, unmodified copy is kept in [`third_party/edm2/`](third_party/edm2/). Attribution is recorded in [`NOTICE.md`](NOTICE.md).
