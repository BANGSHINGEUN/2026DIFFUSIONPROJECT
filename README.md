# Classifier-Free Guidance: From Score Fields to Sampling Distributions

An interactive scientific visual essay about classifier-free guidance (CFG). It is built on the fractal-like 2D Gaussian-mixture distribution from Karras et al., *Guiding a Diffusion Model with a Bad Version of Itself* (NeurIPS 2024), and uses exact analytical scores, so no neural networks are involved. This is a course project for *Mathematical Principles of Diffusion Models* (Fall 2026).

> Guidance specifies a score field at each time, not the distribution that sampling ends at.

**Status:** implementation in progress. No numerical results have been produced yet.

The site has three sections:

1. **How does CFG work?** An integrated sampling explorer showing trajectories together with conditional, unconditional, guidance and CFG score vectors.
2. **What distribution does CFG actually sample?** The implied tilted density compared with the actual guided PF-ODE marginal, measured by Jensen–Shannon divergence over time.
3. **Does CFG satisfy the Fokker–Planck equation?** A direct evaluation of the Lecture 6 condition (slide 16/24), with a residual heatmap and its magnitude across noise levels.

## Documents

- [Project specification (v2)](CFG_Visualization_Project_Spec_v2.md), which is the source of truth.
- [Implementation plan](docs/IMPLEMENTATION_PLAN.md).
- [Reference notes](docs/REFERENCE_NOTES.md), which condense the paper, the lecture and the upstream code.

## Licence and attribution

The repository is licensed under [CC BY-NC-SA 4.0](LICENSE). The dataset geometry is adapted from NVIDIA's [EDM2 `toy_example.py`](https://github.com/NVlabs/edm2/blob/4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc/toy_example.py) (© 2024 NVIDIA CORPORATION & AFFILIATES, CC BY-NC-SA 4.0). A pinned, unmodified copy is kept in [`third_party/edm2/`](third_party/edm2/). Full attribution will be added to `NOTICE.md`.
