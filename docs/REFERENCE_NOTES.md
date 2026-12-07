# Reference notes (condensed from the source PDFs)

The reference PDFs (Autoguidance paper, Lecture 6 slides, project announcement) are **not** in this repository because they are copyrighted course and paper material. This file summarizes everything the implementation needs from them. The equations are transcribed, and the prose is paraphrased except for a few short quotes. When this file and `CFG_Visualization_Project_Spec_v2.md` disagree, **the spec is the source of truth**.

---

## 1. Lecture 6 — Guidance and Controllable Generation

Course: *Mathematical Principles of Diffusion Models* (Fall 2026). Slide numbers below are the printed `n/24` numbers. PDF page = slide + 4.

Lecture notation: forward process $x_t=\alpha_t x_0+\sigma_t\epsilon$. The PF-ODE is $\dot x = f(t)x-\tfrac12 g(t)^2\nabla_x\log p_t(x)$.

| Slide | Content |
|---|---|
| 3/24 | Bayes split: $\nabla\log p_t(x\mid c)=\nabla\log p_t(x)+\nabla\log p_t(c\mid x)$ (unconditional direction + guidance direction). |
| 4/24 | Conditional PF-ODE: with exact scores and exact integration from $p_T(\cdot\mid c)$ it ends at $p_0(\cdot\mid c)$. |
| 5/24 | **Guidance template:** positive potential $h_t(x;c)$, $G_t:=\nabla\log h_t$, strength $w_t\ge0$: $s_{\text{guide}}=\nabla\log p_t+w_tG_t$. Exact conditional score corresponds to $h_t=p_t(c\mid x)$, $w_t\equiv1$. CFG: $G_t$ = conditional score − unconditional score. |
| 7/24 | Classifier guidance with constant $\omega$: at each fixed $t$ the field is the score of the **tempered tilt** $\tilde p_t\propto p_t(x)\,p_t(c\mid x)^\omega$. $\omega=1$ is the exact conditional; $\omega>1$ conditions more strongly (typically more fidelity, less diversity); $0\le\omega<1$ conditions more weakly. |
| 9/24 | **CFG field:** $s_{\text{CFG}}=\nabla\log p_t(x)+\omega(\nabla\log p_t(x\mid c)-\nabla\log p_t(x)) = \omega\nabla\log p_t(x\mid c)+(1-\omega)\nabla\log p_t(x)$. With exact scores this equals $s_{\text{CG}}$. |
| 10/24 | $0\le\omega\le1$ interpolates between the two scores; $\omega>1$ extrapolates past the conditional score. **Convention: ω=0 unconditional, ω=1 conditional (no extra guidance).** The project uses $w$ for $\omega$. |
| 14/24 | **The question.** Tilted density $\tilde p^{\text{tilt}}_t(x\mid c)=\frac{1}{Z_t(c)}p_t(x)h_t(x;c)^{w_t}$, $Z_t(c)=\int p_t h_t^{w_t}dx$. For CG/CFG, $h_t=p_t(c\mid x)$ and $w_t\equiv\omega$. Integrating the guided PF-ODE from $T$ to 0 yields samples of $\tilde p_0$ **when both** hold: (i) it starts from $\tilde p_T$; (ii) the family $\{\tilde p_t\}$ satisfies the forward Fokker–Planck equation $\partial_t\tilde p+\nabla\cdot(f x\tilde p)-\tfrac12g^2\Delta\tilde p=0$. |
| 15/24 | With $\mathcal Lq:=\partial_tq+\nabla\cdot(fxq)-\tfrac12g^2\Delta q$ and $\mathcal Lp_t=0$, expanding $\log\tilde p=\log p+\log h^{w}-\log Z$: $\ \frac{\mathcal L\tilde p}{\tilde p}=\underbrace{\tfrac{\mathcal Lp}{p}}_{0}+\partial_t\log h^{w}+fx\cdot\nabla\log h^{w}-\tfrac12g^2\big(\Delta\log h^{w}+2\nabla\log p\cdot\nabla\log h^{w}+\|\nabla\log h^{w}\|^2\big)-\frac{Z_t'}{Z_t}$. The tilted family is a marginal path exactly when, for all $t,x$: $\ \partial_t\log h^{w}+fx\cdot\nabla\log h^{w}-g^2\nabla\log p\cdot\nabla\log h^{w}-\tfrac12g^2(\Delta\log h^{w}+\|\nabla\log h^{w}\|^2)-\frac{Z_t'}{Z_t}=0.$ |
| **16/24** | **"When the condition holds"** (the condition above). No guidance (ω=0) or exact CG/CFG at ω=1: the tilt is $p_t$ or $p_t(\cdot\mid c)$, both forward marginals, so it **holds**. Exact CG/CFG at any other constant ω: **not guaranteed**, except in special cases. A generic loss or schedule: not guaranteed. Where it occurs, the mismatch persists even with exact scores and exact integration, so it is in the dynamics, not the discretization. Key line (quoted): *"Guidance specifies a score field at each time, not the distribution that sampling ends at."* |
| 17/24 | Summary. At each fixed $t$, a guided field is the score of the tilt $\propto p_th_t^{w_t}$. Started from $\tilde p_T$, the guided PF-ODE follows the tilted family exactly when that family satisfies the forward FP equation. This holds with no guidance and for exact CG/CFG at ω=1. Otherwise the endpoint is not guaranteed to be $\tilde p_0$. |

**Project specialization** (spec §3.2, §6.1): heat diffusion $dx=dW$, so $f=0$, $g=1$, with time measured as **variance** $t=\sigma^2$. Then $\nabla\log p=s_u$, $\nabla\log h=G=s_c-s_u$, and $\log h^{w}=w\log h$.

---

## 2. Karras et al., *Guiding a Diffusion Model with a Bad Version of Itself* (NeurIPS 2024, arXiv:2406.02507)

- **Eq. 4–5 (guided denoiser and implied density).** $D_w(x;\sigma,c)\approx x+\sigma^2\nabla_x\log\big(p_0(x\mid c;\sigma)\,[p_1(x\mid c;\sigma)/p_0(x\mid c;\sigma)]^w\big)$. The density inside the log is the implied $p_w$. Then $\nabla\log p_w=\nabla\log p_1+(w-1)\nabla\log(p_1/p_0)$.
  - $w=0$ recovers $D_0$, $w=1$ recovers $D_1$, and $w>1$ over-emphasizes $D_1$. This is the same convention as the lecture and the spec.
  - For CFG, $D_0$ is unconditional and $D_1$ conditional. By Bayes' rule the extrapolated score is $\nabla\log p(x\mid c;\sigma)+(w-1)\nabla\log p(c\mid x;\sigma)$.
  - The paper notes (paraphrased) that $p_w(x\mid c;\sigma)$ is **not** a valid heat diffusion of $p_w(x\mid c;0)$. So the ODE does not follow that density: samples are pushed toward higher values of the implied density at each noise level.
- **Figure 1.** Fractal-like 2D distribution, two classes shown as grey and orange regions. "Approximately 99% of the probability mass is inside the shown contours."
  - (a) Ground-truth samples from the orange class.
  - (b) No guidance with a small *learned* model: outliers.
  - (c) CFG with **w = 4**: no outliers, reduced diversity.
  - (d) Naive truncation: scores multiplied by 1.40.
  - (e) Autoguidance with w = 3.
- **Figure 2.** Close-up of the Fig. 1c region at **σ_mid = 0.03**, **w = 4**.
  - Colours: learned conditional density in green, weaker unconditional density in red, ratio/score difference (guidance) in blue, ground-truth contours in orange. Score arrows are drawn at representative sample points.
  - (d)/(e) show trajectories from σ_mid to 0 without and with guidance.
- **Figure 9.** Progression at σ = 0.5, 0.25, 0.08, 0.03, 0.01. With CFG, guidance toward a higher $p_1/p_0$ pushes samples toward the top right, especially at high σ.
- **Important caveat for this project.** The outlier and mode-dropping phenomena in the paper come from **learned** models. With exact GMM scores (our setting) they are not guaranteed, and the spec forbids imposing them.
- **Appendix C — dataset.** Per class, a GMM $p_{\text{data}}(x\mid c)=\sum_i\phi_i\mathcal N(x;\mu_i,\Sigma_i)$ (Eq. 7–8).
  - Heat diffusion: $p(x\mid c;\sigma)=\sum_i\phi_i\mathcal N(x;\mu_i,\Sigma_i+\sigma^2I)$ (Eq. 9).
  - Score: $\nabla\log p=\frac{\sum_i\phi_i\mathcal N_i\,(\Sigma_i+\sigma^2I)^{-1}(\mu_i-x)}{\sum_i\phi_i\mathcal N_i}$ (Eq. 10).
  - The tree is built recursively from one main branch. Each branch has **8 anisotropic Gaussians**. There are **6 subdivisions**, with φ decaying per subdivision and lengths and orientations slightly randomized. That gives 127 × 8 = **1016 components per class** and **2032 total**.
  - The coordinates are chosen so the class-marginalized data has mean 0 and std **σ_data = 0.5** per axis.
- **Appendix C — sampling.** Standard EDM sampler, **N = 32 Heun steps** (NFE = 63), σ_min = 0.002, σ_max = 5, ρ = 7. These were chosen "much higher than what is actually needed" to avoid discretization effects. The spec uses N = 128 and requires a convergence check.
- The models (MLP, exact score matching training) are **not used** in this project.

---

## 3. Upstream code — NVlabs/edm2 `toy_example.py`

Pinned copy: `third_party/edm2/toy_example.py`, commit `4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc` ("Autoguidance release", the commit that introduced the file and is still `main` HEAD as of 2026-12-07). Licence: CC BY-NC-SA 4.0 (`third_party/edm2/LICENSE.txt`).

- **`gt(classes, device, seed=2, origin=[0.0030, 0.0325], scale=[1.3136, 1.3844])`**
  - Uses one `np.random.RandomState(seed)` stream. It builds class **A first** (root angle π/4), then class **B** (root angle 5π/4), both from the same `origin`. B's geometry therefore depends on A having consumed the stream first.
  - `recurse(depth, pos, angle)` stops at depth ≥ 7, giving depths 0–6. At each branch:
    - `dist = 0.292·0.8^depth·(randn·0.2+1)`
    - `thick = 0.2·0.8^depth/dist`
    - `size = scale·dist·0.06`
    - For `t in linspace(0.07, 0.93, 8)`: `phi = dist·0.5^depth`, `mu = (pos + dir·dist·t)·scale`, `Sigma = (dir dirᵀ + (I − dir dirᵀ)·thick²) ⊙ (size sizeᵀ)`.
  - Children are generated for `sign in [1, −1]` at `pos + dir·dist` with angle `angle + sign·0.7^depth·(randn·0.2+1)`.
  - Torch-specific parts are only `dnnlib.EasyDict` and the `GaussianMixture` wrapper. The geometry is pure NumPy, so a NumPy port is exact.
- **`GaussianMixture`**
  - Normalizes φ over the **selected** components and stores float32 buffers.
  - Samples via a 64K lookup table. The spec says to use exact categorical sampling instead.
  - `logp = log(pdf)`, not log-sum-exp, which underflows. Our engine must use log-sum-exp.
  - Therefore `gt('AB')` uses raw φ over both classes. That gives **P(A) ≈ 0.477**, not 0.5. The spec mandates 0.5/0.5 for this project, and the README must document it.
- **`do_sample(net, x_init, guidance, gnet, num_steps=32, sigma_min=0.002, sigma_max=5, rho=7)`**
  - `denoise = x + σ²·score`. Guidance is `gnet.score.lerp(net.score, w)` = $s_0+w(s_1-s_0)$.
  - `d = (x − D)/σ = −σ·score`.
  - EDM steps $\sigma_i=(\sigma_{\max}^{1/\rho}+\frac{i}{N-1}(\sigma_{\min}^{1/\rho}-\sigma_{\max}^{1/\rho}))^\rho$ with 0 appended.
  - Heun correction on every step except the last (Euler to σ = 0). The returned trajectory includes the initial state.
- **`do_plot`**
  - Initial points are `gt('A').sample(n, sigma_max)` with seed 1, i.e. exact $p_T(x\mid A)$. This matches spec §4's default initialization.
  - Contour helper: `values = −sqrt(max(logp) − logp)` with levels `[−2.12, 0]`, i.e. the region `logp ≥ max − 2.12²`. That level is upstream's visual approximation of "≈99% mass". The spec prefers numerically computed HDR contours.
  - Fill colours: unconditional `gt('AB')` in grey (fill 0.9, line 0.7), class A in orange (fill (1.0, 0.8, 0.6), line (0.8, 0.6, 0.5)).
  - Arrows: matplotlib C2 (green) for the main/conditional model, C3 (red) for the guiding/unconditional model, C0 (blue) for the ratio/difference. The spec's vector colours follow the same scheme.
  - Views: Fig. 1 is centred at (0.30, 0.30) with half-width 1.2. Fig. 2 is centred at (0.45, 1.22) with half-width 0.3, with `sample_distance = 0.045` and `sigma_max = 0.03`.
- **Not used:** `ToyModel`, `do_train`, the pretrained `.pkl` models.

---

## 4. Project announcement (course requirements)

- **Goal:** an interactive, web-based visualization of a course concept. The emphasis is conceptual understanding and instructive visualization, not SOTA or new algorithms. Simplified and analytically tractable toy models are encouraged, and training large networks is not required.
- **Must include:** meaningful interactions (parameters, initial conditions, algorithm comparison) and mathematical explanation (equations and interpretations).
- **Tools:** free choice. HTML, CSS, JS, Canvas, D3 and Plotly are all fine. GitHub Pages is recommended. The site must work in a standard browser with no installs and no authentication.
- **Generative AI** is allowed. The student must be able to explain the concepts, the implementation and the visualizations, and is responsible for correctness.
- **Final submission:**
  1. Website URL.
  2. Source code (GitHub repo recommended).
  3. A brief README covering: topic and mathematical background, how to use the visualization, key implementation details, main observations and interpretations, and references.

  No separate lengthy report is required. The final presentation is about 5 minutes; the schedule is TBA.

---

## 5. Facts verified locally (2026-12-07, before the cloud handoff)

These were measured, not assumed. Re-verify them in the implementation.

| Item | Value |
|---|---|
| NumPy port of `gt()` | 1016 components (A) + 1016 (B) |
| Class A means | x ∈ [−0.479, 1.281], y ∈ [−0.615, 1.450] |
| Class B means | x ∈ [−1.354, 0.651], y ∈ [−1.361, 0.668] |
| Per-component std (sqrt of covariance eigenvalues) | min 0.0031 (B), 0.0039 (A); max ≈ 0.023 |
| Raw φ sums | A 8.32551, B 9.12799 → upstream `gt('AB')` prior P(A) = 0.477 |
| NumPy float64 GMM eval (log-sum-exp + score), 4096 points × 2032 comps, single thread, Apple M1 Pro | 17–19 ns per (point, component) pair |

Cost projections at ~18 ns/pair (M1 Pro):
- §1 trajectories: 1024 particles × 6 presets × 2 classes × 255 evaluations ≈ 6.4 G pairs, about 2 min single-thread.
- §2 matched runs: N = 20k → about 125 G pairs, about 7 min on 6 cores.
Re-benchmark on whatever machine runs the precompute.

---

## 6. Derivation checks (re-derived independently; matches spec §6)

- **Heat-equation log form.** For any GMM under heat diffusion, $\partial_t\log p=\tfrac12(\Delta\log p+\|\nabla\log p\|^2)$.
- **Applying it to $h$.** With $\log h=\log p_c-\log p_u+\log P(c)$: $\ \partial_t\log h=\tfrac12\Delta\log h+s_u\cdot G+\tfrac12\|G\|^2$, using $\|s_c\|^2-\|s_u\|^2=2s_u\cdot G+\|G\|^2$.
- **Substituting into slide 15/16** with $f=0$, $g=1$: $\mathcal R=\tfrac{w(1-w)}2\|G\|^2-Z'/Z$. Normalization gives $Z'/Z=\tfrac{w(1-w)}2\mathbb E_{\tilde p}\|G\|^2$, so $\mathcal R=\tfrac{w(1-w)}2(\|G\|^2-\mathbb E_{\tilde p}\|G\|^2)$.
- **GMM derivatives.** Let $C_i=\Sigma_i+tI$ and $v_i=C_i^{-1}(\mu_i-x)$.
  - Component level: $\partial_t\log\mathcal N_i=\tfrac12(\|v_i\|^2-\operatorname{tr}C_i^{-1})$ and $\Delta\mathcal N_i/\mathcal N_i=\|v_i\|^2-\operatorname{tr}C_i^{-1}$.
  - Mixture level: with $D=\sum_ir_i(\|v_i\|^2-\operatorname{tr}C_i^{-1})$, $a=\partial_t\log p=\tfrac12D$ and $b=\Delta\log p=D-\|s\|^2$.
- **Caveat on "independence".** In the direct evaluator, $a$ and $b$ are built from the same $D$. That makes it an **algebraic and code check**, not a fully independent numerical one.
  - For real independence, also run **finite-difference** checks: central differences in $t$ for $\partial_t\log p_c$ and $\partial_t\log p_u$, a 5-point stencil for $\Delta$, and $[\log Z(t+\varepsilon)-\log Z(t-\varepsilon)]/2\varepsilon$ on a fixed quadrature domain.
- **The w = 1 special case.** At $w=1$ the direct evaluator reduces to $\mathcal R^{\text{direct}}=-\mathbb E_{p_c}[\partial_t\log p_c]$, which is zero only after integration. So the w = 1 control genuinely tests the quadrature.
- **Stable guidance (balanced prior).** $G_c=s_c-s_u=P(\bar c\mid x)(s_c-s_{\bar c})$ and $\|G_A\|^2=P(B\mid x)^2\|s_A-s_B\|^2$.
- **Exact tilted initialization.** Propose from $p_T(\cdot\mid c)$ and accept with probability $P_T(c\mid x)^{w-1}$ for $w\ge1$. For $w<1$, propose from $p_T$ and accept with probability $P_T(c\mid x)^w$. Expected acceptance near σ = 5 is roughly $0.5^{w-1}$, about 0.8% at w = 8, so budget proposals accordingly.
- **Tail bound for quadrature domains.** $\tilde p\le 2^{w-1}p_c$ for $w\ge1$, and $\tilde p\le 2^{w}p_u$ for $0\le w<1$ (balanced prior). Tilt tails are therefore controlled by GMM tails.
