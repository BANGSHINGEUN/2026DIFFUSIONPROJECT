# CFG Interactive Visualization — Project Specification

> **Implementation brief for a Code Agent · v2**  
> Project title: **Classifier-Free Guidance: From Score Fields to Sampling Distributions**  
> Deliverable: 정적 웹사이트 (HTML/CSS/JavaScript), 재현 가능한 CPU 수치 계산 코드, 검증 결과 및 README.

## 0. 프로젝트 목표와 작업 지시

**Revision v2:** Section 1과 Section 2의 설계는 유지한다. Section 3는 강의 slide 16/24의 Fokker–Planck condition 좌변을 직접 검증하는 방식으로 교체한다. 이전 버전의 두 연산 순서 비교는 더 이상 필수 구현 대상이 아니다.

Autoguidance 논문의 2D fractal-like Gaussian mixture distribution을 공통 실험 환경으로 사용한다. CFG의 작동 원리, 실제 sampling distribution, 그리고 forward inconsistency를 하나의 interactive visual essay로 설명한다.

핵심 메시지:

> Guidance specifies a score field at each time, not the distribution that sampling ends at.

전체 스토리는 다음과 같다.

1. **How Does CFG Work?** — Gaussian-like noise에서 tree로 이동하는 particle trajectory 위에서 CFG의 score decomposition과 guidance strength의 효과를 관찰한다.
2. **What Distribution Does CFG Actually Sample?** — CFG의 implied tilted density와 실제 sampling marginal이 얼마나 다른지 측정한다.
3. **Does CFG Satisfy the Fokker–Planck Equation?** — 강의 slide 16/24의 condition 좌변을 직접 계산하고, residual heatmap과 시간별 inconsistency metric으로 forward marginal path가 유효한지 검증한다.

Section 1은 Autoguidance Figure 1–2의 기하학적 직관을 interactive하게 재구성하는 부분이며, Section 2–3이 프로젝트의 차별점이다. 새로운 CFG 알고리즘이나 SOTA 성능을 제안하지 않는다.

**중요한 구현 원칙**

- Neural network를 학습하지 않는다. 모든 기본 실험은 analytical GMM score를 사용한다.
- GPU, Python backend, 인증, 유료 API가 필요 없는 정적 사이트로 구현한다.
- 모든 trajectory, vector field, density, metric은 실제 계산 결과를 사용한다. 임의의 보간 경로, 인위적 particle 제거, 가상의 heatmap이나 divergence 수치를 사용하지 않는다.
- 5분 발표에서 조작 지연이 없도록 검증된 사전 계산 preset을 우선한다. 임의 parameter의 실시간 재계산은 선택 기능이다.
- Section 1에서 별도의 정적 score-field 페이지를 만들지 않는다. **하나의 sampling 화면에서 trajectory, particles, score/guidance arrows를 동시에 표시한다.**
- 기존 repository가 있다면 먼저 구조를 점검하고, 사용자의 기존 코드를 불필요하게 덮어쓰지 않는다.
- 아래 수학 및 acceptance criteria를 구현의 기준으로 삼는다. 작은 CPU prototype → 검증 → 전체 데이터 및 UI 확장 순서로 진행한다.

---

## 1. References and source reuse

### Primary sources

- Karras et al., *Guiding a Diffusion Model with a Bad Version of Itself*, NeurIPS 2024. [Paper](https://arxiv.org/abs/2406.02507). Figure 1–2 및 Appendix C: fractal-like GMM, score fields, guidance trajectories.
- Ho & Salimans, *Classifier-Free Diffusion Guidance*. [Paper](https://arxiv.org/abs/2207.12598).
- Course Lecture 6 — Guidance and Controllable Generation, slides 9–17: CFG, tilted density, forward Fokker–Planck consistency.
- Course Project Announcement: interactive web-based mathematical visualization; 새로운 학습 알고리즘 개발은 필수 아님.

### Official NVIDIA code

- Repository: <https://github.com/NVlabs/edm2>
- Toy example usage: <https://github.com/NVlabs/edm2/blob/main/docs/toy-help.txt>
- Source: <https://github.com/NVlabs/edm2/blob/main/toy_example.py>
- Raw source: <https://raw.githubusercontent.com/NVlabs/edm2/main/toy_example.py>
- License: <https://github.com/NVlabs/edm2/blob/main/LICENSE.txt>

`toy_example.py`의 `GaussianMixture`, `gt()`, `do_sample()`, `do_plot()`을 중심으로 확인한다. `gt()`는 CPU를 기본 device로 지원하고, `do_sample()`은 noise schedule, Heun correction 및 trajectory 저장 구조를 제공한다. `ToyModel`, `do_train()` 및 pretrained weights는 본 프로젝트에서 사용하지 않는다.

공식 코드를 직접 실행하거나 복사하기보다, 데이터 생성 및 sampling의 필요한 부분만 CPU 환경에 맞춰 활용한다. 예를 들어 clone한 repository에서 `gt('A', device=torch.device('cpu'))`, `gt('B', device=torch.device('cpu'))`, `gt('AB', device=torch.device('cpu'))`의 `phi`, `mu`, `Sigma`를 내보낼 수 있다. 정확한 component sampling은 별도로 categorical weights를 사용한다(원본의 유한 LUT를 그대로 사용할 필요는 없다).

공식 코드 재사용 및 수정 시 CC BY-NC-SA 4.0의 attribution, non-commercial, share-alike 조건을 확인하고 준수한다. 실제 사용한 upstream commit, 수정 사항 및 출처를 README/NOTICE에 기록한다. 원본 소스의 라이선스 헤더를 제거하지 않는다.

---

## 2. Technology stack and computing resources

| Component | Choice |
|---|---|
| Frontend | HTML5 + CSS + Vanilla JavaScript (ES modules) |
| Particle / arrow / trail rendering | Canvas 2D API |
| Scientific plots | D3.js (contours, axes, scales, line chart); Canvas heatmap |
| Math rendering | MathJax or KaTeX (choose one) |
| Offline numerical computation | Python 3, NumPy, SciPy |
| Optional acceleration | Numba CPU JIT, chunking, multiprocessing after benchmarking |
| Optional original dataset export | CPU-only PyTorch + upstream dependencies |
| Optional live computation | JavaScript Web Worker |
| Data format | JSON metadata and little-endian Float32 binary arrays |
| Deployment | GitHub Pages, relative asset URLs, no backend |

**GPU is not required.** Neural network training is out of scope. CPU 4–8 cores and RAM 8 GB (16 GB preferred) are reasonable initial development targets, not measured requirements. Actual runtime and memory must be benchmarked; full-resolution GMM sampling is computationally expensive.

Avoid React, Streamlit, Dash, a Node build pipeline or a Python web server in production unless a real implementation constraint justifies the change. HTML alone is insufficient for computation; JavaScript handles interactions and rendering. Python is a development-time tool only.

Local preview:

```bash
python -m http.server 8000
```

Open `http://localhost:8000/`. Use a local HTTP server rather than `file://` because modules and binary assets are loaded with `fetch()`.

Pin visualization library versions. Prefer vendored local dependencies or a tested fallback so a CDN issue does not disrupt the presentation.

---

## 3. Shared mathematical engine

### 3.1. Dataset: original fractal-like GMM

Use the ground-truth structure from NVIDIA's `gt()`:

- Seed 2; two classes A/B.
- Branch depths 0–6, 127 branches per class, 8 Gaussian components per branch.
- 1,016 components per class; 2,032 in total.
- Recursive branch length decays approximately with `0.8**depth`, with random variation. Keep the original geometry, anisotropy and component weights.
- Export each class's normalized within-class component weights, means and full 2×2 covariance matrices. Ensure the same geometry for all sections.

For the main project, explicitly choose balanced class prior `P(A)=P(B)=0.5`. This may differ from the original combined `gt('AB')`, which normalizes raw component weights over both classes. Record this choice. Optionally support original class priors later; do not silently mix priors across sections.

Start with a reduced-depth dataset for development/benchmarking if necessary. The final demo should use the original geometry if computationally practical. If a reduced version is retained, label it and document the exact component count/depth. Do not present it as the full original distribution.

Illustrative JSON contract (numbers are not real dataset parameters):

```json
{
  "seed": 2,
  "classPriors": {"A": 0.5, "B": 0.5},
  "components": [
    {
      "class": "A",
      "weight": 0.002,
      "mean": [0.12, 0.25],
      "covariance": [[0.001, 0.0003], [0.0003, 0.0005]]
    }
  ]
}
```

Include dataset provenance, class priors and coordinate convention in the actual JSON. Validate positive-definite covariances and weights summing to 1 within each class.

### 3.2. Forward diffusion and notation

Use heat diffusion, consistent with Autoguidance. Let `sigma` denote noise standard deviation, and `t = sigma**2` denote noise variance. The UI primarily displays `sigma`; the forward-consistency condition and all Fokker–Planck derivatives use variance-time `t`.

$$
x_t=x_0+\sqrt{t}\,\epsilon,\qquad \epsilon\sim\mathcal N(0,I).
$$

For class $c$:

$$
p_t(x\mid c)=\sum_i\pi_i^c\,\mathcal N(x;\mu_i^c,\Sigma_i^c+tI),\qquad
p_t(x)=\tfrac12p_t(x\mid A)+\tfrac12p_t(x\mid B).
$$

The corresponding Gaussian convolution relation is

$$
p_{t+\Delta t}=p_t*\mathcal N(0,\Delta tI).
$$

Do not confuse `t`, `sigma` or animation-frame indices. In Section 3, $\partial_t$ is the derivative with respect to noise variance $t=\sigma^2$; do not substitute a derivative with respect to noise standard deviation.

### 3.3. Analytical density and score

Let $C_i=\Sigma_i+tI$ and

$$
r_i(x,t;c)=\frac{\pi_i^c\mathcal N(x;\mu_i^c,C_i)}{p_t(x\mid c)}.
$$

Then

$$
s_c(x,t)=\nabla_x\log p_t(x\mid c)
=\sum_i r_i(x,t;c)C_i^{-1}(\mu_i^c-x).
$$

Evaluate the unconditional score $s_u=\nabla_x\log p_t(x)$ analogously, or obtain it from the two class scores using the posterior class probabilities. Use log-sum-exp, stable log posterior probabilities, precomputed covariance inverses/log determinants per noise level, and float64 for reference computations. Use chunked evaluation to control memory. Browser point queries may use JS `Number` (double precision).

Use these shared functions (names may be adjusted consistently):

```text
logDensity(x, sigma, classOrUnconditional)
score(x, sigma, classOrUnconditional)
classPosterior(x, sigma, targetClass)
guidanceVector(x, sigma, targetClass)
cfgScore(x, sigma, w, targetClass)
sampleGMM(n, sigma, classOrUnconditional, seed)
```

Guidance:

$$
G_t(x)=s_c(x,t)-s_u(x,t)=\nabla_x\log p_t(c\mid x),
$$

$$
s_{\mathrm{CFG}}(x,t;w)=s_u+wG_t=s_c+(w-1)G_t.
$$

Convention: $w=0$ unconditional, $w=1$ conditional/no extra guidance, $w>1$ extrapolation. This is the Autoguidance and lecture convention. Do not use the alternative convention where no extra guidance is $w=0$ without an explicit conversion.

### 3.4. PF-ODE solver

$$
\frac{dx_t}{dt}=-\frac12s_{\mathrm{CFG}}(x_t,t;w),\qquad
\frac{dx_\sigma}{d\sigma}=-\sigma\,s_{\mathrm{CFG}}(x_\sigma,\sigma^2;w).
$$

Integrate from high noise to zero using the EDM power-law noise schedule and Heun's method. Suggested starting defaults (verify convergence rather than treating these as fixed):

| Parameter | Initial setting |
|---|---|
| `sigma_max` | 5 |
| `sigma_min` | 0.002 |
| `rho` | 7 |
| Nonzero schedule points | 128 (compare against 256, 512 if needed) |
| Final point | Append sigma = 0 |
| Guidance presets | 0, 1, 2, 4, 6, 8 |
| Default target class | A |

For $N\ge2$ nonzero schedule points:

$$
\sigma_i=\left[\sigma_{\max}^{1/\rho}+\frac{i}{N-1}(\sigma_{\min}^{1/\rho}-\sigma_{\max}^{1/\rho})\right]^\rho,
\quad i=0,\ldots,N-1.
$$

```text
f(x, sigma) = -sigma * cfgScore(x, sigma, w, c)
h = sigma_next - sigma       # negative in reverse sampling
x_euler = x + h * f(x, sigma)
x_next = x + 0.5*h*(f(x, sigma) + f(x_euler, sigma_next))
```

Use Euler for the final step to zero, as in the official example, or the analytically well-defined direct-score form with a validated Heun final step. Never divide by zero at the terminal noise level.

Store actual solver states and noise values. If rendering interpolated positions for animation smoothness, label them as visual interpolation and compute quantitative metrics only at saved numerical states. No trajectory approximation by interpolating from an initial Gaussian point to a preselected tree endpoint.

---

## 4. Section 1 — How Does CFG Work?

### Objective

Observe how CFG changes sampling trajectories and final samples while displaying the score and guidance vectors at the particles' current locations. **Do not separate the vector field visualization from the sampling animation.**

### Layout: one synchronized Sampling Explorer

```text
How Does CFG Work?
[w preset: 0 | 1 | 2 | 4 | 6 | 8]        [Target: A / B]
[Conditional ✓] [Unconditional] [Guidance ✓] [CFG]

┌───────────────────────────┬───────────────────────────┐
│ Without guidance (w = 1)  │ With guidance (w = user)  │
│                           │                           │
│ particles + trails        │ particles + trails        │
│ + selected score arrows   │ + selected score arrows   │
│ + ground-truth contour    │ + ground-truth contour    │
│                           │                           │
└───────────────────────────┴───────────────────────────┘
[Play/Pause] [Reset] [Noise / progress slider] [Final]
[Trails toggle] [Auto zoom / manual zoom]
Selected particle: conditional / unconditional / guidance / CFG vectors
```

Both panels use the same physical coordinates, synchronized noise levels, particle IDs and initial points. A Gaussian-like noise cloud progressively becomes the tree. Draw target-class contours in orange and other-class contours in gray; use neutral dark particles and consistent colors for vector overlays. Use actual density contours (e.g., numerical HDR contours), not decorative tree strokes in lieu of data.

### Initialization and trajectory computation

- Default: draw one common set of points from exact $p_T(x\mid c)$, $T=\sigma_{\max}^2$, for all $w$. At sufficiently high noise this is approximately Gaussian. This also makes the $w=1$ panel an exact-distribution baseline in the continuous-time limit. This is consistent with the official toy plotting setup for class A.
- Optional: common Gaussian prior $\mathcal N(0,\sigma_{\max}^2I)$, clearly labeled as approximate. Do not confuse this with matched tilted initialization in Section 2.
- For each preset, integrate with $s_{\mathrm{CFG}}$; left panel always uses $w=1$. Display the current particle positions and selected trails.
- Changing a preset swaps to its separately computed trajectory array, at the same current frame. Do not morph final positions between guidance presets and call it sampling.
- Use fixed seeds by default. Class B and seed changes require actual corresponding data or recomputation. If unavailable in the MVP, disable the option explicitly rather than show class A data mislabeled.

### Vector field overlays (required)

| Toggle | Actual vector | Color |
|---|---|---|
| Conditional | $s_c$ | Green `#299765` |
| Unconditional | $s_u$ | Red `#CB6255` |
| Guidance | $G=s_c-s_u$ | Blue `#397FC5` |
| CFG | $s_c+(w-1)G$ | Purple `#9865C4` |

- Toggle buttons independently show/hide each vector type, including simultaneous overlays.
- These controls affect rendering only, not particle trajectories or solver settings.
- Evaluate vectors at actual current particle locations and current noise levels; each panel uses its own effective $w$ for the CFG arrow (left $w=1$, right selected $w$).
- Show arrows on a representative, stable subset of particles (e.g., 15–30) by default to prevent clutter. Optional spatial grid-vector overlay is not required for MVP.
- Use a shared arrow-length scale across the fields and panels at a given frame. If clipping or adaptive scaling is needed, disclose it and provide raw norms in the inspector. Never individually normalize each vector to the same length and then imply magnitude comparisons.
- Score arrows indicate increasing log density, and point in the reverse-sampling drift direction for positive noise. The forward-time derivative is $-\sigma s$. An approximate reverse step is $\sigma\,s\,|\Delta\sigma|$. Clearly distinguish raw score, scaled display arrows and actual numerical displacement. At $\sigma=0$, the ODE velocity is zero even if the score is not.

### Click-to-inspect (required)

Click a particle (or point in the plot) to display $s_c$, $s_u$, $G$, $s_{\mathrm{CFG}}$ at its exact current coordinate. Show vector addition $s_c+(w-1)G$, raw coordinates and magnitudes, and the actual applied $w$. When a particle is selected, retain its ID while scrubbing and highlight its trail. If the same ID is selected across panels, note the two current positions may differ. Comparing fields at one spatial point requires evaluation at that identical coordinate.

### Controls and minimum content

- Play/pause, reset, final-frame jump, timestep scrubber; optional zoom.
- Preset control for $w$, vector overlay toggles, particle selection.
- Show $w$, $\sigma$, current sampling step, and compact legend.
- Optional lightweight metric: class confidence $\mathbb E[p_t(c\mid x)]$, or final branch mass. Do not prioritize entropy or outlier metrics over the main animation.
- A ground-truth direct sample reference can be displayed as a small inset or contour/reference toggle; a third full animation panel is not required.

**Takeaway:** Guidance changes the sampling direction by extrapolating conditional and unconditional score vectors, which can change the allocation of probability mass. Exact scores do not guarantee the same outlier-removal mechanism as the learned-model experiments in Autoguidance. Do not artificially impose mode dropping or claim monotonic diversity loss.

**Acceptance:** The two panels agree when both use $w=1$ and the same initialization. Toggling arrows leaves positions unchanged. The selected-point vectors satisfy $s_{\mathrm{CFG}}=s_c+(w-1)G$ numerically. The plot reflects actual solver states.

---

## 5. Section 2 — What Distribution Does CFG Actually Sample?

### Objective

Compare the density whose score is used by CFG with the density transported by the guided PF-ODE. Quantify their difference in space and across noise levels.

### 5.1. Implied tilted density

For exact scores and constant $w$,

$$
s_{\mathrm{CFG}}=\nabla_x\log\tilde p_t,\qquad
\tilde p_t(x)=\frac{p_t(x\mid c)^wp_t(x)^{1-w}}{Z_t}.
$$

Use the stable log form

$$
\ell_t(x)=w\log p_t(x\mid c)+(1-w)\log p_t(x),\qquad
\log\tilde p_t=\ell_t-\log Z_t.
$$

Evaluate on a 2D grid and normalize using cell area. Select bounds and resolution appropriate to the noise scale; verify captured mass/tails and avoid hiding missing mass through renormalization. Use higher resolution near thin clean-data branches. For comparisons, use identical bins and physical domains for both densities at each noise level.

### 5.2. Actual CFG marginal and matched initialization

$$
q_t^{\mathrm{CFG}}=(\Phi^w_{T\to t})_\#\tilde p_T.
$$

**Important:** Section 1's common initial points are for trajectory comparison, not necessarily distributed as $\tilde p_T$ for every $w$. Section 2 must use its own matched-initialization run per $w$, sharing the same mathematical engine and solver schedule, not blindly reusing Section 1's samples.

To obtain exact-in-distribution initial samples from the normalized tilt without computing $Z_T$, use rejection sampling:

- If $w\ge1$, propose $x\sim p_T(x\mid c)$ and accept with probability $p_T(c\mid x)^{w-1}$.
- If $0\le w<1$, propose $x\sim p_T(x)$ and accept with probability $p_T(c\mid x)^w$.

These work by Bayes' rule. At $w=0,1$, sample directly from the corresponding GMM. Evaluate acceptance in log space when appropriate. Record RNG seed, acceptance rate, count, initialization method, solver and schedule in metadata.

Integrate each accepted set and store intermediate particles. Estimate $q_t$ with a 2D histogram at shared grid bins. Use KDE or histogram smoothing only for display, applying comparable smoothing to the reference or explicitly labeling the effect. For JS divergence compare normalized probability masses in identical bins, with an overflow bin or validated tail-mass bound. A histogram density estimate is not an analytic exact $q_t$.

### 5.3. UI and outputs (required)

```text
What Distribution Does CFG Actually Sample?
[w preset] [Noise / progress slider]

┌─────────────────┬──────────────────┬──────────────────┐
│ Tilted density  │ Actual CFG       │ Difference       │
│ formula         │ PF-ODE samples   │ actual − tilted  │
│ contour/heatmap │ density+points   │ diverging color  │
└─────────────────┴──────────────────┴──────────────────┘
JS divergence at current noise: [computed value]
[Line chart: JS divergence across the reverse process]
```

- Panels share axes, grid extent, noise level, guidance strength and density color normalization.
- Difference $\hat q_t-\tilde p_t$: red = overrepresented; blue = underrepresented; zero = neutral. Use symmetric color limits for signed differences; label units and any clipping.
- Show current noise marker on the divergence curve and optionally compare preset curves $w=0,1,4$.
- Actual panel may overlay a representative subset of saved particles.
- Add a short explanation that the initial distributions are matched so the comparison isolates the guided dynamics (up to numerical and sampling errors).

### 5.4. Quantitative metric

$$
\mathrm{JS}(P,Q)=\tfrac12\mathrm{KL}(P\parallel M)+\tfrac12\mathrm{KL}(Q\parallel M),\qquad M=(P+Q)/2.
$$

Use cell-integrated (or converged midpoint quadrature) reference probability masses and empirical histogram probabilities. Define zero-probability terms by continuity. Use natural logarithms and label the units (nats). JS divergence lies between 0 and $\log 2$.

Report finite-sample baseline error: compare independent direct GMM samples at $w=0,1$ against the same reference bins. At the initial noise level, empirical JS need not be exactly zero despite matched initialization. Use sufficient samples and/or independent seeds to distinguish observed discrepancies from this floor. Do not hard-code zero values for the controls.

**Takeaway:** An exact score at each noise level does not imply that the PF-ODE samples from its implied density at each noise level. For general $w$, disagreement may occur; its magnitude and time evolution are empirical results, not predetermined monotonic trends.

**Acceptance:** $w=0,1$ agree with reference distributions within measured numerical and finite-sample error. At least one verified nontrivial configuration is used to demonstrate mismatch; if the full GMM effect is weak, report the result and consider an explicitly labeled alternate geometry rather than fabricate a stronger effect.

---

## 6. Section 3 — Does CFG Satisfy the Fokker–Planck Equation?

### Objective

Directly evaluate the **left-hand side of the condition on Lecture 6, slide 16/24 (“When the condition holds”)**, and visualize whether it is zero. Explain the source of Section 2's distribution mismatch using the same exact-score GMM, rather than introducing another sampling experiment.

The main question is whether the family of implied tilted densities $\{\tilde p_t\}_{t\in[0,T]}$ is a valid marginal path of the **specified forward heat diffusion**. A nonzero residual anywhere rules out exact equality of the entire tilted marginal path and the guided PF-ODE marginal path, under matched initialization. It does not, by itself, guarantee a nonzero discrepancy at the final time.

**Scope change (v2):** Replace the previous “Tilt → Diffuse vs. Diffuse → Tilt” visualization with a single **Fokker–Planck Consistency Explorer**. Do not build the two-path A/B interface, Gaussian convolution comparison, or an additional-noise $\Delta t$ control in the MVP. No additional reverse sampling is needed for this section.

### 6.1. The exact condition from the lecture slide

For the general forward SDE $dx_t=f(t)x_t\,dt+g(t)\,dW_t$, define

$$
\tilde p_t(x)=\frac{p_t(x)h_t(x)^{w_t}}{Z_t},
\qquad Z_t=\int p_t(x)h_t(x)^{w_t}\,dx.
$$

The lecture's condition is $\mathcal R_t(x)=0$ for all $t,x$, where its left-hand side is

$$
\begin{aligned}
\mathcal R_t(x)={}&\partial_t\log h_t^{w_t}
+ f(t)x\cdot\nabla_x\log h_t^{w_t}\\
&-g(t)^2\nabla_x\log p_t\cdot\nabla_x\log h_t^{w_t}\\
&-\tfrac12 g(t)^2\left(\Delta_x\log h_t^{w_t}
+\|\nabla_x\log h_t^{w_t}\|^2\right)
-\frac{Z_t'}{Z_t}.
\end{aligned}
$$

Here $h_t^{w_t}$ means the power of the positive potential, so $\log h_t^{w_t}=w_t\log h_t$. The residual equals the normalized forward Fokker–Planck operator applied to the tilted density (because the original $p_t$ satisfies its forward equation):

$$
\mathcal R_t(x)=
\frac{\partial_t\tilde p_t+\nabla_x\cdot(f(t)x\tilde p_t)
-\tfrac12 g(t)^2\Delta_x\tilde p_t}{\tilde p_t}.
$$

The MVP uses heat diffusion $dx_t=dW_t$, i.e., $f(t)=0$, $g(t)=1$ with time measured as noise variance $t=\sigma^2$. For exact CFG, $h_t(x)=p_t(c\mid x)$, $w_t\equiv w$ is constant along each run, and $G_t=\nabla_x\log h_t=s_c-s_u$. Therefore the actual lecture condition used in this project is

$$
\boxed{\begin{aligned}
\mathcal R_t(x)={}&w\partial_t\log h_t
-ws_u\cdot G_t
-\tfrac{w}{2}\Delta_x\log h_t
-\tfrac{w^2}{2}\|G_t\|^2
-\frac{Z_t'}{Z_t}\\
={}&\frac{\partial_t\tilde p_t-\tfrac12\Delta_x\tilde p_t}{\tilde p_t}.
\end{aligned}}
$$

Show this specialized equation together with the lecture's conclusion on the page. The general expression may be placed in an expandable mathematical explanation. If the interface displays $\sigma$, all time derivatives in this section must still be with respect to $t=\sigma^2$, not $\sigma$. No time-dependent guidance schedule is supported in this version.

### 6.2. Analytical simplification used by the visualization

Both the conditional and unconditional densities satisfy $\partial_t p=\tfrac12\Delta_x p$. For either density, the log form is

$$
\partial_t\log p=\tfrac12\big(\Delta_x\log p+\|\nabla_x\log p\|^2\big).
$$

Since $\log h_t=\log p_t(x\mid c)-\log p_t(x)+\log P(c)$, subtraction gives

$$
\partial_t\log h_t=\tfrac12\Delta_x\log h_t+s_u\cdot G_t+\tfrac12\|G_t\|^2.
$$

Substitute into the slide expression:

$$
\mathcal R_t(x)=\frac{w(1-w)}2\|G_t(x)\|^2-\frac{Z_t'}{Z_t}.
$$

Because the tilted density is normalized, $\int \tilde p_t\mathcal R_t\,dx=0$ on the full domain (with vanishing boundary flux). Thus

$$
\frac{Z_t'}{Z_t}=\frac{w(1-w)}2\,\mathbb E_{\tilde p_t}\left[\|G_t\|^2\right].
$$

The resulting **exact algebraic form of the lecture slide's LHS** is

$$
\boxed{
\mathcal R_t(x)=\frac{w(1-w)}2\left(\|G_t(x)\|^2-\mathbb E_{\tilde p_t}[\|G_t\|^2]\right).
}
$$

This identity is exact for constant $w$, the specified heat diffusion and exact conditional/unconditional scores, subject to normalization and integrability. Evaluating the expectation on a finite numerical grid introduces quadrature/truncation error; do not call the discretized result mathematically exact.

For the browser, use this simplified expression as the default residual computation. Reuse Section 1's score engine and Section 2's tilted density engine. The forward Fokker–Planck residual without density normalization is

$$
F_t(x)=\tilde p_t(x)\mathcal R_t(x).
$$

Do not confuse $F_t$ (density per unit variance-time) with $\mathcal R_t$ (inverse variance-time). The lecture slide tests $\mathcal R_t=0$; the primary panel must display this normalized residual, not just $F_t$ or a density difference from Section 2.

### 6.3. Implementation — compute actual residual values on a grid

For each selected class, noise level and constant guidance preset:

1. Evaluate `log_p_c`, `log_p_u`, `s_c`, `s_u` on a common 2D spatial grid. Use float64 for numerical reference calculations and stable log-sum-exp; optionally cache these arrays per class/noise level. They do not depend on $w$.
2. Compute $G_t=s_c-s_u$ and $M_t(x)=\|G_t(x)\|^2$. For binary classes an algebraically equivalent stable implementation is $G_t=P(\bar c\mid x)(s_c-s_{\bar c})$, avoiding cancellation when the target posterior is very close to 1. This optimization must be verified against the score difference.
3. Compute the normalized tilted density using Section 2. For grid cell $j$ of area $a_j$, set $m_j\approx\tilde p_t(x_j)a_j$; the quadrature weights must sum to 1 after a validated normalization. Use adequate domain coverage (including tails), and refine the grid near narrow low-noise branches.
4. Compute the tilted-density expectation $\bar M_t=\sum_j m_j M_t(x_j)$. This is a global expectation over the tilted distribution, not a uniform mean over pixels or an average over the visible zoom region. Pan/zoom and masking must not change this expectation.
5. Compute the lecture residual at every grid point, and the optional density-weighted residual:

$$
\mathcal R_t(x_j)=\tfrac12 w(1-w)(M_t(x_j)-\bar M_t),
\qquad F_t(x_j)=\tilde p_t(x_j)\mathcal R_t(x_j).
$$

6. Calculate the scalar consistency metric and store it for the temporal chart:

$$
\boxed{\mathcal E_{\mathrm{FP}}(t,w)=\mathbb E_{\tilde p_t}|\mathcal R_t(x)|\approx\sum_j m_j|\mathcal R_t(x_j)|.}
$$

Use the full absolute expectation (no factor of $1/2$) consistently. The signed expectation is zero due to normalization, so it is a useful sanity check but not an inconsistency magnitude. Do not use max residual alone to measure total impact, because extremely low-density tails may have large normalized residual.

Suggested shared computation interface:

```text
computeFPResidual(logPC, logPU, scoreC, scoreU, cellAreas, w):
    logTilt = w * logPC + (1 - w) * logPU
    logZ = logsumexp(logTilt + log(cellAreas))
    logTiltDensity = logTilt - logZ
    masses = exp(logTiltDensity + log(cellAreas))
    G = scoreC - scoreU
    M = sum(G * G, axis=-1)
    meanM = sum(masses * M)
    R = 0.5 * w * (1 - w) * (M - meanM)
    F = exp(logTiltDensity) * R
    E_FP = sum(masses * abs(R))
    return {M, meanM, R, F, E_FP, signedMean: sum(masses * R)}
```

Use a common domain for $M$, $R$, $F$ and the corresponding tilt. Retain the raw numerical values for metrics and tooltips. A low-density mask may be applied to rendering of $R$ only, with a stated threshold; masked cells are not zero and must not be dropped from quadrature without a validated tail-error bound.

### 6.4. UI — one Fokker–Planck Consistency Explorer (required)

```text
Does CFG Satisfy the Fokker–Planck Equation?
[Target class: A/B] [w preset: 0 | 1 | 2 | 4 | 6 | 8]
[Noise sigma / sampling progress slider]  t = sigma²

Lecture condition: R_t(x) = 0 for all x,t
R_t = w(1−w)/2 [ ||s_c−s_u||² − E_tilt ||s_c−s_u||² ]

┌──────────────────────────────┬──────────────────────────────┐
│ Guidance magnitude           │ Fokker–Planck residual        │
│ M_t(x) = ||G_t(x)||²          │ R_t(x) — lecture LHS          │
│ [sequential heatmap]         │ [signed diverging heatmap]    │
│ ground-truth density contour │ ground-truth density contour  │
└──────────────────────────────┴──────────────────────────────┘
                     [Normalized R | Density-weighted F]
Selected position: [x,y], M(x), E_tilt[M], R(x), F(x)
Coefficient w(1−w)/2: [computed]    E_FP(t,w): [computed]
[Condition status: consistent by theory / nonzero detected / below resolution]

[Line chart: E_FP across the reverse noise schedule; current frame marker]
```

- The left panel shows the squared magnitude of the guidance vector from Section 1; the right panel shows the actual numerical value of the lecture LHS. Display ground-truth tree contours as an optional context overlay on both, with identical physical coordinates and zoom.
- Use a sequential color scale for $M_t\ge0$, and a zero-centered diverging scale for $\mathcal R_t$ or $F_t$: blue = negative, red = positive, neutral = zero. Provide numerical color-bar labels, units, and disclose clipping or adaptive scaling. Prefer a fixed comparison scale over the validated presets at a given noise level so a vanishing residual cannot look as strong as a large one. Do not independently stretch numerical noise to fill the color scale.
- Clicking either panel selects the same spatial coordinate in both. Query exact GMM scores there and use the precomputed global expectation for that class/noise/preset to compute $M_t(x)$ and $\mathcal R_t(x)$. Show the raw signed residual, local squared guidance magnitude, reference mean, and coefficient. A selected arbitrary point may have very low density; display that context. Do not silently substitute another grid coordinate or re-normalize the selected patch.
- Changing $w$ changes the coefficient and the tilted-density expectation; it does not change the unscaled $G_t$ or $M_t$ at fixed class/noise. Changing noise or class changes the underlying fields. Update both panels, metric and selected-point values consistently. Use the same supported noise levels/presets as Section 2 where possible.
- Show a simple status label based on both theory and numerical evidence. At $w=0,1$, the analytical identity guarantees $\mathcal R_t\equiv0$ for this exact-score setup; still run independent numerical validation. For other presets, display “Nonzero residual detected” only when the computed residual exceeds the documented numerical tolerance; otherwise use “Below numerical resolution at this noise level”. A zero at one point or frame is not a proof of consistency for the whole path.
- Provide $\mathcal E_{\mathrm{FP}}(t,w)$ over the saved noise schedule as a line chart, with a marker synchronized with the slider. Include $w=0,1$ baselines and at least one verified nontrivial preset (prefer $w=4$ if the observed signal is informative). The chart's axis must identify whether it represents $\sigma$, $t$, or reverse progress. If using a logarithmic noise axis, handle the zero endpoint explicitly. No assumed peak location, monotonic growth, or invented values.
- The density-weighted $F_t$ view is a secondary toggle. The default and main presentation view must be the normalized residual $\mathcal R_t$ that appears on the slide.
- No additional Gaussian-noise slider, convolution panels, or extra sampling run in the required UI. Do not add a separate page just for residuals; keep one coherent view.

### 6.5. Independent numerical verification of the lecture LHS (required offline test)

The simplified formula has exact zeros at $w=0,1$ by construction. Checking only those zeros or the centered mean is insufficient to validate the slide equation independently. Implement a second evaluation path in Python that computes the specialized lecture expression term by term using analytic GMM derivatives, without substituting the simplified residual or its expression for $Z_t'/Z_t$.

For any conditional or unconditional GMM $p$, use its mixture responsibilities $r_i$, covariance $C_i=\Sigma_i+tI$, and component score $v_i=C_i^{-1}(\mu_i-x)$. Define

$$
s=\sum_i r_i v_i,\qquad
D=\sum_i r_i\big(\|v_i\|^2-\operatorname{tr}C_i^{-1}\big).
$$

Differentiating Gaussian components with respect to variance-time and space gives

$$
a=\partial_t\log p=\tfrac12 D,\qquad
b=\Delta_x\log p=D-\|s\|^2.
$$

Compute $(a_c,b_c)$ and $(a_u,b_u)$ separately. Then

$$
\partial_t\log h_t=a_c-a_u,\qquad
\Delta_x\log h_t=b_c-b_u,\qquad G_t=s_c-s_u.
$$

Independently evaluate the logarithmic normalizer derivative using the derivative of the unnormalized log density. The constant class-prior factor in the definition with $h_t$ has zero time derivative:

$$
\frac{Z_t'}{Z_t}=\mathbb E_{\tilde p_t}\big[w a_c+(1-w)a_u\big].
$$

Use the same domain and quadrature conventions to compute this expectation. Do **not** replace this term with $\tfrac12 w(1-w)\bar M_t$ in the direct evaluator. Then calculate

$$
\mathcal R_t^{\mathrm{direct}}=
 w(a_c-a_u)-ws_u\cdot G_t-\tfrac{w}{2}(b_c-b_u)
 -\tfrac{w^2}{2}\|G_t\|^2
 -\mathbb E_{\tilde p_t}[w a_c+(1-w)a_u].
$$

Compare this with $\mathcal R_t^{\mathrm{simplified}}$ from Section 6.2 across spatial points, multiple noise levels and guidance presets (including $w=0,1,4$). Report weighted mean absolute error, maximum absolute error over a declared meaningful-density region, and the signed residual mean. Use absolute and relative tolerances that account for grid/domain error, cancellation and the magnitude of the terms; document the chosen thresholds and actual observed results.

For a further independent check, optionally evaluate $[\log Z(t+\varepsilon)-\log Z(t-\varepsilon)]/(2\varepsilon)$ with fixed sufficiently large quadrature bounds, or finite-difference the log density in space and variance-time at representative points. Use a one-sided derivative at $t=0$ if needed. This is an offline validation aid, not a required A/B convolution visualization. Refine the domain and grid independently to ensure that the numerical normalizer derivative and consistency metric converge. Test the direct formulas on a simple 1D or 2D GMM before the full tree.

### 6.6. Expected controls and interpretation

| Guidance strength | Mathematical result to check |
|---|---|
| $w=0$ | $\tilde p_t=p_t$, so $\mathcal R_t\equiv0$ |
| $w=1$ | $\tilde p_t=p_t(x\mid c)$, so $\mathcal R_t\equiv0$ |
| $w\notin\{0,1\}$ | Generally nonzero if $\|G_t(x)\|^2$ varies spatially; not guaranteed in every special case |

For $w>1$, the coefficient is negative: locations with $M_t>\bar M_t$ have negative normalized residual, and locations with $M_t<\bar M_t$ have positive residual. The tilted mean itself changes with $w$, so the magnitude of inconsistency need not grow monotonically with guidance strength. The absolute-expectation metric measures the instantaneous deviation from forward consistency, not accumulated distribution mismatch. Its value at one noise level does not establish whether the entire path is consistent.

### 6.7. Connection to Section 2's actual sampling mismatch

The guided PF-ODE marginal solves the continuity equation

$$
\partial_t q_t=\tfrac12\nabla_x\cdot(q_t\nabla_x\log\tilde p_t).
$$

If $q_t=\tilde p_t$ for every $t$, substitution yields

$$
\partial_t\tilde p_t=\tfrac12\Delta_x\tilde p_t,
\qquad \mathcal R_t(x)=0.
$$

Thus a nonzero residual rules out exact agreement throughout the marginal path, even with exact scores and exact ODE integration. Conversely, if the tilted family satisfies the forward equation throughout the time interval, and initialization is matched, the guided PF-ODE follows that family under the usual regularity and uniqueness conditions. A nonzero residual alone does not prove that the endpoint distributions must differ in every case; Section 2 provides the empirical endpoint comparison.

Optional mathematical explanation (no implementation required in the MVP): along a guided trajectory $x_t$,

$$
\frac{d}{dt}\log\frac{q_t(x_t)}{\tilde p_t(x_t)}=-\mathcal R_t(x_t).
$$

With matched initialization, the endpoint log-density ratio is $\int_0^T\mathcal R_t(x_t)\,dt$. Signed contributions may cancel. Section 2's JS divergence and Section 3's instantaneous residual magnitude need not have matching temporal peaks or monotonic trends.

**Takeaway:** Guidance defines an exact score of a tilted density at each noise level, but the tilted family is generally not a solution of the original forward Fokker–Planck equation. This is why the guided sampling marginal is not guaranteed to follow that family. The project directly visualizes the condition taught in Lecture 6, slide 16/24.

**Acceptance:** The UI displays actual computed normalized residual values (not mock data), supports the $w=0,1$ zero controls and a verified nontrivial preset, displays the squared guidance magnitude and $\mathcal E_{\mathrm{FP}}$ over noise levels, and permits point inspection. The direct lecture-LHS and simplified evaluators agree within documented numerical tolerance on the validated domain and noise levels; the signed weighted residual mean is approximately zero; metrics and heatmaps are stable under grid/domain refinement. No predetermined nonzero pattern or endpoint result is imposed. If a configuration is numerically inconclusive, report that instead of forcing a failure label.

---

## 7. Computation and performance strategy

Do not recompute a full high-resolution GMM sampling run on the main UI thread for every control change. A direct run with 10,000 particles, 2,032 components and 128 Heun steps involves roughly 5.2 billion component evaluations before optimizations. This estimate is an operation count, not a runtime benchmark.

### 7.1. Offline CPU precomputation

| Asset | Suggested initial settings |
|---|---|
| GMM parameters | Full original geometry; reduced-depth debug profile |
| $w$ presets | 0, 1, 2, 4, 6, 8 (prioritize 0, 1, 4 for first working demo) |
| Display particle count | 1,000–2,000 (prototype 256–512) |
| Statistical particle count | Start at 10,000; increase to 50,000 or adjust bins after error analysis |
| Solver schedule | 128 nonzero noise points plus zero, refine as needed |
| Stored display frames | 40–60 actual solver states, include endpoints |
| Density grids | Start at 128² or 256²; validate and refine near narrow branches |
| Section 3 | Cache conditional/unconditional log densities and scores at validated noise levels; compute and validate residuals and temporal FP metrics per preset |

Benchmark a small case first and record timings, peak memory and convergence. Use batched evaluation, precompute 2×2 inverse covariance/log determinant per component and noise level, optional Numba JIT and limited parallelism. Do not allocate a huge `[num_samples, num_components, num_steps]` tensor. For original GMM grids, evaluate in chunks; use multiscale grids with consistent physical coordinates within each comparison. Any approximation (grid interpolation, component pruning, reduced geometry) must be labeled and compared with the direct analytical reference; avoid it if accuracy is insufficient.

Section 1: shared initial points for every $w$, separate trajectory cache. Section 2: independent matched-initialization trajectory cache per $w$; share only if the initial distribution is truly the same. Section 3: reuse cached log densities/scores (and compatible tilted-density grids) to compute squared guidance magnitude, its tilted expectation, normalized/density-weighted residuals and temporal FP metrics. Precompute the validated residual chart per class/preset or compute it from cached grids. Perform the independent direct slide-LHS test offline. No extra trajectory or convolution assets are required.

### 7.2. Browser runtime

- Render particles, trails, contour/heatmap layers and arrows using Canvas; use D3 for charts, axes and controls if helpful.
- `requestAnimationFrame()` drives playback. Slider uses saved frame indices and associated exact noise values.
- Compute exact selected-point scores directly from GMM parameters in JS. For representative arrows, cache per-frame queries and/or compute asynchronously in a Web Worker if necessary. A grid overlay may be cached or optional.
- Section 2 loads density and metric assets for the selected preset and frame. Section 3 computes the simplified residual from cached score and density grids (or loads validated precomputed residuals); compute the selected-point residual with the matching global expectation. Use a worker only if the grid calculations block the UI.
- The default guidance control is **discrete presets**, with no invented continuous interpolation of trajectories or metrics. Optional custom $w$ can perform real lower-particle-count computation in a Web Worker; show loading/progress, debounce controls, discard stale results, label reduced accuracy, and retain the last validated state until new computation completes.
- Store a small manifest and lazily load binary assets per section/preset. For reference, 6 presets × 1,500 display particles × 60 frames × 2 coordinates × 4 bytes ≈ 4.32 MB for one trajectory set (excluding other classes, matched initialization runs, densities, etc.). Report actual total asset size and test load behavior.
- Use a common state object containing dataset ID, target class, selected guidance preset, frame, `sigma`, overlay flags, selected particle, and zoom. Independent section state is allowed if needed, but Section 3 must use the same class/preset/noise convention as Section 2. Never show a density or metric for a stale parameter configuration.

---

## 8. Suggested project directory and data contract

```text
cfg-visualization/
├── index.html                 # One scrollable visual essay, 3 sections
├── style.css                  # Responsive layout and typography
├── js/
│   ├── math.js                 # Stable GMM densities and analytical scores
│   ├── sampler.js              # Heun solver (if browser computation enabled)
│   ├── canvas.js               # Particles, trails, arrows, density rendering
│   ├── state.js                # Shared controls and state synchronization
│   ├── section1.js             # Integrated sampling explorer
│   ├── section2.js             # Distribution comparison and JS chart
│   ├── section3.js             # Lecture FP condition / residual explorer
│   └── worker.js               # Optional CPU computation off UI thread
├── python/
│   ├── generate_dataset.py     # Export upstream GMM or labeled debug profile
│   ├── math_engine.py          # Reference analytical density/score engine
│   ├── sampler.py              # Reference EDM / Heun solver
│   ├── precompute.py           # CLI for trajectory/grid/metric assets
│   ├── fp_residual.py          # Simplified and independent direct lecture-LHS evaluators
│   └── validate.py             # Numerical tests and benchmark report
├── data/
│   ├── gmm.json
│   ├── manifest.json           # Shapes, noise levels, domains, provenance
│   ├── section1/              # Common-initial-point trajectories per preset
│   ├── section2/              # Matched-init samples, densities, JS metrics
│   └── section3/              # FP grids, global expectations, temporal metrics
├── tests/
├── requirements.txt
├── README.md
└── NOTICE / LICENSE
```

Suggested trajectory layout: `Float32`, C-order `[frame, particle, xy]`, actual noise level stored for each frame. Preserve particle IDs across frames. For density assets record `Float32` or `Float64`, `[height, width]`, x/y coordinate bounds, cell centers/edges, spacing, row orientation, units and color scales. Record whether a grid represents density or cell probability mass. Keep full-precision calculations in Python even if rendered assets use Float32.

Manifest must record dataset profile, commit/seed, target class, class priors, $w$, initialization type, sample count, solver, noise schedule, frame indices, density estimator settings, grid bounds/resolution, normalization convention and associated asset paths. For Section 3, also record the variance-time convention, quadrature domain/resolution, global guidance-magnitude expectation, residual type/units, consistency metric convention, and validation tolerance. Use relative URLs for GitHub Pages subpaths. Do not manually edit generated numbers.

---

## 9. Numerical validation and acceptance criteria

| Test | What to verify |
|---|---|
| GMM data | Correct component counts, class weights, finite means, positive-definite covariance matrices |
| Density | Class/unconditional normalization, tail mass and numerical stability |
| Score | Analytical score vs central finite differences of log density; Python vs JS point-query parity |
| Bayes identity | $s_c-s_u$ vs numerical gradient of log posterior |
| CFG convention | $w=0$ gives $s_u$; $w=1$ gives $s_c$; vector decomposition identity |
| PF-ODE baseline | Exact matching initialization and $w=0,1$ recover reference marginals within numerical/sampling error |
| Solver convergence | Compare 128 vs 256/512 schedule points with common seeds; inspect endpoint and marginal errors |
| Section 2 mismatch | Compare empirical JS against direct-sample estimation noise; validate normalization, shared bins and tail handling |
| Section 3 consistency | Direct slide-LHS and simplified residual agree across validated presets/noise levels; both are zero within tolerance for $w=0,1$; nontrivial presets are evaluated, not assumed |
| Residual normalization | $\int F_t(x)dx\approx0$; independently verify direct normalizer derivative and absolute-expectation metric $\mathcal E_{\mathrm{FP}}$ |
| Grid convergence | Refine grid/domain, particularly at low noise; ensure apparent branch dropping or nonzero residual is not a resolution or tail-truncation artifact |
| UI and deployment | No stale assets, missing frames, fake interpolation, browser console errors or broken relative URLs; controls work on desktop browser |

Choose concrete tolerances based on scale and baseline numerical errors; record observed error, sample count, grid spacing and seed. A small 1D/two-Gaussian analytic or numerical fixture is useful before running the full tree. For the final demo, inspect plots of both classes, verify fixed comparison colors, and confirm preset switching and playback are responsive. Do not force a result to satisfy a preconceived narrative.

---

## 10. Implementation roadmap (priority order)

### Phase 1 — Mathematical core and benchmark

- [ ] Inspect the upstream `gt()` and dataset license; export reference GMM with provenance.
- [ ] Build Python analytical log-density/score, posterior, rejection sampler and Heun solver.
- [ ] Test on small GMM; run normalization, gradient and solver sanity checks.
- [ ] Benchmark reduced and full geometry; choose validated compute/data settings.
- [ ] Generate initial Section 1 data for class A and presets 0, 1, 4.

### Phase 2 — Integrated sampling explorer (first UI milestone)

- [ ] Build the static page shell and responsive Canvas panels.
- [ ] Implement synchronized sampling animation, trails and preset/frame controls.
- [ ] Add four independent vector overlays and selected-particle inspector.
- [ ] Test that both panels agree at w=1 with the same starting points.
- [ ] Expand validated presets/classes where feasible.

### Phase 3 — Distribution comparison

- [ ] Compute normalized tilt grids and matched-initialization sample sets.
- [ ] Integrate trajectories, estimate densities, calculate JS and baseline errors.
- [ ] Implement three aligned density panels and temporal JS chart.
- [ ] Validate sample/grid/solver resolution and record real numerical results.

### Phase 4 — Direct Fokker–Planck condition explorer

- [ ] Implement squared guidance magnitude and tilted-density expectation on validated common grids.
- [ ] Compute the normalized lecture residual, density-weighted residual and absolute-expectation FP metric for each class/preset/noise level.
- [ ] Implement the independent term-by-term lecture-LHS evaluator using GMM derivatives and the independent logarithmic normalizer derivative. Compare direct and simplified results and record numerical errors.
- [ ] Build two synchronized heatmap panels, point inspector, residual-type toggle, numerical status and temporal FP metric chart.
- [ ] Verify the zero controls w=0,1, nontrivial presets, quadrature convergence and UI synchronization. No Tilt→Diffuse / Diffuse→Tilt convolution UI is required.

### Phase 5 — Integration and presentation

- [ ] Optimize loading/playback, check offline/local presentation fallback.
- [ ] Provide a reproducible Python precompute CLI and validation commands in README.
- [ ] Include mathematical explanations, real observed results, known limitations and attribution.
- [ ] Test static deployment / GitHub Pages compatibility and browser UI.
- [ ] Prepare a 5-minute demo preset path.

At each phase, run the available tests and record actual outcomes. If CPU time, browser performance, grid accuracy or upstream dependencies block full implementation, deliver a working labeled reduced-profile version and explain the trade-off. Do not represent untested results as verified.

---

## 11. Five-minute presentation and MVP boundary

| Time | What to show |
|---|---|
| 0:00–0:30 | Original fractal-like GMM, exact analytical scores, no learned model |
| 0:30–2:00 | Section 1: play Gaussian-like noise→tree; toggle score/guidance arrows; change w=1→4 |
| 2:00–3:30 | Section 2: compare tilted/actual/difference and JS; use w=1 as control, then a verified nontrivial preset |
| 3:30–5:00 | Section 3: show lecture LHS, compare w=1 vs a verified nontrivial preset, point to guidance magnitude and residual heatmaps and temporal FP metric; state the conclusion |

**Out of scope for MVP:** the previous Tilt→Diffuse / Diffuse→Tilt convolution comparison and additional-noise slider, neural network training, learned-score comparison, Autoguidance sampling method, CFG++, guidance schedules, reverse SDE vs ODE, extensive branch entropy analysis, trajectory-level residual integration, high-dimensional image generation. Add only after the main three sections are correct and usable.

Final submission should include a deployed website URL if deployed, repository/source ZIP, README with mathematics, instructions, reproducibility and observed results. Do not claim deployment until a public URL has actually been verified.

## 12. Known assumptions and current status

- This file is a design/implementation specification, not a completed implementation or experimental report.
- Upstream dataset and solver source structure were checked, but a full CPU benchmark, numerical experiments on the original tree and UI implementation have not yet been performed.
- Exact-score modeling differs from the learned-model setup in the Autoguidance paper; outlier removal and mode dropping are not guaranteed.
- Balanced class priors, the proposed sample counts, grid settings, preset values, static architecture and solver settings are project choices/defaults. Tune them using validation, not by assuming the expected plots must appear.
- Section 1 intentionally uses common starting points; Section 2 intentionally uses per-preset matched tilted initialization. Keep them separate in data files and explanations.
- Section 3 directly tests the normalized Fokker–Planck condition on Lecture 6, slide 16/24 using variance-time and constant guidance strength. Its numerical implementation and direct-vs-simplified validation have not yet been performed. Nonzero residual excludes equality along the entire marginal path, not endpoint equality by itself; Section 2 is the empirical evidence for any observed endpoint mismatch.

**Start with Phase 1 and then build the integrated Section 1 Sampling Explorer.**
