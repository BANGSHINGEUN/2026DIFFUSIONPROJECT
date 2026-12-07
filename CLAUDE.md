# CLAUDE.md — standing instructions for this repository

The project is an interactive scientific visual essay, **"Classifier-Free Guidance: From Score Fields to Sampling Distributions"**. It is a static site for GitHub Pages and runs on exact analytical GMM scores, with no neural networks.

## Read first, in this order

1. `CFG_Visualization_Project_Spec_v2.md`: **the source of truth** (mathematics, sections, acceptance criteria).
2. `docs/IMPLEMENTATION_PLAN.md`: the approved concrete plan and its fixed decisions.
3. `docs/REFERENCE_NOTES.md`: everything needed from the copyrighted PDFs, plus locally verified facts and derivation checks.
4. `third_party/edm2/toy_example.py`: pinned upstream NVIDIA code (commit `4bf8162`). It is reference only and must never be modified.

## Fixed decisions (do not change without the owner's approval)

- **Site layout:** repo root = site root, served by Pages from `main` / root. Use relative URLs only. Add `.nojekyll`.
- **Licence:** the whole repo is under **CC BY-NC-SA 4.0**.
  - Keep the NVIDIA header in any file adapted from upstream, and add a "modified by" note.
  - Record attribution in `NOTICE.md`.
- **Language:** the site text is in English.
- **Stack:**
  - Frontend: vanilla HTML, CSS and JS (ES modules), Canvas, and D3 v7.9.0 and KaTeX 0.16.x **vendored** under `vendor/`.
  - Offline computation: Python with NumPy and SciPy.
  - Not allowed: React, build pipelines and backends.
- **Never commit** the reference PDFs (Autoguidance paper, lecture slides, project announcement).
- **Balanced class prior:** P(A) = P(B) = 0.5. The guidance convention is w = 0 unconditional, w = 1 conditional, w > 1 extrapolation.

## Working rules

- **Real computation only.** Every trajectory, vector, density, heatmap and metric must come from actual computation by scripts in `python/` or `js/math.js`. Never fabricate, interpolate-and-call-it-sampling, or hand-edit generated numbers.
- **No unexecuted claims.** Do not claim a validation passed unless the test was run in this session; report failures and inconclusive results as they are. Do not claim deployment until the Pages URL loads.
- **Document deviations.** If you deviate from the spec, record the deviation and the reason in the README "Deviations" section.
- **Measure this machine first.** Run `python python/benchmark.py` before choosing N_stat and the frame density. The M1 Pro reference is in `docs/REFERENCE_NOTES.md` §5. Scale sample counts to the measured speed rather than to assumptions.
- **Long precompute.** Run it in the background as resumable jobs, one per (class, w), so an interrupted session loses at most one job.
  - Commit the generated `data/` assets. Each file must be under 100 MB.
  - Report the total size in the README.
- **Tests.** Use stdlib `unittest`, plus Node scripts for JS parity and the headless browser smoke test.
  - For the browser, try puppeteer (Chrome for Testing), then Playwright.
  - If the network blocks both, say so explicitly and fall back to the Node tests.
- **Git.**
  - Work on a `claude/...` branch, commit in small, logical steps and push regularly so progress survives the session.
  - Merge to `main` only when the owner asks.
  - Never force-push.
- **Final summary.** End each work session with a short summary of what was done, what was verified (with the actual numbers) and what remains, both in the chat and appended to `docs/PROGRESS.md`.
