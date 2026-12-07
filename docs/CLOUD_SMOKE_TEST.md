# Cloud smoke test results

- **Date:** 2026-12-07
- **Session branch:** `claude/cloud-smoke-test-e2azvk`. The session assigned this branch, so it was used instead of `claude/smoke-test`.
- **Scope:** environment check only. Nothing from `docs/IMPLEMENTATION_PLAN.md` was implemented.

## 1. Environment

| Item | Result |
|---|---|
| Kernel | `Linux vm 6.18.44-fc-v1300 #1 SMP PREEMPT_DYNAMIC x86_64 GNU/Linux` |
| OS | Ubuntu 24.04.5 LTS |
| CPUs (`nproc`) | 4 |
| Memory | 15 GiB total, no swap |
| Disk (`df -h .`) | `/dev/vda 252G 8.8G 61G 13% /` |
| Python | 3.13.18 |
| pip | 24.0 (system, `/usr/lib/python3/dist-packages`) |
| numpy / scipy (before install) | **Failed:** `ModuleNotFoundError: No module named 'scipy'` |
| matplotlib / contourpy (before install) | **Failed:** `ModuleNotFoundError: No module named 'matplotlib'` |
| Node / npm | v22.23.5 / 10.9.9 |
| Browsers | `/usr/bin/google-chrome` is on PATH. `~/.cache/ms-playwright` has `chromium-1243` and `chromium_headless_shell-1243`. `/opt/pw-browsers` holds the preinstalled Playwright Chromium. |
| Pre-set env var | `PUPPETEER_EXECUTABLE_PATH=/usr/bin/google-chrome` |

## 2. Python dependencies

`python3 -m pip install -r requirements.txt` **succeeded** (from PyPI). It installed:

| Package | Version |
|---|---|
| numpy | 2.5.3 (already present) |
| scipy | 1.18.1 |
| matplotlib | 3.11.2 |
| contourpy | 1.4.0 |
| Also installed | kiwisolver 1.5.1, fonttools 4.69.1, cycler 0.12.1 |

NumPy here links OpenBLAS 0.3.34 (Haswell kernel).

These versions are newer than the local reference set (numpy 1.26.4, scipy 1.13.1, matplotlib 3.9.2, Python 3.11.7). Pin them, or record them in `validation/results.json`, when the precompute is run.

## 3. Network reachability

| URL | HTTP | Note |
|---|---|---|
| https://pypi.org/simple/numpy/ | 200 | OK |
| https://registry.npmjs.org/d3 | 200 | OK |
| https://registry.npmjs.org/katex | 200 | OK |
| https://raw.githubusercontent.com/NVlabs/edm2/main/LICENSE.txt | 200 | OK |
| https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.txt | 000 | **Blocked by the agent proxy** (connect rejected, 403: host not allowed) |
| https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css | 000 | **Blocked by the agent proxy** (connect rejected, 403) |
| https://storage.googleapis.com/chrome-for-testing-public/ | 403 | **Not a proxy block.** GCS itself answered `AccessDenied`, because anonymous bucket listing is not allowed. The host is reachable. |
| https://playwright.azureedge.net/ | 000 | **Blocked by the agent proxy** (connect rejected, 403) |

**Vendoring check:** `npm pack d3@7.9.0 katex@0.16.11` succeeded and produced `d3-7.9.0.tgz` (234 kB) and `katex-0.16.11.tgz` (1.48 MB). D3 and KaTeX can therefore be vendored from the npm tarballs even though jsDelivr is blocked. The tarballs were downloaded to the scratchpad, not the repository.

The CC BY-NC-SA 4.0 legal code cannot be fetched from creativecommons.org. The repository already has a `LICENSE`, so this only matters if the text has to be fetched again.

## 4. Headless browser

The test ran in a temporary directory outside the repository; no `node_modules` was added to the repo.

- **puppeteer 26.0.0: works.** `npm i puppeteer` succeeded, and a headless launch to `about:blank` succeeded (`HeadlessChrome/158.0.0.0`, browser `Chrome/158.0.8127.88`).
  - Puppeteer used the preinstalled `/usr/bin/google-chrome`, which `PUPPETEER_EXECUTABLE_PATH` points to. It did not download Chrome for Testing: `~/.cache/puppeteer` does not exist.
  - Whether a Chrome for Testing download would succeed was not tested separately.
- **Playwright (preinstalled): works.** `chromium.launch()` reached `about:blank` (browser 158.0.8127.88).
  - `npx playwright install chromium` was not needed. It was also not run, because the environment instructions forbid reinstalling Playwright.
  - Its CDN, `playwright.azureedge.net`, is blocked by the proxy anyway.

## 5. CPU micro-benchmark

The script is the one in `docs/CLOUD_SMOKE_TEST_PROMPT.md` §6: float64 GMM log-sum-exp plus score over 4096 points × 2032 components. It was run 3 times:

| Run | Single process (ns/pair) | `Pool(4)` effective (ns/pair) |
|---|---|---|
| 1 | 59.87 | 16.81 |
| 2 | 63.69 | 16.75 |
| 3 | 59.20 | 16.21 |
| **Median** | **≈ 60** | **≈ 16.7** |

- **Single process:** about 3.3× slower than the M1 Pro reference (17–19 ns/pair; 18 is used below).
- **4-process pool:** the effective throughput (≈ 16.7 ns/pair) is about 1.6× below the M1 Pro 6-core estimate (18 / 6 ≈ 3 ns/pair), which makes this machine roughly 5.6× slower in total throughput.
- **Parallel scaling:** about 3.6× on 4 processes, which is near-linear.

## 6. Projected precompute wall time

The projections take the pair counts from `docs/REFERENCE_NOTES.md` §5 and apply the measured rates.

| Job | Pairs | M1 Pro (reference) | This machine, single process (60 ns) | This machine, `Pool(4)` (16.7 ns) |
|---|---|---|---|---|
| §1 trajectories | ≈ 6.4 G | ≈ 2 min, single thread | ≈ 6.4 min | ≈ 1.8 min |
| §2 matched runs (N = 20k) | ≈ 125 G | ≈ 7 min, 6 cores | ≈ 2.1 h | ≈ 35 min |
| **Total** | ≈ 131 G | ≈ 9 min | ≈ 2.2 h | **≈ 37 min** |

These figures cover the GMM evaluation only. I/O, the metrics and overhead come on top, so plan for about 45–60 min with 4 workers.

## 7. Verdict

**(a) Python precompute: yes.**
- NumPy, SciPy and Matplotlib install from PyPI.
- There are 4 cores with near-linear pool scaling.
- The full precompute projects to about 40 minutes of compute with `Pool(4)`, which fits in background resumable jobs (one per (class, w)).

**(b) Vendoring D3/KaTeX: yes, via the npm registry.**
- `npm pack` of the pinned versions succeeds.
- jsDelivr and creativecommons.org are blocked by the proxy, so the CDN URLs cannot be the source.

**(c) Headless browser tests: yes.**
- Puppeteer runs against the preinstalled Google Chrome 158, and Playwright runs with its preinstalled Chromium.
- Neither needs a browser download. The Playwright CDN is blocked, and the Chrome for Testing download was not exercised.
