# Cloud smoke test (run this before any implementation work)

**Purpose:** confirm that a Claude Code cloud session on this repository can do the work in `docs/IMPLEMENTATION_PLAN.md`. Do **not** implement anything from the plan in this session.

## Steps

1. Read `CLAUDE.md`. Do not modify `main`. Work on the branch `claude/smoke-test`. If the session has already assigned its own branch, use that one and report its name.
2. **Environment.** Record the output of each of these (if a command fails, record the error):
   ```bash
   uname -a; cat /etc/os-release 2>/dev/null | head -3
   nproc; free -h 2>/dev/null || true; df -h . | tail -1
   python3 --version; python3 -m pip --version
   python3 -c "import numpy, scipy; print('numpy', numpy.__version__, 'scipy', scipy.__version__)"
   python3 -c "import matplotlib, contourpy; print('matplotlib', matplotlib.__version__, 'contourpy', contourpy.__version__)"
   node --version; npm --version
   which google-chrome chromium chromium-browser 2>/dev/null; ls ~/.cache/ms-playwright 2>/dev/null
   ```
3. **Python dependencies.** Run `python3 -m pip install -r requirements.txt` and record whether it succeeded and which versions it installed.
4. **Network reachability.** For each URL, record the HTTP status and note whether a proxy or allowlist blocked it:
   ```bash
   for u in https://pypi.org/simple/numpy/ \
            https://registry.npmjs.org/d3 \
            https://registry.npmjs.org/katex \
            https://raw.githubusercontent.com/NVlabs/edm2/main/LICENSE.txt \
            https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.txt \
            https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css \
            https://storage.googleapis.com/chrome-for-testing-public/ \
            https://playwright.azureedge.net/ ; do
     printf '%s  ' "$u"; curl -s -o /dev/null -w '%{http_code}\n' --max-time 15 "$u"; done
   ```
5. **Headless browser.** In a temporary directory *outside* the repository, try `npm i puppeteer` (it downloads Chrome for Testing) and launch a headless page for `about:blank`. If that fails, try `npx --yes playwright install chromium`. Record which approach worked, if any. Do not add `node_modules` to the repository.
6. **CPU micro-benchmark.** Use the same operation as the real engine: a float64 GMM log-sum-exp plus score over 4096 points × 2032 components with random parameters of the right scale. Report the ns per (point, component) pair for (a) a single process and (b) a `multiprocessing.Pool(nproc)` throughput run. The M1 Pro reference is 17–19 ns/pair single-thread. Script:
   ```python
   import numpy as np, time, os
   from multiprocessing import Pool
   rng = np.random.default_rng(0); K = 2032
   mu = rng.uniform(-1.3, 1.4, (K, 2)); A = rng.normal(size=(K, 2, 2)) * 0.01
   S = A @ A.transpose(0, 2, 1) + 1e-5 * np.eye(2); phi = np.full(K, 1.0 / K)
   def ev(x, sig=0.03):
       C = S + sig**2 * np.eye(2); det = C[:, 0, 0]*C[:, 1, 1] - C[:, 0, 1]**2
       ia, ib, ic = C[:, 1, 1]/det, -C[:, 0, 1]/det, C[:, 0, 0]/det
       lc = np.log(phi) - np.log(2*np.pi) - 0.5*np.log(det)
       dx = mu[None, :, 0] - x[:, None, 0]; dy = mu[None, :, 1] - x[:, None, 1]
       vx = ia*dx + ib*dy; vy = ib*dx + ic*dy; L = lc - 0.5*(dx*vx + dy*vy)
       m = L.max(1, keepdims=True); E = np.exp(L - m); Z = E.sum(1)
       return m[:, 0] + np.log(Z), (E*vx).sum(1)/Z, (E*vy).sum(1)/Z
   def job(seed):
       x = np.random.default_rng(seed).normal(size=(4096, 2)); t = time.perf_counter()
       for _ in range(5): ev(x)
       return time.perf_counter() - t
   if __name__ == '__main__':
       dt = job(1) / 5; print('single: %.2f ns/pair' % (dt / (4096*K) * 1e9))
       n = os.cpu_count(); t = time.perf_counter()
       with Pool(n) as p: p.map(job, range(n))
       wall = time.perf_counter() - t
       print('pool(%d): %.2f ns/pair effective' % (n, wall / (5*n*4096*K) * 1e9))
   ```
7. **Record the results.** Write everything to `docs/CLOUD_SMOKE_TEST.md`, then commit and **push the branch**. The file must contain:
   - the date, the environment table and the dependency results;
   - the network table and the browser result;
   - the benchmark numbers;
   - a projected wall time for the full precompute, using the M1 Pro projections in `docs/REFERENCE_NOTES.md` §5 scaled by the measured speed ratio;
   - a one-paragraph verdict: can this environment run (a) the Python precompute, (b) vendoring D3/KaTeX, and (c) the headless browser tests?
8. **Reply in chat.** Give a 5-line summary: pushed branch name, CPU count and benchmark, network blocks, browser availability, and the verdict.
