// JS (js/math.js) vs Python (python/math_engine.py) parity on random points of the full tree.
// Run: node tests/parity.mjs        (needs python3 with numpy on PATH)
import { readFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { CFGEngine } from '../js/math.js';

const ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const gmm = JSON.parse(readFileSync(path.join(ROOT, 'data', 'gmm.json'), 'utf8'));
const eng = new CFGEngine(gmm);

// Deterministic points: near the data plus far tails (mulberry32 PRNG).
let seed = 12345;
const rand = () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const points = [];
for (let i = 0; i < 150; i++) points.push([rand() * 3 - 1.5, rand() * 3 - 1.5]);
for (let i = 0; i < 30; i++) points.push([rand() * 30 - 15, rand() * 30 - 15]);
for (const c of ['A', 'B']) {           // points on component means (sharp responsibilities at sigma = 0)
  const m = gmm.classes[c].means;
  for (let i = 0; i < 20; i++) points.push(m[Math.floor(rand() * m.length)].slice());
}
const sigmas = [5, 1, 0.3, 0.1, 0.03, 0.01, 0.002, 0];
const ws = [0, 1, 2, 4, 6, 8];

const ref = JSON.parse(execFileSync('python3', [path.join(ROOT, 'python', 'parity_eval.py')],
  { input: JSON.stringify({ points, sigmas, ws }), maxBuffer: 1 << 28 }).toString());

// Tolerances: log p absolute 1e-9; vectors relative to (|v| + 1/ell), ell = sqrt(1e-5 + sigma^2).
const worst = { logp: 0, vec: 0, post: 0, resid: 0 };
const vecErr = (a, b, ell) => Math.hypot(a[0] - b[0], a[1] - b[1]) / (Math.hypot(b[0], b[1]) + 1 / ell);
for (const r of ref) {
  const ell = Math.sqrt(1e-5 + r.sigma * r.sigma);
  points.forEach(([x, y], i) => {
    for (const c of ['A', 'B']) {
      const q1 = eng.query(x, y, r.sigma, c, 1);
      worst.logp = Math.max(worst.logp, Math.abs(q1.logpC - r['logp' + c][i]), Math.abs(q1.logpU - r.logpU[i]));
      worst.vec = Math.max(worst.vec, vecErr(q1.sc, r['s' + c][i], ell), vecErr(q1.su, r.sU[i], ell),
        vecErr(q1.G, r.cls[c].G[i], ell));
      worst.post = Math.max(worst.post, Math.abs(q1.posterior - r.cls[c].posterior[i]));
      for (const w of ws) {
        const q = eng.query(x, y, r.sigma, c, w);
        worst.vec = Math.max(worst.vec, vecErr(q.cfg, r.cls[c].cfg[String(w)][i], ell));
        worst.resid = Math.max(worst.resid, q.relResidual);
      }
    }
  });
}
const tol = { logp: 1e-9, vec: 1e-9, post: 1e-12, resid: 1e-13 };
const n = points.length * sigmas.length;
let ok = true;
for (const k of Object.keys(tol)) {
  const pass = worst[k] <= tol[k];
  ok &&= pass;
  console.log(`${pass ? 'PASS' : 'FAIL'}  ${k.padEnd(6)} worst ${worst[k].toExponential(2)}  (tol ${tol[k]})`);
}
console.log(`${n} point-sigma pairs x 2 classes x ${ws.length} presets; ${ok ? 'ALL PASS' : 'FAILED'}`);
process.exit(ok ? 0 : 1);
