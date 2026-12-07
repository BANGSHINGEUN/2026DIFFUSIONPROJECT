// Exact analytical GMM engine for browser point queries (JS Number = IEEE double).
// Mirrors python/math_engine.py (checked by tests/parity.mjs). No DOM access: importable from Node.
//
// Conventions: heat diffusion with noise variance t = sigma^2,
//   p_t(x|c) = sum_i pi_i N(x; mu_i, Sigma_i + t I),  p_t(x) = P(A) p_t(x|A) + P(B) p_t(x|B),
//   G_c = s_c - s_u = grad log P_t(c|x) = P_t(cbar|x) (s_c - s_cbar),
//   s_CFG = s_u + w (s_c - s_u) = s_c + (w - 1) G_c   (w = 0 unconditional, w = 1 conditional).

const LOG_2PI = Math.log(2 * Math.PI);

export class Mixture {
  constructor(weights, means, covariances) {
    const K = weights.length;
    this.K = K;
    this.logw = new Float64Array(K);
    this.mx = new Float64Array(K);
    this.my = new Float64Array(K);
    this.sxx = new Float64Array(K);
    this.sxy = new Float64Array(K);
    this.syy = new Float64Array(K);
    for (let i = 0; i < K; i++) {
      this.logw[i] = Math.log(weights[i]);
      this.mx[i] = means[i][0];
      this.my[i] = means[i][1];
      this.sxx[i] = covariances[i][0][0];
      this.sxy[i] = covariances[i][0][1];
      this.syy[i] = covariances[i][1][1];
    }
    this._cache = new Map();
    this._L = new Float64Array(K);
    this._vx = new Float64Array(K);
    this._vy = new Float64Array(K);
  }

  // Per-component inverse covariance (ia, ib; ib, ic) and log normalizer lc for C = Sigma + t I.
  params(t) {
    let p = this._cache.get(t);
    if (p) return p;
    const K = this.K;
    p = { ia: new Float64Array(K), ib: new Float64Array(K), ic: new Float64Array(K), lc: new Float64Array(K) };
    for (let i = 0; i < K; i++) {
      const a = this.sxx[i] + t, b = this.sxy[i], c = this.syy[i] + t;
      const det = a * c - b * b;
      p.ia[i] = c / det;
      p.ib[i] = -b / det;
      p.ic[i] = a / det;
      p.lc[i] = this.logw[i] - LOG_2PI - 0.5 * Math.log(det);
    }
    if (this._cache.size > 400) this._cache.clear();
    this._cache.set(t, p);
    return p;
  }

  // log p_t(x), score s = sum_i r_i C_i^{-1} (mu_i - x) and D = sum_i r_i (|v_i|^2 - tr C_i^{-1}).
  eval(x, y, t, wantD = false) {
    const p = this.params(t);
    const { ia, ib, ic, lc } = p;
    const K = this.K, L = this._L, VX = this._vx, VY = this._vy;
    let m = -Infinity;
    for (let i = 0; i < K; i++) {
      const dx = this.mx[i] - x, dy = this.my[i] - y;
      const vx = ia[i] * dx + ib[i] * dy;
      const vy = ib[i] * dx + ic[i] * dy;
      VX[i] = vx;
      VY[i] = vy;
      const l = lc[i] - 0.5 * (dx * vx + dy * vy);
      L[i] = l;
      if (l > m) m = l;
    }
    let Z = 0, sx = 0, sy = 0, D = 0;
    for (let i = 0; i < K; i++) {
      const e = Math.exp(L[i] - m);
      Z += e;
      sx += e * VX[i];
      sy += e * VY[i];
      if (wantD) D += e * (VX[i] * VX[i] + VY[i] * VY[i] - ia[i] - ic[i]);
    }
    const out = { logp: m + Math.log(Z), s: [sx / Z, sy / Z] };
    if (wantD) out.D = D / Z;
    return out;
  }
}

function logaddexp(a, b) {
  const m = Math.max(a, b);
  if (m === -Infinity) return -Infinity;
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}

export const other = (c) => (c === 'A' ? 'B' : 'A');
export const norm = (v) => Math.hypot(v[0], v[1]);
const add = (a, b) => [a[0] + b[0], a[1] + b[1]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const scale = (k, a) => [k * a[0], k * a[1]];

export class CFGEngine {
  constructor(gmmJson) {
    const mk = (c) => {
      const d = gmmJson.classes[c];
      return new Mixture(d.weights, d.means, d.covariances);
    };
    this.mix = { A: mk('A'), B: mk('B') };
    this.prior = { A: gmmJson.classPriors.A, B: gmmJson.classPriors.B };
    this.logPrior = { A: Math.log(this.prior.A), B: Math.log(this.prior.B) };
  }

  // Both class fields at one point. sigma is the noise standard deviation (t = sigma^2).
  fields(x, y, sigma, wantD = false) {
    const t = sigma * sigma;
    return { t, A: this.mix.A.eval(x, y, t, wantD), B: this.mix.B.eval(x, y, t, wantD) };
  }

  // Everything the explorer shows at one point, for target class c and guidance w.
  query(x, y, sigma, c, w) {
    const f = this.fields(x, y, sigma);
    const cb = other(c);
    const la = this.logPrior.A + f.A.logp;
    const lb = this.logPrior.B + f.B.logp;
    const lse = logaddexp(la, lb);
    // Posteriors from the log-odds d (not exp(la - lse)): avoids the absolute rounding error of the
    // large-magnitude lse (|log p| ~ 1e3 off the data at small t), so P(A) + P(B) = 1 to rounding.
    const d = la - lb;
    const P = { A: 1 / (1 + Math.exp(-d)), B: 1 / (1 + Math.exp(d)) };
    const sc = f[c].s, sbar = f[cb].s;
    const su = add(scale(P.A, f.A.s), scale(P.B, f.B.s));
    const G = scale(P[cb], sub(sc, sbar));          // stable form of grad log P(c|x)
    const Gdiff = sub(sc, su);                       // direct difference s_c - s_u
    const cfg = add(su, scale(w, Gdiff));            // lecture form s_u + w (s_c - s_u)
    const cfgIdentity = add(sc, scale(w - 1, G));    // s_c + (w - 1) G with the stable G
    const residual = norm(sub(cfg, cfgIdentity));
    const mag = Math.max(norm(sc), norm(su), norm(cfg), 1e-300);
    return {
      x, y, sigma, t: f.t, c, w,
      logpC: f[c].logp, logpBar: f[cb].logp, logpU: lse,
      posterior: P[c], posteriorBar: P[cb],
      sc, su, G, Gdiff, cfg, cfgIdentity,
      residual, relResidual: residual / mag,
    };
  }

  logDensity(x, y, sigma, cls) {
    const f = this.fields(x, y, sigma);
    if (cls === 'u') return logaddexp(this.logPrior.A + f.A.logp, this.logPrior.B + f.B.logp);
    return f[cls].logp;
  }

  score(x, y, sigma, cls) {
    const f = this.fields(x, y, sigma);
    if (cls !== 'u') return f[cls].s;
    const q = this.query(x, y, sigma, 'A', 0);
    return q.su;
  }

  classPosterior(x, y, sigma, c) { return this.query(x, y, sigma, c, 1).posterior; }
  guidanceVector(x, y, sigma, c) { return this.query(x, y, sigma, c, 1).G; }
  cfgScore(x, y, sigma, w, c) { return this.query(x, y, sigma, c, w).cfg; }
}
