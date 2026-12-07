// Section 1 — Integrated Sampling Explorer.
// Two synchronized panels (left w = 1, right w = selected preset) showing STORED solver states only.
// Vectors are exact scores computed live by js/math.js at the particles' current positions and sigma.
import { VEC, TARGET, OTHER, PARTICLE, TRAIL, SELECTED, SELECTED_TRAIL } from './colors.js';
import { View, setupCanvas, clear, drawLoops, drawArrow, fmt } from './render.js';
import { loadF32, loadJSON } from './data.js';
import { norm, other } from './math.js';

const FIELDS = [
  { key: 'cond', q: 'sc', label: 'Conditional', tex: 's_c' },
  { key: 'uncond', q: 'su', label: 'Unconditional', tex: 's_u' },
  { key: 'guid', q: 'G', label: 'Guidance', tex: 'G' },
  { key: 'cfg', q: 'cfg', label: 'CFG', tex: 's_{\\mathrm{CFG}}' },
];
const PICK_RADIUS_PX = 8;
const STEP_MS = 60;            // playback: one stored state per 60 ms
const ARROW_FRAC = 0.05;       // median conditional arrow = 5% of the auto-view diameter
const CLIP_FACTOR = 2.5;       // arrows longer than 2.5x that are clipped (marked)

export function autoRadius(sigma) { return 1.7 + 3 * sigma; }

export function initSection1({ root, store, manifest, engine, contours, katex }) {
  const m1 = manifest.section1;
  const sigmas = manifest.schedule.sigmas;
  const NS = m1.nStates, NP = m1.nParticles;
  const trailIds = m1.trailIds, arrowIds = m1.arrowIds;
  const $ = (sel) => root.querySelector(sel);
  const $$ = (sel) => Array.from(root.querySelectorAll(sel));

  const panels = ['left', 'right'].map((name) => {
    const el = $(`.s1-panel[data-panel="${name}"]`);
    return { name, el, bg: el.querySelector('canvas.bg'), pts: el.querySelector('canvas.pts'),
      ov: el.querySelector('canvas.ov'), ctx: {}, view: null, traj: null };
  });
  let size = 0;
  let current = null;            // {c, w, left: {pos, meta}, right: {pos, meta}} for the displayed config
  let lastFrameInfo = null;      // for the debug hook / tests
  let requestId = 0;

  // ---------------------------------------------------------------- data
  function getTraj(c, w) {
    const f = m1.files[c][String(w)];
    return Promise.all([loadF32(f.bin, NS * NP * 2), loadJSON(f.meta)]).then(([pos, meta]) => ({ pos, meta }));
  }

  async function ensureData() {
    const { cls, w } = store.get();
    if (current && current.c === cls && current.w === w) return;
    const id = ++requestId;
    root.dataset.ready = 'loading';
    $('.s1-loading').hidden = false;
    try {
      const [left, right] = await Promise.all([getTraj(cls, 1), getTraj(cls, w)]);
      const now = store.get();
      if (id !== requestId || now.cls !== cls || now.w !== w) return;   // stale: a newer request exists
      current = { c: cls, w, left, right };
      $('.s1-loading').hidden = true;
      root.dataset.ready = 'true';
      scheduleRender();
    } catch (e) {
      if (id === requestId) {
        $('.s1-loading').hidden = false;
        $('.s1-loading').textContent = `Could not load data: ${e.message}`;
        root.dataset.ready = 'error';
      }
    }
  }

  const posAt = (traj, k, id) => {
    const o = (k * NP + id) * 2;
    return [traj.pos[o], traj.pos[o + 1]];
  };

  // ---------------------------------------------------------------- layout
  function layout() {
    const wrap = $('.s1-panels');
    const avail = wrap.clientWidth;
    const two = avail >= 640;
    const s = Math.floor(Math.min(520, two ? (avail - 24) / 2 : avail));
    if (s === size) return;
    size = s;
    for (const p of panels) {
      p.el.querySelector('.stack').style.width = `${s}px`;
      p.el.querySelector('.stack').style.height = `${s}px`;
      for (const k of ['bg', 'pts', 'ov']) p.ctx[k] = setupCanvas(p[k], s);
    }
    scheduleRender();
  }

  // ---------------------------------------------------------------- rendering
  let rafPending = false;
  function scheduleRender() {
    if (rafPending) return;
    rafPending = true;
    requestAnimationFrame(() => { rafPending = false; render(); });
  }

  function makeView(sigma) {
    const st = store.get();
    const R = st.s1Zoom === 'auto' ? autoRadius(sigma) : autoRadius(0);
    return new View(0, 0, R, size);
  }

  function selectionPoint(panel, k) {
    const sel = store.get().s1Selection;
    if (!sel) return null;
    if (sel.type === 'particle') return posAt(panel.traj, k, sel.id);
    return [sel.x, sel.y];
  }

  function render() {
    if (!current || !size) return;
    const st = store.get();
    const k = st.s1Frame;
    const sigma = sigmas[k];
    const c = current.c;
    const view = makeView(sigma);
    panels[0].traj = current.left;
    panels[1].traj = current.right;
    panels[0].wEff = 1;
    panels[1].wEff = current.w;

    // Arrow scale kappa(sigma): from the LEFT (w = 1) panel's arrow particles only, so it does not depend
    // on the selected w or on which overlays are visible.
    const qL = arrowIds.map((id) => { const [x, y] = posAt(current.left, k, id); return engine.query(x, y, sigma, c, 1); });
    const med = median(qL.map((q) => norm(q.sc)));
    const targetLen = ARROW_FRAC * 2 * autoRadius(sigma);          // data units
    const kappa = med > 0 ? targetLen / med : 0;
    const maxLenPx = CLIP_FACTOR * targetLen * view.k;
    const qR = arrowIds.map((id) => { const [x, y] = posAt(current.right, k, id); return engine.query(x, y, sigma, c, current.w); });
    let nClipped = 0;

    panels.forEach((p, pi) => {
      p.view = view;
      // background: other class first (grey), then target (orange)
      const bg = p.ctx.bg;
      clear(bg, size);
      bg.fillStyle = '#ffffff';
      bg.fillRect(0, 0, size, size);
      drawLoops(bg, view, contours.classes[other(c)].loops, OTHER.fill, OTHER.line, 1);
      drawLoops(bg, view, contours.classes[c].loops, TARGET.fill, TARGET.line, 1.2);

      // particles + trails (this layer never depends on overlay toggles or the selection)
      const pts = p.ctx.pts;
      clear(pts, size);
      if (st.s1Trails && k > 0) {
        pts.strokeStyle = TRAIL;
        pts.lineWidth = 1;
        pts.beginPath();
        for (const id of trailIds) {
          let [x, y] = posAt(p.traj, 0, id);
          pts.moveTo(view.px(x), view.py(y));
          for (let j = 1; j <= k; j++) { [x, y] = posAt(p.traj, j, id); pts.lineTo(view.px(x), view.py(y)); }
        }
        pts.stroke();
      }
      pts.fillStyle = PARTICLE;
      pts.beginPath();
      const base = k * NP * 2;
      for (let i = 0; i < NP; i++) {
        const X = view.px(p.traj.pos[base + 2 * i]), Y = view.py(p.traj.pos[base + 2 * i + 1]);
        if (X < -3 || Y < -3 || X > size + 3 || Y > size + 3) continue;
        pts.moveTo(X + 1.6, Y);
        pts.arc(X, Y, 1.6, 0, 2 * Math.PI);
      }
      pts.fill();

      // overlay: selection trail + marker, then arrows
      const ov = p.ctx.ov;
      clear(ov, size);
      const sel = st.s1Selection;
      if (sel && sel.type === 'particle') {
        ov.strokeStyle = SELECTED_TRAIL;
        ov.lineWidth = 1.6;
        ov.beginPath();
        for (let j = 0; j <= k; j++) {
          const [x, y] = posAt(p.traj, j, sel.id);
          if (j === 0) ov.moveTo(view.px(x), view.py(y)); else ov.lineTo(view.px(x), view.py(y));
        }
        ov.stroke();
      }
      const sp = selectionPoint(p, k);
      if (sp) {
        ov.strokeStyle = SELECTED;
        ov.lineWidth = 1.5;
        ov.beginPath();
        ov.arc(view.px(sp[0]), view.py(sp[1]), 5.5, 0, 2 * Math.PI);
        ov.stroke();
      }
      const qs = (pi === 0 ? qL : qR).slice();
      const where = arrowIds.map((id) => posAt(p.traj, k, id));
      if (sp) { qs.push(engine.query(sp[0], sp[1], sigma, c, p.wEff)); where.push(sp); }
      for (const f of FIELDS) {
        if (!st.s1Overlays[f.key]) continue;
        qs.forEach((q, i) => {
          const v = q[f.q];
          const [x, y] = where[i];
          const clipped = drawArrow(ov, view.px(x), view.py(y), kappa * v[0] * view.k, -kappa * v[1] * view.k,
            VEC[f.key], maxLenPx, i === qs.length - 1 && sp ? 2.2 : 1.6);
          if (clipped) nClipped++;
        });
      }

      const meta = p.traj.meta;
      p.el.querySelector('.s1-w').textContent = String(p.wEff);
      p.el.querySelector('.s1-mp').textContent = meta.meanPosterior[k].toFixed(4);
    });

    // readouts
    $('.s1-sigma').textContent = fmt(sigma, 4);
    $('.s1-t').textContent = fmt(sigma * sigma, 4);
    $('.s1-step').textContent = `${k} / ${NS - 1}`;
    $('.s1-kappa').textContent = fmt(kappa, 3);
    $('.s1-clipped').textContent = String(nClipped);
    $('.s1-cls').textContent = c;
    $$('.s1-cls-name').forEach((e) => { e.textContent = c; });
    const slider = $('.s1-slider');
    if (Number(slider.value) !== k) slider.value = String(k);
    $('.s1-sigma0-note').hidden = sigma !== 0;
    lastFrameInfo = { frame: k, sigma, c, w: current.w, kappa, medianCondScore: med, clipped: nClipped };
    renderInspector(k, sigma, kappa);
  }

  // ---------------------------------------------------------------- inspector
  function renderInspector(k, sigma, kappa) {
    const sel = store.get().s1Selection;
    const box = $('.s1-inspector');
    if (!sel) {
      box.querySelector('.s1-insp-empty').hidden = false;
      box.querySelector('.s1-insp-body').hidden = true;
      lastInspector = null;
      return;
    }
    box.querySelector('.s1-insp-empty').hidden = true;
    box.querySelector('.s1-insp-body').hidden = false;
    box.querySelector('.s1-insp-what').textContent = sel.type === 'particle'
      ? `particle #${sel.id} (its position differs between the panels)`
      : `the point (${fmt(sel.x, 5)}, ${fmt(sel.y, 5)}) — the same coordinate in both panels`;
    lastInspector = {};
    panels.forEach((p) => {
      const col = box.querySelector(`.s1-insp-col[data-panel="${p.name}"]`);
      const [x, y] = selectionPoint(p, k);
      const q = engine.query(x, y, sigma, current.c, p.wEff);
      lastInspector[p.name] = q;
      col.querySelector('.s1-i-w').textContent = String(p.wEff);
      col.querySelector('.s1-i-pos').textContent = `(${fmt(x, 6)}, ${fmt(y, 6)})`;
      col.querySelector('.s1-i-post').textContent = fmt(q.posterior, 6);
      const rows = FIELDS.map((f) => {
        const v = q[f.q];
        return `<tr><th><span class="sw" style="background:${VEC[f.key]}"></span>${f.label}</th>` +
          `<td>${fmt(v[0])}</td><td>${fmt(v[1])}</td><td>${fmt(norm(v))}</td><td>${fmt(kappa * norm(v), 3)}</td></tr>`;
      }).join('');
      col.querySelector('tbody').innerHTML = rows;
      col.querySelector('.s1-i-res').textContent = `${fmt(q.residual, 2)} (relative ${fmt(q.relResidual, 2)})`;
      const dispEl = col.querySelector('.s1-i-disp');
      if (sel.type === 'particle' && k < NS - 1) {
        const a = posAt(p.traj, k, sel.id), b = posAt(p.traj, k + 1, sel.id);
        const d = [b[0] - a[0], b[1] - a[1]];
        const h = sigma - sigmas[k + 1];
        const eul = [sigma * h * q.cfg[0], sigma * h * q.cfg[1]];
        dispEl.innerHTML = `stored step to state ${k + 1}: x<sub>k+1</sub> − x<sub>k</sub> = (${fmt(d[0], 3)}, ${fmt(d[1], 3)}), ` +
          `|·| = ${fmt(norm(d), 3)}<br>Euler estimate σ<sub>k</sub>(σ<sub>k</sub> − σ<sub>k+1</sub>) s<sub>CFG</sub> = ` +
          `(${fmt(eul[0], 3)}, ${fmt(eul[1], 3)}), |·| = ${fmt(norm(eul), 3)}`;
      } else if (sel.type === 'particle') {
        dispEl.textContent = 'Final state (σ = 0): there is no further step.';
      } else {
        dispEl.textContent = 'A clicked point is not a particle, so there is no stored displacement.';
      }
      drawMini(col.querySelector('canvas.s1-mini'), q, p.wEff);
    });
  }
  let lastInspector = null;

  function drawMini(canvas, q, w) {
    const S = 160;
    const ctx = setupCanvas(canvas, S);
    clear(ctx, S);
    const step = [(w - 1) * q.G[0], (w - 1) * q.G[1]];
    const pts = [[0, 0], q.sc, q.cfg, q.su];
    const R = Math.max(...pts.map((v) => norm(v)), 1e-300);
    const k = 0.42 * S / R;
    const ox = S / 2, oy = S / 2;
    ctx.strokeStyle = '#ddd';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(0, oy); ctx.lineTo(S, oy); ctx.moveTo(ox, 0); ctx.lineTo(ox, S); ctx.stroke();
    const big = 1e9;
    drawArrow(ctx, ox, oy, q.sc[0] * k, -q.sc[1] * k, VEC.cond, big, 2);
    drawArrow(ctx, ox + q.sc[0] * k, oy - q.sc[1] * k, step[0] * k, -step[1] * k, VEC.guid, big, 2);
    drawArrow(ctx, ox, oy, q.cfg[0] * k, -q.cfg[1] * k, VEC.cfg, big, 1.4);
  }

  // ---------------------------------------------------------------- interaction
  function onClick(p, ev) {
    if (!current || !p.view) return;
    const rect = p.ov.getBoundingClientRect();
    const px = ev.clientX - rect.left, py = ev.clientY - rect.top;
    const k = store.get().s1Frame;
    let best = -1, bestD = PICK_RADIUS_PX;
    const base = k * NP * 2;
    for (let i = 0; i < NP; i++) {
      const d = Math.hypot(p.view.px(p.traj.pos[base + 2 * i]) - px, p.view.py(p.traj.pos[base + 2 * i + 1]) - py);
      if (d <= bestD) { bestD = d; best = i; }
    }
    if (best >= 0) store.set({ s1Selection: { type: 'particle', id: best } });
    else { const [x, y] = p.view.toData(px, py); store.set({ s1Selection: { type: 'point', x, y } }); }
  }
  panels.forEach((p) => p.ov.addEventListener('click', (ev) => onClick(p, ev)));

  $$('.s1-wbtn').forEach((b) => b.addEventListener('click', () => store.set({ w: Number(b.dataset.w) })));
  $$('.s1-cbtn').forEach((b) => b.addEventListener('click', () => store.set({ cls: b.dataset.c, s1Selection: null })));
  $$('.s1-ovbtn').forEach((b) => b.addEventListener('click', () => {
    const o = { ...store.get().s1Overlays };
    o[b.dataset.ov] = !o[b.dataset.ov];
    store.set({ s1Overlays: o });
  }));
  $('.s1-trails').addEventListener('click', () => store.set({ s1Trails: !store.get().s1Trails }));
  $('.s1-zoom').addEventListener('click', () => store.set({ s1Zoom: store.get().s1Zoom === 'auto' ? 'fixed' : 'auto' }));
  $('.s1-play').addEventListener('click', () => {
    const st = store.get();
    if (!st.s1Playing && st.s1Frame >= NS - 1) store.set({ s1Frame: 0 });
    store.set({ s1Playing: !store.get().s1Playing });
  });
  $('.s1-reset').addEventListener('click', () => store.set({ s1Playing: false, s1Frame: 0 }));
  $('.s1-final').addEventListener('click', () => store.set({ s1Playing: false, s1Frame: NS - 1 }));
  $('.s1-clear').addEventListener('click', () => store.set({ s1Selection: null }));
  const slider = $('.s1-slider');
  slider.max = String(NS - 1);
  slider.addEventListener('input', () => store.set({ s1Playing: false, s1Frame: Number(slider.value) }));

  let lastTick = 0;
  function tick(ts) {
    const st = store.get();
    if (!st.s1Playing) return;
    if (ts - lastTick >= STEP_MS) {
      lastTick = ts;
      if (st.s1Frame >= NS - 1) { store.set({ s1Playing: false }); return; }
      store.set({ s1Frame: st.s1Frame + 1 });
    }
    requestAnimationFrame(tick);
  }

  function syncButtons(st) {
    $$('.s1-wbtn').forEach((b) => b.setAttribute('aria-pressed', String(Number(b.dataset.w) === st.w)));
    $$('.s1-cbtn').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.c === st.cls)));
    $$('.s1-ovbtn').forEach((b) => b.setAttribute('aria-pressed', String(!!st.s1Overlays[b.dataset.ov])));
    $('.s1-trails').setAttribute('aria-pressed', String(st.s1Trails));
    $('.s1-zoom').textContent = st.s1Zoom === 'auto' ? 'Zoom: auto' : 'Zoom: fixed';
    $('.s1-zoom').setAttribute('aria-pressed', String(st.s1Zoom === 'auto'));
    $('.s1-play').textContent = st.s1Playing ? 'Pause' : 'Play';
    $('.s1-play').setAttribute('aria-pressed', String(st.s1Playing));
  }

  store.subscribe((st, prev) => {
    syncButtons(st);
    if (st.cls !== prev.cls || st.w !== prev.w) ensureData();
    if (st.s1Playing && !prev.s1Playing) { lastTick = 0; requestAnimationFrame(tick); }
    scheduleRender();
  });

  window.addEventListener('resize', layout);
  syncButtons(store.get());
  layout();
  ensureData();

  // Debug/test hook (read-only views of what is displayed).
  return {
    info: () => ({ ...lastFrameInfo, ready: root.dataset.ready }),
    inspector: () => lastInspector,
    positions: (panelName, k) => {
      const p = panels.find((q) => q.name === panelName);
      const kk = k ?? store.get().s1Frame;
      return Array.from(p.traj.pos.subarray(kk * NP * 2, (kk + 1) * NP * 2));
    },
    canvases: (panelName) => {
      const p = panels.find((q) => q.name === panelName);
      return { bg: p.bg, pts: p.pts, ov: p.ov };
    },
  };
}

function median(a) {
  const s = a.slice().sort((x, y) => x - y);
  const n = s.length;
  return n % 2 ? s[(n - 1) / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
}
