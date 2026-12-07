// Entry point: load the manifest, dataset and contours, typeset math, start the explorers.
import { createStore } from './state.js';
import { loadJSON } from './data.js';
import { CFGEngine } from './math.js';
import { initSection1 } from './section1.js';

function typeset(root = document) {
  const katex = window.katex;
  if (!katex) return;
  for (const el of root.querySelectorAll('.tex, .texd')) {
    if (el.dataset.typeset) continue;
    katex.render(el.textContent, el, { displayMode: el.classList.contains('texd'), throwOnError: false });
    el.dataset.typeset = '1';
  }
}

async function main() {
  typeset();
  const status = document.getElementById('load-status');
  try {
    const manifest = await loadJSON('data/manifest.json');
    const [gmm, contours] = await Promise.all([loadJSON(manifest.dataset.path), loadJSON(manifest.contours)]);
    const engine = new CFGEngine(gmm);
    const store = createStore({
      cls: manifest.defaultClass,
      w: 4,
      s1Frame: 0,
      s1Playing: false,
      s1Overlays: { cond: true, uncond: false, guid: true, cfg: false },
      s1Trails: true,
      s1Zoom: 'auto',
      s1Selection: null,
    });
    const s1 = initSection1({ root: document.getElementById('s1'), store, manifest, engine, contours });
    window.__cfgDebug = { store, engine, manifest, section1: s1 };
    status.hidden = true;
  } catch (e) {
    status.hidden = false;
    status.textContent = `Failed to load data (${e.message}). Serve the folder over HTTP, e.g. python -m http.server.`;
    throw e;
  }
}

main();
