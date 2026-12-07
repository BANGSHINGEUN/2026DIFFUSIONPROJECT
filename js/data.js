// Lazy, cached loading of JSON and little-endian Float32 binary assets (relative URLs only).
const cache = new Map();
const LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

function memo(key, fn) {
  if (!cache.has(key)) {
    const p = fn().catch((e) => { cache.delete(key); throw e; });
    cache.set(key, p);
  }
  return cache.get(key);
}

export function loadJSON(url) {
  return memo('json:' + url, async () => {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    return r.json();
  });
}

export function loadF32(url, expectedLength) {
  return memo('f32:' + url, async () => {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    const buf = await r.arrayBuffer();
    let arr;
    if (LITTLE_ENDIAN) {
      arr = new Float32Array(buf);
    } else {
      const dv = new DataView(buf);
      arr = new Float32Array(buf.byteLength / 4);
      for (let i = 0; i < arr.length; i++) arr[i] = dv.getFloat32(4 * i, true);
    }
    if (expectedLength !== undefined && arr.length !== expectedLength) {
      throw new Error(`${url}: expected ${expectedLength} floats, got ${arr.length}`);
    }
    return arr;
  });
}
