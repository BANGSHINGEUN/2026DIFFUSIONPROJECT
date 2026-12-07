// Minimal shared pub/sub store. Class and w are global; section-specific keys are prefixed (s1*).
export function createStore(initial) {
  let state = { ...initial };
  const subs = new Set();
  return {
    get: () => state,
    set(patch) {
      const prev = state;
      const next = { ...state, ...patch };
      if (Object.keys(patch).every((k) => Object.is(prev[k], next[k]))) return;
      state = next;
      for (const f of subs) f(state, prev);
    },
    subscribe(f) { subs.add(f); return () => subs.delete(f); },
  };
}
