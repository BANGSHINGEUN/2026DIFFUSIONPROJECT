"""Reference values for tests/parity.mjs (JS engine vs Python engine).

Reads JSON from stdin: {"points": [[x, y], ...], "sigmas": [...], "ws": [...]}
Writes JSON to stdout: for every sigma and class c in {A, B}, per-point log p (A, B, u), scores,
posterior, stable guidance and CFG score for each w, from python/math_engine.py (float64).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import math_engine as me  # noqa: E402


def main():
    req = json.load(sys.stdin)
    ds = me.load_dataset()
    x = np.asarray(req['points'], dtype=np.float64)
    out = []
    for sigma in req['sigmas']:
        f = me.class_fields(x, float(sigma) ** 2, ds)
        u = me.unconditional_from_classes(f, ds)
        rec = dict(sigma=sigma, logpA=f['logpA'].tolist(), logpB=f['logpB'].tolist(), logpU=u['logp'].tolist(),
                   sA=f['sA'].tolist(), sB=f['sB'].tolist(), sU=u['s'].tolist(), cls={})
        for c in 'AB':
            rec['cls'][c] = dict(posterior=np.exp(me.log_posterior(f, ds, c)).tolist(),
                                 G=me.guidance_from_fields(f, ds, c).tolist(),
                                 cfg={str(w): me.cfg_from_fields(f, ds, c, w).tolist() for w in req['ws']})
        out.append(rec)
    json.dump(out, sys.stdout)


if __name__ == '__main__':
    main()
