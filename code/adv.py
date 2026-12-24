"""Adversarial tables for the tree: one-hot rows, constant blocks, heavy ties, many duplicates. Run with NUMBA_BOUNDSCHECK=1."""
import numpy as np, frs3 as f, check as c
def onehot(m, n1):
    X = np.zeros((m + 1, m)); X[1:] = np.eye(m) * .1; E = np.full((n1, m), .05); return np.vstack([X, E]), np.r_[np.zeros(m + 1), np.ones(n1)].astype(int)
T = [("one-hot 600", *onehot(600, 3)), ("one-hot 90", *onehot(90, 70))]; r = np.random.default_rng(0)
X = np.zeros((900, 5)); X[:, 0] = r.integers(0, 2, 900); X[850:, 1] = r.random(50); T.append(("ties", X, r.integers(0, 3, 900)))
X = np.repeat(r.random((6, 4)), 200, 0); T.append(("duplicates", X, r.integers(0, 2, 1200))); T.append(("constant", np.zeros((300, 3)), r.integers(0, 2, 300)))
X = np.exp(6 * r.standard_normal((1500, 4))); X /= X.max(0); T.append(("skewed", X, r.integers(0, 4, 1500)))
for nm, X, y in T:
    o = []
    for tn in ("min", "luk"):
        ref = f.reduce("SCAN", X, y, .25, tn) if X.shape[1] > 100 else c.definition(X, y, .25, tn, 1.0)
        o += [f.reduce(m, X, y, .25, tn, **k) == ref for m, k in (("SHARED", {}), ("SHARED", dict(leaf=2, keep=0)), ("SHARED", dict(leaf=4, keep=2, cost=0)), ("TREE", dict(leaf=8)))] if X.shape[1] <= 100 else [f.reduce("SHARED", X, y, .25, tn) == ref, f.reduce("SHARED", X, y, .25, tn, leaf=8, keep=0) == ref]
    p, lo, hi, ch, *_ = f.build(np.ascontiguousarray(X[y == 0]), 64); print(f"{nm:12s} n={len(X)} all equal: {all(o)} ({len(o)})  nodes {len(lo)}, smallest leaf {(hi - lo)[ch == 0].min()}, largest {(hi - lo)[ch == 0].max()}"); assert all(o) and sorted(p) == list(range((y == 0).sum()))
