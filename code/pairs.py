"""Share of pairs read by the shared search, step by step (fold 1, FRS-min, sigma 0.25).   python pairs.py TABLE...
Replays the ordered reduct stored in results/main.jsonl. For every step that used the shared search: V = pairs read by the search, W = pairs of an active object and an
unsaturated enemy (what an exhaustive scan of the active objects compares), P = relevant pairs, N = pairs below the final threshold max_a mu_{R+a}(x), which every search on R
has to read (necessity theorem, which needs at least two candidates). P and N are means over all active objects on tables with at most 10^4 objects (exact = true), and over
about 500 active objects, taken at equal steps of the index, on the larger tables. No times are taken."""
import json, os, sys, numpy as np, frs3 as f, unit as U
from numba import njit
K = f.make(False)

@njit
def relevant_pairs(Z, cls, live, act, R, top):
    t = 0
    for x in act:
        for e in live:
            if cls[e] == cls[x]: continue
            d = 0.0
            for a in R:
                d = max(d, abs(Z[x, a] - Z[e, a]))
                if d >= top[x]: break
            t += d < top[x]
    return t

def run(r):
    X, y, *_ = U.split(r["dataset"], 1); Z = f.scale(X, .25); n, m = Z.shape; cls = np.unique(y, return_inverse=True)[1].astype(np.int64); cs = range(cls.max() + 1); I = lambda v: np.array(v, np.int64); npair = np.zeros(1, np.int64)
    def search(R, act, live, cand, out):
        for c in cs:
            e = live[cls[live] == c]; r_ = np.flatnonzero(cls[act] != c)
            if len(e) and len(r_): p, *T = f.build(np.ascontiguousarray(Z[np.ix_(e, R)]), f.LEAF); o = np.ascontiguousarray(out[:, r_]); K["search"](np.ascontiguousarray(Z[e[p]].T), *T, Z[act[r_]], I(R), I(cand), o, npair); out[:, r_] = o
        return out
    wide = np.argsort(-Z.std(0), kind="stable"); allx = np.arange(n); top = search(wide, allx, allx, [-1], np.ones((1, n)))[0]; assert float(top.sum()) == r["trace"][0][2]
    steps = [t for t in r["trace"] if t[0] == "step"]; rows = []
    for t in range(1, len(steps)):
        if steps[t][4] != "SHARED": continue
        R = r["R"][:t]; deg = search(R, allx, allx, [-1], top[None].copy())[0]; assert float(deg.sum()) == steps[t - 1][2]
        act = np.flatnonzero(deg < top); live = np.flatnonzero(deg < 1.0); cand = [a for a in range(m) if a not in R]; nl = np.bincount(cls[live], minlength=len(cs)); W = int(sum(len(live) - nl[cls[x]] for x in act)); npair[0] = 0
        out = search(R, act, live, cand, np.repeat(top[act][None], len(cand), 0)); V = int(npair[0]); h_ = slice(None, None, 1 if n <= 10 ** 4 else max(1, len(act) // 500)); assert len(cand) >= 2; s = act[h_]; P = relevant_pairs(Z, cls, live, s, I(R), top) / len(s); th = np.zeros(n); th[act] = out.max(0); N = relevant_pairs(Z, cls, live, s, I(R), th) / len(s)
        best = out.sum(1); assert cand[int(np.argmax(best))] == steps[t][1]
        rows.append(dict(step=t, active=len(act), live=len(live), V=V, W=W, relevant_mean=P, needed_mean=N, exact=n <= 10 ** 4))
    return rows

if __name__ == "__main__":
    M = {r["dataset"]: r for r in map(json.loads, open(os.path.join(U.HERE, "..", "results", "main.jsonl"))) if r["fold"] == 1 and r["method"] == "SHARED"}; f.warm()
    with open(os.path.join(U.HERE, "..", "results", "pairs.jsonl"), "w") as h:
        for d in sys.argv[1:] or M:
            q = run(M[d]); h.write(json.dumps(dict(dataset=d, steps=q)) + "\n"); h.flush(); V, W = sum(x["V"] for x in q), sum(x["W"] for x in q); print(f"{d:26s} steps {len(q):2d}  read {V / W if W else float('nan'):.4f} of the pairs   by step", *[f"{x['V'] / x['W']:.3f}/{x['needed_mean'] * x['active'] / x['W']:.4f}" for x in q], flush=True)
