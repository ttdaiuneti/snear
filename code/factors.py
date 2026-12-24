"""What decides the share of pairs read by the shared search: the number of candidates or the number of objects?   python factors.py
Fold 1, FRS-min, sigma 0.25, reduct R = the first t attributes of the stored reduct.  (a) all objects, random subsets of the candidates;  (b) all candidates, stratified random
subsets of the objects (mu_C, active objects and unsaturated enemies are computed again on the subset). Three draws each; the mean share V / W is printed and stored."""
import json, os, numpy as np, frs3 as f, unit as U
K = f.make(False); I = lambda v: np.array(v, np.int64)

def share(Z, cls, R, cand):
    n = len(Z); cs = range(cls.max() + 1); npair = np.zeros(1, np.int64); allx = np.arange(n)
    def search(R, act, live, cand, out):
        for c in cs:
            e = live[cls[live] == c]; r = np.flatnonzero(cls[act] != c)
            if len(e) and len(r): p, *T = f.build(np.ascontiguousarray(Z[np.ix_(e, R)]), f.LEAF); o = np.ascontiguousarray(out[:, r]); K["search"](np.ascontiguousarray(Z[e[p]].T), *T, Z[act[r]], I(R), I(cand), o, npair); out[:, r] = o
        return out
    top = search(np.argsort(-Z.std(0), kind="stable"), allx, allx, [-1], np.ones((1, n)))[0]; deg = search(R, allx, allx, [-1], top[None].copy())[0]; act = np.flatnonzero(deg < top); live = np.flatnonzero(deg < 1.0)
    nl = np.bincount(cls[live], minlength=len(cs)); W = int(sum(len(live) - nl[cls[x]] for x in act)); npair[0] = 0
    if W == 0: return float("nan")
    search(R, act, live, cand, np.repeat(top[act][None], len(cand), 0)); return npair[0] / W

if __name__ == "__main__":
    M = {r["dataset"]: r for r in map(json.loads, open(os.path.join(U.HERE, "..", "results", "main.jsonl"))) if r["fold"] == 1 and r["method"] == "SHARED"}; f.warm(); h = open(os.path.join(U.HERE, "..", "results", "factors.jsonl"), "w")
    def put(**k): h.write(json.dumps(k) + "\n"); h.flush(); print(*k.values(), flush=True)
    for d in ("scene", "madelon", "gisette", "isolet", "usps", "gas-drift", "jannis", "vehicle-sensit"):
        X, y, *_ = U.split(d, 1); Z = f.scale(X, .25); cls = np.unique(y, return_inverse=True)[1].astype(np.int64); n, m = Z.shape
        for t in (2, 4):
            R = M[d]["R"][:t]; rest = [a for a in range(m) if a not in R]
            for k in (1, 4, 16, 64, 256, 1024, len(rest)):
                if k <= len(rest) and (k < len(rest) or k == len(rest)): put(dataset=d, t=t, vary="candidates", value=k, share=float(np.mean([share(Z, cls, R, sorted(np.random.default_rng(s).choice(rest, k, replace=False).tolist())) for s in range(1 if k == len(rest) else 3)])))
            for q in (1500, 5000, 15000, 50000):
                if q >= n: continue
                v = []
                for s in range(3):
                    r = np.random.default_rng(s); i = np.sort(np.concatenate([r.choice(np.flatnonzero(cls == c), max(1, round(q * (cls == c).mean())), replace=False) for c in range(cls.max() + 1)])); v.append(share(Z[i], cls[i], R, rest))
                put(dataset=d, t=t, vary="objects", value=q, share=float(np.mean(v)))
