"""Every method, setting and code path against the definition of the model (lower approximation over all objects and classes).
The small tables are also checked with a definition in rational arithmetic.   python check.py"""
from fractions import Fraction as F
import numpy as np, frs3 as f


def definition(X, y, sigma, tn, alpha, tau=1e-9):
    Z = f.scale(X, sigma); D = np.abs(Z[:, None] - Z[None]); n, m = Z.shape; S = np.maximum(0, 1 - D); cs = np.unique(y); ind = np.array([y == c for c in cs], float)
    T = np.minimum if tn == "min" else (lambda a, b: np.maximum(0, a + b - 1)); I = (lambda s, t: np.maximum(1 - s, t)) if tn == "min" else (lambda s, t: np.minimum(1, 1 - s + t))
    mu = lambda R: np.max([I(R, i[None]).min(1) for i in ind], 0); C = np.ones((n, n))
    for a in range(m): C = T(C, S[:, :, a])
    qc = mu(C).sum(); cur = np.ones((n, n)); q = 0.0; R = []
    while len(R) < m and q < alpha * qc:
        g = {a: mu(T(cur, S[:, :, a])).sum() - q for a in range(m) if a not in R}; b = min(g, key=lambda a: (-g[a], a))
        if g[b] <= tau: break
        R.append(b); cur = T(cur, S[:, :, b]); q = mu(cur).sum()
    return R


def rational(X, y, sigma, tn, alpha):
    """The same definition with Fractions; the threshold tau is 1e-9 as a Fraction."""
    Z = [[F(float(v)) for v in r] for r in f.scale(X, sigma)]; n, m = len(Z), len(Z[0]); T = min if tn == "min" else (lambda a, b: max(F(0), a + b - 1)); N = lambda s: 1 - s
    S = [[[max(F(0), 1 - abs(Z[i][a] - Z[j][a])) for j in range(n)] for i in range(n)] for a in range(m)]; Q = lambda M: sum(min(N(M[i][j]) for j in range(n) if y[j] != y[i]) for i in range(n)); J = lambda M, a: [[T(M[i][j], S[a][i][j]) for j in range(n)] for i in range(n)]
    C = [[F(1)] * n for _ in range(n)]; cur = C; q = F(0); R = []
    for a in range(m): C = J(C, a)
    while len(R) < m and q < F(alpha) * Q(C):
        g = {a: Q(J(cur, a)) - q for a in range(m) if a not in R}; b = min(g, key=lambda a: (-g[a], a))
        if g[b] <= F(1e-9): break
        R.append(b); cur = J(cur, b); q = Q(cur)
    return R


if __name__ == "__main__":
    n = bad = 0
    for s in range(120):
        r = np.random.default_rng(1000 + s); d = int(r.integers(2, 6)); N = int(r.integers(6, 20)); X = r.random((N, d)); X = np.round(X, 1) if s % 2 else X; y = r.integers(0, 3, N)
        if len(set(y)) < 2: continue
        for sg, tn in ((.25, "min"), ("std", "luk"), (1.0, "min")):
            ref = rational(X, y, sg, tn, 1.0); n += 7; bad += sum(f.reduce(m, X, y, sg, tn, **k) != ref for m, k in (("SHARED", {}), ("SHARED", dict(leaf=2, keep=0)), ("TREE", {}), ("SCAN", {}), ("PLAIN", {}), ("PLAIN", dict(store=0)), ("PLAIN", dict(store=2e4))))
    print("rational arithmetic: runs", n, "different", bad); assert not bad
    n = bad = 0; phases = {}
    for s in range(400):
        r = np.random.default_rng(s); d = int(r.integers(1, 9)); N = int(r.integers(8, 220)); X = r.random((N, d)); k = s % 4
        if k == 1: X = np.round(X, 1)
        if k == 2: X = np.round(X, 2); X[:, -1] = X[:, 0]
        if k == 3: X = np.where(r.random(X.shape) < .5, np.nextafter(np.round(X, 1), 2), np.round(X, 1)); X[: N // 4] = X[N // 4: 2 * (N // 4)][: N // 4]
        y = r.integers(0, 2 + s % 5, N) if s % 2 else (X[:, 0] + X[:, d // 2] > 1).astype(int) + (r.random(N) < .05)
        if len(set(y)) < 2: continue
        for sg, tn, al in ((.25, "min", 1.0), ("std", "min", .95), (.25, "luk", 1.0), (1.0, "luk", .9), (1.0, "min", 1.0)):
            ref = definition(X, y, sg, tn, al)
            for m, kw in (("SHARED", {}), ("SHARED", dict(leaf=2, keep=0)), ("SHARED", dict(leaf=3, keep=4)), ("SHARED", dict(leaf=2, keep=0, cost=0)), ("SHARED", dict(leaf=2, keep=2, cost=3)), ("TREE", dict(leaf=4)), ("SCAN", {}), ("PLAIN", {}), ("PLAIN", dict(store=0)), ("PLAIN", dict(store=2e4))):
                t = []; R = f.reduce(m, X, y, sg, tn, al, trace=t, **kw); n += 1; bad += R != ref
                for z in t[1:]: phases[z[4]] = phases.get(z[4], 0) + 1
    print("runs", n, "different from the definition", bad, "steps by phase", phases); assert not bad
