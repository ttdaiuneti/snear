"""Equation (gamma-int) of Section 2.2: for FRS-min and FRS-L the dependency degree is the integral over delta in [0, 1] of the neighborhood rough set dependency with the distance rho_B.
Exact fractions; both sides from the definitions.   python check_radius.py"""
from fractions import Fraction as F
import random
bad = N = 0
for s in range(2000):
    r = random.Random(s); n = r.randint(3, 12); m = r.randint(1, 4); X = [[F(r.randint(0, 8), 8) for _ in range(m)] for _ in range(n)]; y = [r.randint(0, 2) for _ in range(n)]; sg = [F(r.randint(1, 8), 8) for _ in range(m)]
    for luk in (0, 1):
        v = lambda i, j, a: abs(X[i][a] - X[j][a]) / sg[a]; rel = lambda i, j, a: max(F(0), 1 - v(i, j, a))
        def R(i, j):
            t = F(1)
            for a in range(m): t = max(F(0), t + rel(i, j, a) - 1) if luk else min(t, rel(i, j, a))
            return t
        imp = (lambda p, q: min(F(1), 1 - p + q)) if luk else (lambda p, q: max(1 - p, q))
        frs = sum(max(min(imp(R(i, j), F(int(y[j] == c))) for j in range(n)) for c in set(y)) for i in range(n)) / n
        rho = lambda i, j: (sum if luk else max)(v(i, j, a) for a in range(m)); D = [[rho(i, j) for j in range(n)] for i in range(n)]
        nrs = lambda d: F(sum(all(y[j] == y[i] for j in range(n) if D[i][j] <= d) for i in range(n)), n)
        cut = sorted({F(0), F(1)} | {q for w in D for q in w if q < 1}); N += 1; bad += frs != sum((b - a) * nrs(a) for a, b in zip(cut, cut[1:]))   # the dependency is constant on [a, b)
print("cases", N, "different", bad)
