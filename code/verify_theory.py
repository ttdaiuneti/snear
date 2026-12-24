"""Randomized exact-arithmetic (Fraction) spot checks of the statements of Section 3, for every object of each random table. They do not replace the proofs.
Tables have real values and triangular relations; t-norms min, Lukasiewicz and product; N(s) = 1 - s.   python verify_theory.py"""
import random
from fractions import Fraction as F
one = F(1); TN = [min, lambda a, b: max(F(0), a + b - 1), lambda a, b: a * b]
cnt = dict(sufficient=0, necessary=0, relevant=0, saturated=0)
for s in range(3000):
    r = random.Random(s); ti = s % 3; T = TN[ti]; n, m = r.randint(4, 9), r.randint(3, 5); y = [r.randint(0, 2) for _ in range(n)]; sg = [F(r.randint(2, 12), 10) for _ in range(m)]
    if len(set(y)) < 2: y[0] = (y[1] + 1) % 3
    X = [[F(r.randint(0, 10), 10) for _ in range(m)] for _ in range(n)]; C = range(m); B = r.sample(C, r.randint(0, m - 1)); K = [a for a in C if a not in B]; lo = lambda it: min(it, default=one)

    def rel(B, x, e, X=X):
        v = one
        for a in B: v = T(v, max(F(0), 1 - abs(X[x][a] - X[e][a]) / sg[a]))
        return v
    sep = lambda B, x, e, X=X: 1 - rel(B, x, e, X); En = lambda x: [e for e in range(n) if y[e] != y[x]]; mu = lambda B, x, X=X: min(sep(B, x, e, X) for e in En(x)); Fx = lambda B, x: [e for e in En(x) if sep(B, x, e) < mu(C, x)]
    for x in range(n):
        top = mu(C, x); V = [e for e in En(x) if r.random() < r.choice((.2, .6, .9))]; W = [e for e in En(x) if e not in V]; ma = {a: min(top, lo(sep(B + [a], x, e) for e in V)) for a in K}; th = max(ma.values())
        if all(sep(B, x, e) >= th for e in W): assert all(ma[a] == mu(B + [a], x) for a in K); cnt["sufficient"] += 1
        elif len(K) > 1:                                        # two tables with the same information and different degrees
            y0 = next(e for e in W if sep(B, x, e) < th); a = max(K, key=lambda k: ma[k]); b = next(k for k in K if k != a)

            def table(phi):
                Q = [list(row) for row in X]
                for e in W:
                    u, w = rel(B, x, e), rel(C, x, e); v = (w if ti == 0 else w + 1 - u if ti == 1 else (w / u if u else F(0))); assert 0 <= v <= 1 and T(u, v) == w
                    for c in K: Q[e][c] = X[x][c]
                    Q[e][phi(e)] = X[x][phi(e)] + sg[phi(e)] * (1 - v)
                return Q
            Q1, Q2 = table(lambda e: b if e == y0 else a), table(lambda e: a)
            for Q in (Q1, Q2): assert mu(C, x, Q) == top and all(Q[e][c] == X[e][c] for e in range(n) for c in (C if e == x or e in V else B)) and all(min(top, lo(sep(B + [k], x, e, Q) for e in V)) == ma[k] for k in K)
            assert mu(B + [a], x, Q1) < ma[a] == mu(B + [a], x, Q2); cnt["necessary"] += 1
        assert (mu(B, x) < top) == bool(Fx(B, x))
        for a in K:
            assert Fx(B + [a], x) == [e for e in Fx(B, x) if sep(B + [a], x, e) < top] and mu(B + [a], x) == min(top, lo(sep(B + [a], x, e) for e in Fx(B, x))); cnt["relevant"] += 1
            sat = [e for e in range(n) if mu(B, e) == 1]; assert mu(B + [a], x) == lo(sep(B + [a], x, e) for e in En(x) if e not in sat); cnt["saturated"] += bool(sat)
print("no counterexample;", cnt)
