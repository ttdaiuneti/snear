"""Theorem 2 (necessity) on random tables: builds the two tables S' and S'' of the proof and checks, from the definitions, that they are equivalent to S for (x, B, V) and that
mu'_{B+a*}(x) < m_{a*}(V) = mu''_{B+a*}(x).  Triangular relation with five t-norms (two of them not continuous) in rational arithmetic; Gaussian relation with the product and
N(s) = sqrt(1 - s^2) in 60-digit decimals.   python verify_necessity.py"""
import random
from decimal import Decimal as D, getcontext
from fractions import Fraction as F
getcontext().prec = 60
drastic = lambda s, t: s if t == 1 else t if s == 1 else 0 * s
nilmin = lambda s, t: min(s, t) if s + t > 1 else 0 * s
T = {"min": min, "lukasiewicz": lambda s, t: max(0 * s, s + t - 1), "product": lambda s, t: s * t, "drastic": drastic, "nilpotent minimum": nilmin}
tri = (lambda d, s: max(F(0), 1 - d / s), lambda v, s: s * (1 - v), lambda s: 1 - s, F(1), 0)
gau = (lambda d, s: (-(d / s) ** 2).exp(), lambda v, s: s * (-(v.ln())).sqrt() if v < 1 else D(0), lambda s: max(D(0), 1 - s * s).sqrt(), D(1), D(10) ** -45)

def run(tn, model, num, trials, seed):
    h, inv, N, one, eps = model; t = T[tn]; r = random.Random(seed); used = 0
    def rel(X, B, x, y):
        v = one
        for a in B: v = t(v, h(abs(X[x][a] - X[y][a]), sg[a]))
        return v
    for _ in range(trials):
        n, m = r.randint(4, 9), r.randint(2, 5); k = r.choice((4, 10, 97)); X = [[num(r.randint(0, k)) / k for _ in range(m)] for _ in range(n)]; y = [r.randint(0, 2) for _ in range(n)]; y[:2] = [0, 1]
        sg = [num(r.choice((1, 2, 3, 5))) / r.choice((2, 4)) for _ in range(m)]; C = list(range(m)); B = r.sample(C, r.randint(0, m - 2)); K = [a for a in C if a not in B]; x = r.randrange(n); En = [e for e in range(n) if y[e] != y[x]]; V = r.sample(En, r.randint(0, len(En)))
        mu = lambda Z, S: min(N(rel(Z, S, x, e)) for e in En); top = mu(X, C); ma = {a: min([top] + [N(rel(X, B + [a], x, e)) for e in V]) for a in K}; th = max(ma.values()); W = [e for e in En if e not in V]
        bad = [e for e in W if N(rel(X, B, x, e)) < th - eps]
        if not bad: continue
        a_ = max(K, key=ma.get); b = r.choice([a for a in K if a != a_]); y0 = r.choice(bad); used += 1
        def table(phi):
            Z = [row[:] for row in X]
            for e in W:
                v = one
                for a in K: v = t(v, h(abs(X[x][a] - X[e][a]), sg[a]))
                for c in K: Z[e][c] = X[x][c]
                Z[e][phi(e)] = X[x][phi(e)] + inv(v, sg[phi(e)])
            return Z
        S1, S2 = table(lambda e: b if e == y0 else a_), table(lambda e: a_)
        for Z in (S1, S2):
            assert abs(mu(Z, C) - top) <= eps and all(Z[e][a] == X[e][a] for e in range(n) for a in B) and all(Z[e] == X[e] for e in V + [x])
        assert mu(S1, B + [a_]) < ma[a_] - eps / 2 and abs(mu(S2, B + [a_]) - ma[a_]) <= eps, (tn, X, y, B, x, V)
    print(f"{tn:18s} {'Gaussian' if model is gau else 'triangular':10s} tables {trials}, condition fails in {used}, counterexamples 0", flush=True)

for i, tn in enumerate(T): run(tn, tri, F, 6000, i)
run("product", gau, D, 3000, 9)
