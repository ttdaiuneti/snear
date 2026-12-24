"""Greedy fuzzy rough reduction by the dependency degree, exact methods on the same data and with the same arithmetic.

  SHARED  one k-d tree per class and step, built on the reduct R; one search per active object serves all candidates.
          A probe on 64 objects decides whether a step uses the shared search or separate trees (few candidates, short reduct).
          When few relevant enemies are left (enemies e of x with d_R(x,e) < mu_C(x)) they are kept in a list and filtered.
  TREE    the usual use of a k-d tree: one tree per class and one search per object for every candidate R + {a}.
  SCAN    FA-FPR (Qian et al. 2015), fuzzy positive region: all pairs of an active object and an unsaturated enemy; the distance on R
          is computed once per pair and serves all candidates, as in the published complexity O(sum (|C|-i+1)|U_i|^2). Pairs are read in
          small blocks, and a block is left early when it cannot matter. The first step sorts every attribute, as in SHARED and TREE.
          Chosen among the variants of scans.py, scans2.py and scans3.py.
  PLAIN   FA-FPR as published: every pair of unsaturated objects of different classes is evaluated for every candidate, an object is dropped
          when mu_R(x) = 1, and the distances on R are kept in a matrix that shrinks with the universe ("a much smaller similarity matrix in
          each iterative loop"). While that matrix would need more than STORE bytes the distances on R are computed again from the data.

SHARED, TREE and SCAN drop an object once mu_R(x) = mu_C(x). All methods drop an enemy e once mu_R(e) = 1 (valid because the relations are symmetric), and
compute mu_C first. t-norm: 'min' (distance max |z_x - z_e|) or 'luk' (distance sum |z_x - z_e|); mu(x) = min(1, nearest-enemy distance).

Arithmetic: z = a(x)/sigma_a is rounded to a multiple of 2^-36. Then differences, maxima, sums over attributes and sums of degrees over
at most 2^17 objects are exact in double precision, in any order, so all methods take the same decisions. (A sum of non-negative
multiples that stays below 1 is exact; one that reaches 1 is never compared with anything above 1, and rounding is monotone.)
"""
import time
import numpy as np
from numba import njit

GRID = 2.0 ** 36; FM = {"nnan", "nsz", "ninf", "reassoc"}; LEAF = 64; KEEP = 64; BLOCK = 32; PROBE = 64; STORE = 16e9; COST = 1400     # COST: attribute values read per object and attribute by a separate search, two classes


def scale(X, sigma):
    s = X.std(0) if sigma == "std" else np.full(X.shape[1], float(sigma))
    return np.ascontiguousarray(np.round(np.where(s > 0, X / np.where(s > 0, s, 1.0), 0.0) * GRID) / GRID)


@njit
def build(P, leaf):
    """k-d tree with tight boxes; both parts of a split hold at least a quarter of its points, so the depth is O(log n). P: points x coordinates. Node v holds perm[lo[v]:hi[v]]; child[v] = 0 for a leaf, else children child[v], child[v]+1."""
    n, k = P.shape; perm = np.arange(n); cap = 8 * (n // leaf + 2)                    # a leaf holds more than leaf / 4 points
    lo = np.zeros(cap, np.int64); hi = np.zeros(cap, np.int64); child = np.zeros(cap, np.int64); bl = np.empty((cap, k)); bh = np.empty((cap, k)); cnt = 1; st = [0]; hi[0] = n
    while st:
        v = st.pop(); a, b = lo[v], hi[v]; w = 0.0; j = -1
        for q in range(k):
            mn = np.inf; mx = -np.inf
            for i in range(a, b): t = P[perm[i], q]; mn = min(mn, t); mx = max(mx, t)
            bl[v, q] = mn; bh[v, q] = mx
            if mx - mn > w: w = mx - mn; j = q
        if b - a <= leaf or j < 0: continue
        val = np.empty(b - a)
        for i in range(a, b): val[i - a] = P[perm[i], j]
        s = np.partition(val, (b - a) // 2)[(b - a) // 2]
        i, q = a, b - 1
        while i <= q:
            if P[perm[i], j] < s: i += 1
            else: perm[i], perm[q] = perm[q], perm[i]; q -= 1
        if 4 * min(i - a, b - i) < b - a:                           # many equal values: split by rank (boxes may touch, which is allowed)
            for q in range(a, b): val[q - a] = P[perm[q], j]
            perm[a:b] = perm[a:b][np.argsort(val)]; i = a + (b - a) // 2
        c = cnt; cnt += 2; child[v] = c; lo[c] = a; hi[c] = i; lo[c + 1] = i; hi[c + 1] = b; st.append(c); st.append(c + 1)
    return perm, lo[:cnt], hi[:cnt], child[:cnt], bl[:cnt], bh[:cnt]


def make(luk):
    """The kernels for one t-norm (luk is a compile-time constant)."""
    @njit(fastmath=FM)
    def box(x, R, bl, bh, v, mb):
        d = 0.0
        for q in range(len(R)):
            u = x[R[q]]; g = max(0.0, max(bl[v, q] - u, u - bh[v, q])); d = d + g if luk else max(d, g)
            if d >= mb: break
        return d

    @njit(fastmath=FM)
    def leaf_dist(ZT, x, R, s, n, D, mb):
        """D[e] = distance on R to the n points from column s on; returns the smallest one, or a value >= mb if none is below mb."""
        for e in range(n): D[e] = 0.0
        r = 0; m = 0.0
        while r < len(R) and m < mb:
            for q in range(r, min(r + 8, len(R))):
                u = x[R[q]]; col = ZT[R[q], s:s + n]
                if luk:
                    for e in range(n): D[e] += abs(u - col[e])
                else:
                    for e in range(n): D[e] = max(D[e], abs(u - col[e]))
            r += 8; m = 1e300
            for e in range(n): m = min(m, D[e])
        return m

    @njit(fastmath=FM)
    def search(ZT, lo, hi, child, bl, bh, X, R, cand, out, npair):
        """out[k, i]: in, an upper limit; out, min(limit, distance of object i to its nearest enemy in the tree on R + {cand[k]})
        (cand[k] = -1: on R). A box at distance >= max_k out[k, i] on R cannot change any of them."""
        D = np.empty(int((hi - lo)[child == 0].max())); sv = np.empty(512, np.int64); sb = np.empty(512)
        for i in range(len(X)):
            x = X[i]; mb = 0.0
            for k in range(len(cand)): mb = max(mb, out[k, i])
            sp = 0; d = box(x, R, bl, bh, 0, mb)
            if d < mb: sv[0] = 0; sb[0] = d; sp = 1
            while sp:
                sp -= 1; v = sv[sp]
                if sb[sp] >= mb: continue
                while child[v]:
                    a = child[v]; b = a + 1; da = box(x, R, bl, bh, a, mb); db = box(x, R, bl, bh, b, mb)
                    if db < da: a, b, da, db = b, a, db, da
                    if db < mb: sv[sp] = b; sb[sp] = db; sp += 1
                    if da >= mb: v = -1; break
                    v = a
                if v < 0: continue
                s = lo[v]; n = hi[v] - s; npair[0] += n; m = leaf_dist(ZT, x, R, s, n, D, mb)
                if m >= mb: continue
                mb = 0.0
                for k in range(len(cand)):
                    b_ = out[k, i]
                    if m < b_:
                        if cand[k] < 0: b_ = m
                        else:
                            u = x[cand[k]]; col = ZT[cand[k], s:s + n]
                            if luk:
                                for e in range(n): b_ = min(b_, D[e] + abs(u - col[e]))
                            else:
                                for e in range(n): b_ = min(b_, max(D[e], abs(u - col[e])))
                        out[k, i] = b_
                    mb = max(mb, b_)

    @njit(fastmath=FM)
    def collect(ZT, eid, lo, hi, child, bl, bh, X, R, rad, cnt, ids, ds, tot):
        """Append every enemy at distance < rad[i] on R to ids/ds. Returns the new length, or -1 if the arrays are full."""
        D = np.empty(int((hi - lo)[child == 0].max())); sv = np.empty(512, np.int64)
        for i in range(len(X)):
            x = X[i]; mb = rad[i]; sp = 1; sv[0] = 0
            while sp:
                sp -= 1; v = sv[sp]
                if box(x, R, bl, bh, v, mb) >= mb: continue
                if child[v]: sv[sp] = child[v]; sv[sp + 1] = child[v] + 1; sp += 2; continue
                s = lo[v]; n = hi[v] - s
                if leaf_dist(ZT, x, R, s, n, D, mb) >= mb: continue
                if tot + n > len(ids): return -1
                for e in range(n):
                    if D[e] < mb: ids[tot] = eid[s + e]; ds[tot] = D[e]; tot += 1; cnt[i] += 1
        return tot

    @njit(fastmath=FM)
    def lists(Zc, act, own, ids, ds, out):
        """out[i, k] = min(out[i, k], distance on R + {candidate k}) over the listed pairs. Zc: candidate columns only."""
        for p in range(len(ids)):
            i = own[p]; x = Zc[act[i]]; e = Zc[ids[p]]; d = ds[p]; o = out[i]
            if luk:
                for k in range(len(o)): o[k] = min(o[k], d + abs(x[k] - e[k]))
            else:
                for k in range(len(o)): o[k] = min(o[k], max(d, abs(x[k] - e[k])))

    @njit(fastmath=FM)
    def scan(ZT, lo, hi, X, xc, R, cand, out):
        """Blocks of BLOCK enemies. A block is left as soon as all its partial distances on R reach max_k out[k, i] (partial distance search,
        Bei and Gray 1985); a candidate is skipped when the smallest distance on R in the block reaches out[k, i]."""
        D = np.empty(BLOCK)
        for i in range(len(X)):
            x = X[i]; mb = 0.0
            for k in range(len(cand)): mb = max(mb, out[k, i])
            for c in range(len(lo)):
                if c == xc[i]: continue
                for s in range(lo[c], hi[c], BLOCK):
                    n = min(BLOCK, hi[c] - s); m = 0.0; q = 0; new = False
                    for e in range(n): D[e] = 0.0
                    while q < len(R) and m < mb:
                        for a in R[q:q + 4]:
                            u = x[a]; col = ZT[a, s:s + n]
                            if luk:
                                for e in range(n): D[e] += abs(u - col[e])
                            else:
                                for e in range(n): D[e] = max(D[e], abs(u - col[e]))
                        q += 4; m = 1e300
                        for e in range(n): m = min(m, D[e])
                    if m >= mb: continue
                    for k in range(len(cand)):
                        b = b0 = out[k, i]
                        if m >= b: continue
                        u = x[cand[k]]; col = ZT[cand[k], s:s + n]
                        if luk:
                            for e in range(n): b = min(b, D[e] + abs(u - col[e]))
                        else:
                            for e in range(n): b = min(b, max(D[e], abs(u - col[e])))
                        if b < b0: out[k, i] = b; new = True
                    if new:
                        mb = 0.0
                        for k in range(len(cand)): mb = max(mb, out[k, i])
    @njit(fastmath=FM)
    def plain(ZT, lo, hi, X, xc, R, cand, out):
        D = np.empty(512)
        for i in range(len(X)):
            x = X[i]
            for c in range(len(lo)):
                if c == xc[i]: continue
                for s in range(lo[c], hi[c], 512):
                    n = min(512, hi[c] - s)
                    for e in range(n): D[e] = 0.0
                    for a in R:
                        u = x[a]; col = ZT[a, s:s + n]
                        if luk:
                            for e in range(n): D[e] += abs(u - col[e])
                        else:
                            for e in range(n): D[e] = max(D[e], abs(u - col[e]))
                    for k in range(len(cand)):
                        u = x[cand[k]]; col = ZT[cand[k], s:s + n]; b = out[k, i]
                        if luk:
                            for e in range(n): b = min(b, D[e] + abs(u - col[e]))
                        else:
                            for e in range(n): b = min(b, max(D[e], abs(u - col[e])))
                        out[k, i] = b
    @njit(fastmath=FM)
    def matrix(M, width, rows, cols, X, ZTe, new, cand, out):
        """As plain, with the distances on R kept in the buffer M. One pass: the kept rows and columns of the previous step (row length width,
        0 at the first call) move to the front of M, the attributes in new are added, and every candidate is evaluated."""
        h = len(cols); D = np.empty(512)
        for i in range(len(X)):
            for s in range(0, h, 512):
                n = min(512, h - s)
                if width == h: D[:n] = M[rows[i] * width + s:rows[i] * width + s + n]
                elif width:
                    old = M[rows[i] * width:(rows[i] + 1) * width]
                    for e in range(n): D[e] = old[cols[s + e]]
                else: D[:n] = 0.0
                for a in new:
                    u = X[i, a]; col = ZTe[a, s:s + n]
                    if luk:
                        for e in range(n): D[e] += abs(u - col[e])
                    else:
                        for e in range(n): D[e] = max(D[e], abs(u - col[e]))
                M[i * h + s:i * h + s + n] = D[:n]
                for k in range(len(cand)):
                    u = X[i, cand[k]]; col = ZTe[cand[k], s:s + n]; b = out[k, i]
                    if luk:
                        for e in range(n): b = min(b, D[e] + abs(u - col[e]))
                    else:
                        for e in range(n): b = min(b, max(D[e], abs(u - col[e])))
                    out[k, i] = b
    return dict(search=search, collect=collect, lists=lists, scan=scan, plain=plain, matrix=matrix)


@njit
def one_attr(z, cls, order, out):
    """out[x] = min(out[x], distance to the nearest enemy) on one attribute, from the sorted order."""
    for step in (1, -1):
        pv = pc = 0; q = 1e300; first = True
        for i in (range(len(order)) if step == 1 else range(len(order) - 1, -1, -1)):
            o = order[i]; v = z[o]
            if not first and cls[o] != pc: q = pv
            out[o] = min(out[o], abs(v - q)); pv = v; pc = cls[o]; first = False


@njit
def gains(O, mu):
    g = np.zeros(len(O))
    for k in range(len(O)):
        for i in range(len(mu)): g[k] += O[k, i] - mu[i]
    return g


@njit
def relevant(Z, cls, live, act, R, top, m, luk):
    """Mean number of relevant enemies over about m active objects."""
    t = c = 0
    for j in range(0, len(act), max(1, len(act) // m)):
        x = act[j]; c += 1
        for e in live:
            if cls[e] == cls[x]: continue
            d = 0.0
            for a in R:
                g = abs(Z[x, a] - Z[e, a]); d = d + g if luk else max(d, g)
                if d >= top[x]: break
            t += d < top[x]
    return t / c


K = {}


def reduce(method, X, y, sigma=0.25, tnorm="min", alpha=1.0, tau=1e-9, trace=None, leaf=LEAF, keep=KEEP, cost=COST, store=STORE, t0=None):
    """Ordered reduct. trace (a list) receives ('all', None, Q(C), time, 0) and ('step', attribute, Q(R), time, phase) rows."""
    clock = time.perf_counter; t0 = clock() if t0 is None else t0; k_ = K.setdefault(tnorm, make(tnorm == "luk")); npair = np.zeros(1, np.int64); I = lambda v: np.array(v, np.int64)
    assert np.isfinite(X).all(); Z = scale(X, sigma); n, m = Z.shape; cls = np.unique(y, return_inverse=True)[1].astype(np.int64); classes = range(cls.max() + 1); assert n <= 2 ** 17

    def trees(live, R):
        for c in classes:
            e = live[cls[live] == c]
            if len(e): p, *T = build(np.ascontiguousarray(Z[np.ix_(e, R)]), leaf); yield c, e[p], np.ascontiguousarray(Z[e[p]].T), T

    def shared(live, act, R, cand, out, forest=None):
        for c, e, ZT, T in trees(live, R) if forest is None else forest:
            r = np.flatnonzero(cls[act] != c)
            if len(r): o = np.ascontiguousarray(out[:, r]); k_["search"](ZT, *T, Z[act[r]], I(R), I(cand), o, npair); out[:, r] = o
        return out

    def separate(live, act, R, cand, out):
        for k, a in enumerate(cand): out[k] = shared(live, act, R + [a], [-1], out[k:k + 1].copy())[0]

    def scan(live, act, R, cand, out):
        e = live[np.argsort(cls[live], kind="stable")]; c = cls[e]; k_["plain" if method == "PLAIN" else "scan"](np.ascontiguousarray(Z[e].T), np.searchsorted(c, classes), np.searchsorted(c, classes, "right"), Z[act], cls[act], I(R), I(cand), out); return out

    def stored(live, act, R, cand, out):
        """PLAIN with the matrix: S[c] = [queries of class c, enemies, buffer with the distances on R, attributes already in it].
        Columns of saturated enemies are dropped once they are a tenth of the matrix; they cannot change a result."""
        flag = np.zeros((2, n), bool); flag[0, act] = True; flag[1, live] = True; pos = np.empty(n, np.int64); pos[act] = np.arange(len(act))
        for c in classes:
            if c not in S: q, e = act[cls[act] == c], live[cls[live] != c]; S[c] = [q, e, np.empty(len(q) * len(e)), 0]; width = 0
            else: width = len(S[c][1])
            q, e, M, done = S[c]; w = flag[1, e]; r, l = np.flatnonzero(flag[0, q]), (np.arange(len(e)) if len(e) and w.mean() >= .9 else np.flatnonzero(w)); q, e = q[r], e[l]; S[c] = [q, e, M, len(R)]
            if len(q) and len(e): o = np.ascontiguousarray(out[:, pos[q]]); k_["matrix"](M, width, r, l, Z[q], np.ascontiguousarray(Z[e].T), I(R[done:]), I(cand), o); out[:, pos[q]] = o
        return out

    S = {}; pairs = lambda live, act: sum(int((cls[act] == c).sum()) * int((cls[live] != c).sum()) for c in classes)
    allx = np.arange(n); wide = np.argsort(-Z.std(0), kind="stable")                      # attributes with a large spread first
    top = scan(allx, allx, wide[:-1], wide[-1:], np.ones((1, n)))[0] if method in ("SCAN", "PLAIN") else shared(allx, allx, wide, [-1], np.ones((1, n)))[0]
    qc = float(top.sum()); goal = np.ones(n) if method == "PLAIN" else top; live = allx; act = np.flatnonzero(goal > 0); mu = np.zeros(len(act)); deg = np.zeros(n); R = []; rem = list(range(m)); P = None; q = 0.0
    if trace is not None: trace.append(("all", None, qc, clock() - t0, 0))
    while rem and len(act) and q < alpha * qc:
        lim = goal[act]; out = np.repeat(lim[None], len(rem), 0); phase = method
        if method == "PLAIN" and R and (S or 8 * pairs(live, act) <= store): phase = "matrix"; stored(live, act, R, rem, out)
        elif method == "PLAIN" or method == "SCAN" and R: scan(live, act, R, rem, out)
        elif not R:
            phase = "sort"
            for a in rem: o = top.copy(); one_attr(Z[:, a], cls, np.argsort(Z[:, a], kind="stable"), o); out[a] = o[act]
        elif method == "TREE": separate(live, act, R, rem, out)
        else:
            est = relevant(Z, cls, live, act, I(R), top, 100, tnorm == "luk") if P is None else 0
            if P is None and est <= keep:
                most = 4 * keep * len(act) + 10 ** 5; size = min(most, int(1.5 * est * len(act)) + 10 ** 5); forest = list(trees(live, R))
                while P is None and size <= most:
                    ids = np.empty(size, np.int64); ds = np.empty(size); own = [np.empty(0, np.int64)]; tot = 0
                    for c, e, ZT, T in forest:
                        r = np.flatnonzero(cls[act] != c)
                        if not len(r): continue
                        cnt = np.zeros(len(r), np.int64); tot = k_["collect"](ZT, e, *T, Z[act[r]], I(R), lim[r], cnt, ids, ds, tot)
                        if tot < 0: break
                        own.append(np.repeat(r, cnt))
                    if tot < 0: size = most if size < most <= 2 * size else 2 * size; continue
                    own = np.concatenate(own); s = np.argsort(own, kind="stable"); P = own[s], ids[:tot][s], ds[:tot][s]
            if P is None:
                forest = list(trees(live, R)); s = np.arange(0, len(act), max(1, len(act) // PROBE)); npair[0] = 0; shared(live, act[s], R, rem, out[:, s].copy(), forest)
                if npair[0] / len(s) * (len(R) + len(rem)) > cost * len(rem) * (len(R) + 1) * len(classes) / 2: phase = "separate"; separate(live, act, R, rem, out)
                else: shared(live, act, R, rem, out, forest)
            else: phase = "list"; o = np.ascontiguousarray(out.T); k_["lists"](np.ascontiguousarray(Z[:, rem]), act, *P, o); out = np.ascontiguousarray(o.T)
        g = gains(out, mu); i = int(np.argmax(g))                                        # smallest index among ties, since rem is increasing
        if g[i] <= tau: break
        b = rem.pop(i); R.append(b); deg[act] = out[i]; q = float(deg.sum()); stay = out[i] < lim
        if P is not None:
            own, ids, ds = P; x = act[own]; v = np.abs(Z[x, b] - Z[ids, b]); d = ds + v if tnorm == "luk" else np.maximum(ds, v); s = d < top[x]; P = (np.cumsum(stay) - 1)[own[s]], ids[s], d[s]
        act, mu = act[stay], out[i][stay]; live = live[deg[live] < 1.0]
        if trace is not None: trace.append(("step", b, q, clock() - t0, phase))
    return R


METHODS = ("SHARED", "TREE", "SCAN", "PLAIN")


def warm(tnorm="min"):
    """Compile every kernel (never timed)."""
    r = np.random.default_rng(0); X = r.random((300, 6)); y = r.integers(0, 3, 300)
    for m in METHODS: reduce(m, X, y, tnorm=tnorm)
    reduce("SHARED", X, y, tnorm=tnorm, keep=0); reduce("SHARED", X, y, tnorm=tnorm, keep=0, cost=0); reduce("PLAIN", X, y, tnorm=tnorm, store=0)
