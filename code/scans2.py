"""Follow-up to scans.py on the kernel that was chosen: block sizes for both t-norms, and skipping single enemies with D[e] >= out[k, i]
(a branch in the inner loop) instead of whole blocks only. First fold, sigma 0.25, seconds."""
import re, sys, time, types, numpy as np, unit as U, frs3 as f
src = open(f.__file__).read()
def variant(block, branch):
    s = src.replace("BLOCK = 32", f"BLOCK = {block}")
    if branch:
        a = s.index("def scan(ZT"); h, t = s[:a], s[a:]
        for x, y in (("for e in range(n): b = min(b, D[e] + abs(u - col[e]))", "for e in range(n):\n                                if D[e] < b: b = min(b, D[e] + abs(u - col[e]))"),
                     ("for e in range(n): b = min(b, max(D[e], abs(u - col[e])))", "for e in range(n):\n                                if D[e] < b: b = min(b, max(D[e], abs(u - col[e])))")):
            assert t.count(x) == 1; t = t.replace(x, y)
        s = h + t
    m = types.ModuleType(f"v{block}{branch}"); exec(compile(s, m.__name__, "exec"), m.__dict__); return m
V = {(b, w): variant(b, w) for b, w in ((16, 0), (32, 0), (64, 0), (128, 0), (32, 1), (64, 1))}; r = np.random.default_rng(0); A = r.random((300, 6)); y0 = r.integers(0, 3, 300)
for v in V.values():
    for tn in ("min", "luk"): v.reduce("SCAN", A, y0, tnorm=tn)
print("table".ljust(28), *(f"{b}{'+branch' if w else ''}".rjust(10) for b, w in V))
for s in sys.argv[1:]:
    X, y, *_ = U.split(s, 1)
    for tn in ("min", "luk"):
        row = []; ref = None
        for v in V.values(): t = time.perf_counter(); R = v.reduce("SCAN", X, y, tnorm=tn); row.append(time.perf_counter() - t); ref = ref or R; assert R == ref
        print(f"{s} {tn}".ljust(28), *(f"{x:10.2f}" for x in row), flush=True)
