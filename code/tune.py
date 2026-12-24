"""Choice of LEAF, KEEP and COST on tables that are not in the study: five tables with 6 to 10 attributes and two synthetic ones.
Each cell: best of three runs, in seconds; last line: geometric mean of time / (best of the row)."""
import time, numpy as np, unit as U, frs3 as f
def synth(n, m, k, seed):
    r = np.random.default_rng(seed); c = r.random((k * 3, m)); y = r.integers(0, k * 3, n); X = c[y] + .15 * r.standard_normal((n, m)); X[:, m // 2:] = r.random((n, m - m // 2)); X -= X.min(0); return X / X.max(0), y % k
D = {s: U.split(s, 1)[:2] for s in ("mammography", "run-or-walk", "htru2", "magic-telescope", "fried")}; D["synth 2 classes"] = synth(20000, 40, 2, 1); D["synth 12 classes"] = synth(20000, 40, 12, 2); f.warm()
def table(name, grid, **fix):
    T = []
    for s, (X, y) in D.items():
        row = []; ref = None
        for g in grid:
            b = 9e9
            for _ in range(3): t = time.perf_counter(); R = f.reduce("SHARED", X, y, **{**fix, name: g}); b = min(b, time.perf_counter() - t)
            ref = ref or R; assert R == ref; row.append(b)
        T.append(row); print(f"  {s:18s}", *(f"{v:7.3f}" for v in row), flush=True)
    T = np.array(T); print(name, grid, "geometric mean:", *(f"{v:.3f}" for v in np.exp(np.log(T / T.min(1, keepdims=True)).mean(0))), flush=True)
table("leaf", (16, 32, 64, 128)); table("keep", (0, 16, 64, 128, 256, 512)); table("cost", (0, 350, 700, 1400, 2800, 5600, 1e18))
