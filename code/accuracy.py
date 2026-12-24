"""Test accuracy of 3-NN and CART on the attributes kept at alpha = 0.95, 0.99, 1 and on all attributes (PROTOCOL.md).   python accuracy.py [PROCESSES]
Subsets are read from the trajectories in results/main.jsonl (method SHARED); columns are taken in increasing order, so that equal sets give equal inputs."""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
import json, sys, time
from multiprocessing import Pool
import numpy as np, sklearn
import unit as U
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
OUT = os.path.join(U.HERE, "..", "results", "accuracy.jsonl"); MAIN = os.path.join(U.HERE, "..", "results", "main.jsonl"); ALPHA = (0.95, 0.99, 1.0)
CLF = {"3-NN": lambda: KNeighborsClassifier(n_neighbors=3, weights="uniform", metric="minkowski", p=2, algorithm="auto"),
       "CART": lambda: DecisionTreeClassifier(criterion="gini", splitter="best", max_depth=None, min_samples_split=2, min_samples_leaf=1, random_state=0)}


def subsets(r):
    """Attribute sets at each alpha: the first step whose value reaches alpha Q(C)."""
    q = [t for t in r["trace"] if t[0] == "all"][0][2]; s = [t for t in r["trace"] if t[0] == "step"]; assert q > 0 and [t[1] for t in s][:len(r["R"])] == r["R"], (r["dataset"], r["fold"])
    out = {}
    for a in ALPHA:
        k = next((i + 1 for i, t in enumerate(s) if t[2] >= a * q), None); out[str(a)] = None if k is None else sorted(r["R"][:k])
    out["all"] = list(range(r["d"])); return out


def job(r):
    Xa, ya, Xb, yb = U.split(r["dataset"], r["fold"]); assert U.SEEN[r["dataset"]] == r["data_sha"], "data changed"; S = subsets(r); done = {}; rec = []; c = np.unique(ya, return_counts=True); maj = float(np.mean(yb == c[0][c[1].argmax()]))
    for a, R in S.items():
        for name, make in CLF.items():
            if R is None: rec.append(dict(dataset=r["dataset"], fold=r["fold"], alpha=a, clf=name, size=None, status="not reached")); continue
            k = (name, tuple(R))
            if k not in done: p = make().fit(Xa[:, R], ya).predict(Xb[:, R]); done[k] = (float(accuracy_score(yb, p)), float(balanced_accuracy_score(yb, p)))
            rec.append(dict(dataset=r["dataset"], fold=r["fold"], alpha=a, clf=name, d=r["d"], size=len(R), R=R, acc=done[k][0], bacc=done[k][1], majority=maj, n_test=len(yb), data_sha=r["data_sha"], sklearn=sklearn.__version__, status="ok"))
    return rec


if __name__ == "__main__":
    rows = [json.loads(l) for l in open(MAIN)]; rows = [r for r in rows if r["method"] == "SHARED"]; assert len(rows) == 80 and all(r["status"] == "ok" for r in rows)
    old = [json.loads(l) for l in open(OUT)] if os.path.exists(OUT) else []; have = {(r["dataset"], r["fold"]) for r in old}; todo = [r for r in rows if (r["dataset"], r["fold"]) not in have]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p, open(OUT, "a") as h:
        for rec in p.imap_unordered(job, todo, chunksize=1):
            h.writelines(json.dumps(x) + "\n" for x in rec); h.flush(); print(time.strftime("%H:%M:%S"), rec[0]["dataset"], rec[0]["fold"], flush=True)
