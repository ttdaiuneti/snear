"""Length of the prefix chosen by validation inside the training part (Section 5.6), for 3-NN and CART.   python prefix.py [PROCESSES]
The ordered reduct for alpha = 1 comes from results/main.jsonl (training part of the fold). The training part is split once more, stratified, seed 0: a fifth of it, at most 5000 objects, is
the validation part. Sixteen lengths between 1 and |R| in geometric progression are tried. Rule: the smallest length whose validation accuracy is within one standard error of the best.
The classifier is then trained on the whole training part with the chosen prefix and tested on the held-out part of the fold, which is used for nothing else."""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
import json, sys
from multiprocessing import Pool
import numpy as np
import accuracy as A, unit as U
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
OUT = os.path.join(U.HERE, "..", "results", "prefix.jsonl"); POINTS = 16; MOST = 5000


def job(r):
    Xa, ya, Xb, yb = U.split(r["dataset"], r["fold"]); assert U.SEEN[r["dataset"]] == r["data_sha"], "data changed"; P = r["R"]; L = sorted({int(round(v)) for v in np.geomspace(1, len(P), POINTS)}); nv = min(MOST, len(ya) // 5)
    a, b = next(StratifiedShuffleSplit(1, test_size=nv, random_state=0).split(np.zeros(len(ya)), ya)); rec = []
    for name, make in A.CLF.items():
        v = []
        for k in L: c = sorted(P[:k]); v.append(float(accuracy_score(ya[b], make().fit(Xa[a][:, c], ya[a]).predict(Xa[b][:, c]))))
        e = max(v); k = next(k for k, q in zip(L, v) if q >= e - np.sqrt(e * (1 - e) / nv)); c = sorted(P[:k]); p = make().fit(Xa[:, c], ya).predict(Xb[:, c])
        rec.append(dict(dataset=r["dataset"], fold=r["fold"], clf=name, n_valid=nv, lengths=L, valid=v, size=k, R=P[:k], acc=float(accuracy_score(yb, p)), bacc=float(balanced_accuracy_score(yb, p)), data_sha=r["data_sha"]))
    return rec


if __name__ == "__main__":
    rows = [r for r in map(json.loads, open(A.MAIN)) if r["method"] == "SHARED"]; assert len(rows) == 80 and all(r["status"] == "ok" for r in rows); rows.sort(key=lambda r: -r["n_train"] * r["d"])
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p: out = [x for rec in p.imap_unordered(job, rows, chunksize=1) for x in rec]
    out.sort(key=lambda x: (x["dataset"], x["fold"], x["clf"])); assert len(out) == 160
    with open(OUT, "w") as h: h.writelines(json.dumps(x) + "\n" for x in out)
