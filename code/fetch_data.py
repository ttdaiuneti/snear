"""Downloads the 16 tables and the five development tables from OpenML and builds data/*.npz.   python fetch_data.py [TABLE...]      (needs scikit-learn and pandas)
First group: rows with a missing value are dropped, attributes are scaled to [0, 1] on the whole table (the runs scale them again on each training part), and a table with more
than 10^5 objects is replaced by one stratified sample of 10^5 (seed 0). The tables of this group went through two CSV files, which changes some values in the last bit; csv()
repeats this. Second group: numeric attributes without missing values and with at least 100 distinct values, not scaled.
Every table is compared with the SHA256 of the arrays used in the paper (data_hashes.json).   python fetch_data.py --hash   writes that file from data/*.npz."""
import hashlib, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.environ.get("DATA", os.path.join(HERE, "..", "data")); HASH = os.path.join(HERE, "data_hashes.json")
LARGE = {"electrical-grid-stability": 46298, "gas-drift": 1476, "eeg-eye-state": 1471, "house-16h": 821, "internet-firewall": 46936, "jannis": 41168, "numerai28-6": 23517, "vehicle-sensit": 357, "creditcard": 1597, "hls4ml-jets": 42468, "miniboone": 41150}
MANY = {"scene": 312, "madelon": 1485, "usps": 41070, "isolet": 300, "gisette": 1573}
DEV = {"mammography": 310, "run-or-walk": 40922, "htru2": 45558, "magic-telescope": 1120, "fried": 901}          # development tables, written to data/dev
path = lambda s: os.path.join(DATA, *(["dev"] if s in DEV else []), s + ".npz")
sha = lambda X, y: hashlib.sha256(np.ascontiguousarray(X, np.float64).tobytes() + np.ascontiguousarray(y, np.int64).tobytes()).hexdigest()


def frame(i):
    import pandas as pd
    from sklearn.datasets import fetch_openml
    kw = dict(data_id=i, parser="auto", n_retries=5, data_home=os.environ.get("OPENML_CACHE"))
    try: d = fetch_openml(as_frame=True, **kw); return d.data, d.target.astype(str).to_numpy()
    except ValueError as e:                                                    # sparse files are loaded as arrays
        if "parse" not in str(e): raise
        d = fetch_openml(as_frame=False, **kw); A = d.data.toarray() if hasattr(d.data, "toarray") else d.data; return pd.DataFrame(A, columns=[str(c) for c in d.feature_names]), pd.Series(d.target).astype(str).to_numpy()


def csv(f):
    import io, pandas as pd
    return pd.read_csv(io.StringIO(f.to_csv(index=False, float_format="%.17g")))


def build(s):
    if s in LARGE or s in DEV:
        import pandas as pd
        f, t = frame({**LARGE, **DEV}[s]); f = csv(f); ok = f.notna().all(axis=1).to_numpy(); X = f[ok].to_numpy(float); y = np.unique(t[ok], return_inverse=True)[1]; lo, hi = X.min(0), X.max(0); X = csv(pd.DataFrame((X - lo) / np.where(hi > lo, hi - lo, 1.0), columns=f.columns)).to_numpy(float)
        if len(y) > 10 ** 5:
            from sklearn.model_selection import train_test_split
            i = np.sort(train_test_split(np.arange(len(y)), train_size=10 ** 5, stratify=y, random_state=0)[0]); X, y = X[i], y[i]
    else: f, t = frame(MANY[s]); f = f.select_dtypes("number"); f = f.loc[:, f.notna().all()]; f = f.loc[:, f.nunique() >= 100]; X = f.to_numpy(float); y = np.unique(t, return_inverse=True)[1]
    return X, y


if __name__ == "__main__":
    if sys.argv[1:] == ["--hash"]:
        out = {}
        for s in (*LARGE, *MANY, *DEV):
            with np.load(path(s)) as z: out[s] = dict(sha256=sha(z["X"], z["y"]), n=len(z["y"]), m=z["X"].shape[1])
        json.dump(out, open(HASH, "w"), indent=1); sys.exit()
    ref = json.load(open(HASH)); os.makedirs(os.path.join(DATA, "dev"), exist_ok=True)
    for s in sys.argv[1:] or (*LARGE, *MANY, *DEV):
        X, y = build(s); same = sha(X, y) == ref[s]["sha256"]; p = path(s); print(s, X.shape, "same arrays as in the paper" if same else "DIFFERENT", flush=True)
        if same and not os.path.exists(p): np.savez(p, X=X, y=y)
