# SNEAR: shared nearest-enemy search for fuzzy-rough attribute reduction

Code and raw results for the manuscript

> T.D. Tran, *Shared nearest-enemy search for fast and exact fuzzy-rough attribute reduction*.

In every step of the greedy procedure, SNEAR makes one search per object on the attributes selected so far and obtains from it the
exact degrees of the object for all candidate attributes. It returns the ordered reduct of the standard procedure for the fuzzy
dependency degree. FA-FPR is our implementation of the published algorithm (Qian et al., 2015), not the software of its authors.

## Use

```
pip install -r requirements.txt
cd code
python -c "
import numpy as np, frs3
X = np.random.default_rng(0).random((2000, 12)); y = (X[:, 0] + X[:, 1] > 1).astype(int)
print(frs3.reduce('SHARED', X, y, 0.25, 'min'))"
```

`reduce(method, X, y, sigma, tnorm, alpha)` expects attributes scaled to [0, 1]. `sigma` is a number or `"std"`, `tnorm` is `"min"` or `"luk"`.

## Names

| In the code | In the paper |
|---|---|
| `SHARED` | SNEAR |
| `SCAN` | FA-FPR+, the strengthened version |
| `PLAIN` | FA-FPR |
| `TREE` | KD-Sep, the control variant with one search per candidate |
| `MAT` | FA-FPR+ with stored similarities (`scans4.py`) |

## Contents

| Path | Content |
|---|---|
| `PROTOCOL.md` | what was measured, and in which order the decisions were made |
| `code/frs3.py` | the four methods |
| `code/fetch_data.py` | downloads all tables from OpenML, prepares them and compares them with `data_hashes.json` |
| `code/run.py`, `unit.py` | the main experiments, one process for each run |
| `code/accuracy.py`, `prefix.py`, `pairs.py`, `factors.py`, `scale.py`, `scale2.py`, `repeat.py`, `small.py`, `full.py`, `nofilter.py` | the other experiments of Section 5 and the appendix |
| `code/check.py`, `adv.py`, `verify_theory.py`, `verify_necessity.py`, `check_grid.py`, `norounding.py`, `norounding_all.py`, `check_radius.py`, `madelon_tie.py`, `madelon_tie5.py` | tests of the implementation and of the theorems |
| `code/tune.py` | choice of the parameters on the development tables |
| `code/scans.py`, `scans2.py`, `scans3.py`, `scans4.py` | the variants of FA-FPR+ that we tried |
| `code/make_tables.py`, `make_datasets.py`, `toy.py` | all tables, figures and numbers of the paper |
| `results/*.jsonl` | raw records: one line for each run, with time, peak memory, ordered reduct and the value of Q after every step |
| `results/*.manifest.json` | hashes of code and data, settings and versions |
| `paper/tables/` | the generated tables and figures |

## Tables and figures from the raw results

```
cd code && python make_tables.py
```

`make_datasets.py`, which writes the table of the datasets, needs the data as well. `make_tables.py` checks the raw records first: complete blocks, equal hashes, equal reducts and equal values of Q after every step.

## Running the experiments again

```
cd code
python fetch_data.py                      # about 0.5 GB
RESULTS=../my_results python run.py main  # also: std luk parts sens
```

`run.py` compares the hashes of the `.npz` files with those of an existing block, so use a new folder for new results. The times in the
paper come from an Apple M4 Pro with 48 GB of memory, macOS, one thread for each run.

## Licence

MIT for the code. The datasets belong to their owners and are not included; `fetch_data.py` downloads them from OpenML.
