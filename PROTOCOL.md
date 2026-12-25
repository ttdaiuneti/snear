# Protocol of the experiments

## Order of the decisions

1. The parameters of SNEAR were chosen on five OpenML tables with 6 to 10 attributes (mammography, run-or-walk, htru2,
   magic-telescope, fried) and two synthetic tables. This gave leaf size 64, list limit 64 and constant 1400 (`tune.py`, `tune.log`).
   Several variants of FA-FPR+ were compared on tables of the study (`scans.py`, `scans2.py`, `scans3.py`), and the best one was kept, in favour of the baseline.
2. The study was then limited to tables with more than ten attributes. This limit was set after the trial runs. In them the control variant
   with one search per candidate was faster than SNEAR on run-or-walk, which has six attributes. The results on the five development tables are in the appendix
   of the paper and in `results/small.jsonl`. They enter no mean.
3. Code, parameters, tables and settings were fixed before the main measurements. The hashes are in `results/*.manifest.json`.
4. The measurements in `pairs`, `factors`, `scale`, `scale2`, `repeat`, `full`, `norounding`, `nofilter` and `prefix` were added after the main measurements, to explain and to check their results.
   `nofilter` runs the second group without the limit of 100 distinct values; there SNEAR is slower than FA-FPR+ on gisette with all 5000 attributes.
   All of them are reported.

## Tables

First group, at least 10^4 objects, every attribute numeric with at least 100 distinct values: internet-firewall, electrical-grid-stability, eeg-eye-state,
house-16h, hls4ml-jets, numerai28.6, creditcard, miniboone, jannis, vehicle-sensit, gas-drift. Tables with more than 10^5 objects were reduced to 10^5 by one stratified sample.
Second group, many attributes: scene, madelon, usps, isolet, gisette.

## Measurements

| Block | Setting | Folds | Methods |
|---|---|---|---|
| `main` | FRS-min, sigma = 0.25, 16 tables | 1 to 5 | `SHARED`, `TREE`, `SCAN`; `PLAIN` on fold 1 |
| `std` | FRS-min, sigma = standard deviation, 11 tables | 1 | `SHARED`, `TREE`, `SCAN` |
| `luk` | Lukasiewicz t-norm, sigma = 0.25, 11 tables | 1 | `SHARED`, `TREE`, `SCAN` |
| `parts` | SNEAR without lists, without separate searches, without both | 1 | `SHARED` |
| `sens` | leaf size, list limit and constant changed one at a time | 1 | `SHARED` |

- Time limit 900 s for each run. A method that exceeds it on fold 1 is not run on the other folds, and its ratio is a lower bound.
- One run at a time, one thread, a new process for each run. Compilation is not timed; the scaling by sigma is.
- All methods must return the same ordered reduct and the same Q after every step; `run.py` stops otherwise.
- Ratios to `PLAIN` use fold 1 only. Every ratio is reported, also where SNEAR is slower.
- The times for alpha = 0.99 and 0.95 are read from the same runs, at the step where the degree is reached.
- Accuracy: 3-NN and CART from scikit-learn with default settings, trained on the training part of the fold. No parameter was chosen by accuracy.

The manifests also list the hash of the planning file that this document replaces, and of `run.py` before its reference to that file was changed.
