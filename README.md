# Case Study 21 – Bipartite Matching for Staff Allocation

Assign staff to shifts so that as many shifts as possible are filled,
using only eligible (staff, shift) pairs, with each person and each shift
used at most once.

## Files

| File | What it is |
|---|---|
| `matching.py` | The algorithms: greedy (baseline), augmenting path (Kuhn), hybrid (greedy + augmenting), brute-force oracle, validator, maximum check |
| `test_matching.py` | 14 tests: hand-worked examples, scenario checks, validator checks, 500 random graphs vs the oracle |
| `benchmark.py` | Benchmarks on sparse, dense and "greedy trap" graphs; writes `results.csv` and `benchmark_graph.png` |
| `results.csv` | Measured results (median/min/max of 5 runs, operation counts, memory, validity) |
| `benchmark_graph.png` | Figure 1: matching quality and runtime |

## How to run (Python 3.9+; matplotlib only needed for the graph)

```
python matching.py                     # small worked example
python -m unittest test_matching -v    # all tests
python benchmark.py                    # full benchmark (a few minutes)
python benchmark.py --plot-only        # redraw the graph from results.csv
```

## Expected output of `python matching.py`

```
Greedy          : {'Asha': 'Mon-AM', 'Chen': 'Mon-PM'} size 2 ops 3
Augmenting path : {'Ben': 'Mon-AM', 'Asha': 'Mon-PM', 'Chen': 'Tue-AM'} size 3 ops 9
Greedy + augment: {'Ben': 'Mon-AM', 'Asha': 'Mon-PM', 'Chen': 'Tue-AM'} size 3 ops 8
Oracle max size : 3
```

## Measured on

Python 3.13.18, Linux x86-64, Intel Xeon @ 2.10 GHz (2 cores). Seed 2026 + n.
