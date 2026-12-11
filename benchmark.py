"""Benchmark for Case Study 21.  Run with:  python benchmark.py

Three kinds of eligibility graph (staff count = shift count = n):
  sparse : each staff eligible for about 3 random shifts
  dense  : each staff eligible for each shift with probability 0.5
  trap   : built so that greedy makes the worst choice (greedy gets n/2)

For each (graph type, size, algorithm) we record:
  - matching size, and whether it is valid and maximum
  - runtime: 5 repeats -> median, min, max   (time.perf_counter)
  - operations: number of edges examined
  - peak extra memory during the algorithm (tracemalloc, separate run so it
    does not slow down the timed runs)
Results go to results.csv; the graph goes to benchmark_graph.png.
To redraw the graph only:  python benchmark.py --plot-only
"""

import csv
import platform
import random
import statistics
import time
import tracemalloc

from matching import (augmenting_path_matching, greedy_matching,
                      greedy_then_augment, is_maximum, validate_matching)

SEED = 2026
REPEATS = 5
SIZES = [250, 500, 1000, 2000]


def make_sparse(n, rng, avg_degree=3):
    return {f"P{i}": rng.sample(range(n), avg_degree) for i in range(n)}


def make_dense(n, rng, p=0.5):
    return {f"P{i}": [j for j in range(n) if rng.random() < p] for i in range(n)}


def make_trap(n, rng=None):
    half = n // 2
    g = {}
    for i in range(half):
        g[f"F{i}"] = [i, half + i]      # flexible staff, "rigid's" shift first
    for i in range(half):
        g[f"R{i}"] = [i]                # rigid staff: only one option
    return g


GENERATORS = {"sparse": make_sparse, "dense": make_dense, "trap": make_trap}
ALGORITHMS = {"greedy": greedy_matching, "augmenting": augmenting_path_matching,
              "hybrid": greedy_then_augment}
# Plain augmenting path on dense n=2000 needs ~600M edge checks (minutes per
# run in Python), so it is skipped; see the report.
SKIP = {("dense", 2000, "augmenting")}


def main():
    print(f"Python {platform.python_version()} on {platform.machine()} "
          f"({platform.system()}), seed={SEED}, repeats={REPEATS}")
    rows = []
    for gname, gen in GENERATORS.items():
        for n in SIZES:
            rng = random.Random(SEED + n)
            graph = gen(n, rng)
            edges = sum(len(v) for v in graph.values())
            for aname, algo in ALGORITHMS.items():
                if (gname, n, aname) in SKIP:
                    continue
                times = []
                for _ in range(REPEATS):
                    t0 = time.perf_counter()
                    result, ops = algo(graph)
                    times.append(time.perf_counter() - t0)
                tracemalloc.start()
                algo(graph)
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                valid = validate_matching(graph, result) == []
                maximum = is_maximum(graph, result)
                row = {
                    "graph": gname, "n": n, "edges": edges, "algorithm": aname,
                    "matching_size": len(result), "valid": valid,
                    "maximum": maximum, "ops": ops,
                    "median_ms": round(statistics.median(times) * 1000, 3),
                    "min_ms": round(min(times) * 1000, 3),
                    "max_ms": round(max(times) * 1000, 3),
                    "peak_kb": round(peak / 1024, 1),
                }
                rows.append(row)
                print(row, flush=True)
    with open("results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    draw_graph(rows)


def draw_graph(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    colors = {"greedy": "#d1495b", "augmenting": "#2e86ab", "hybrid": "#3a7d44"}
    styles = {"sparse": "-", "dense": "--", "trap": ":"}

    # Left: matching size as % of the maximum
    ax = axes[0]
    for g in GENERATORS:
        best = {r["n"]: r["matching_size"] for r in rows
                if r["graph"] == g and r["algorithm"] == "hybrid"}
        ys = [100 * r["matching_size"] / best[r["n"]] for r in rows
              if r["graph"] == g and r["algorithm"] == "greedy"]
        ax.plot(SIZES, ys, styles[g], marker="o", color=colors["greedy"],
                label=f"greedy, {g}")
    ax.axhline(100, color=colors["augmenting"], label="augmenting & hybrid (always 100%)")
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks(SIZES, [str(s) for s in SIZES])
    ax.set_ylim(40, 105)
    ax.set_xlabel("Number of staff (= number of shifts)")
    ax.set_ylabel("Matching size, % of maximum")
    ax.set_title("Figure 1a. Quality: greedy vs maximum")
    ax.legend(fontsize=8, loc="center right")
    ax.grid(alpha=0.3)

    # Right: median runtime
    ax = axes[1]
    for g in GENERATORS:
        for a in ALGORITHMS:
            pts = [(r["n"], r["median_ms"]) for r in rows
                   if r["graph"] == g and r["algorithm"] == a]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], styles[g], marker="o", color=colors[a],
                    label=f"{a}, {g}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([], minor=True)
    ax.set_xticks(SIZES, [str(s) for s in SIZES])
    ax.set_xlabel("Number of staff (= number of shifts)")
    ax.set_ylabel("Median runtime (ms, log scale)")
    ax.set_title("Figure 1b. Runtime (median of 5 runs)")
    ax.legend(fontsize=6.5, ncol=3, loc="upper left")
    ax.grid(alpha=0.3, which="both")

    fig.tight_layout()
    fig.savefig("benchmark_graph.png", dpi=150)
    print("saved benchmark_graph.png")


def plot_only():
    """Redraw the graph from an existing results.csv (no re-timing)."""
    with open("results.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["n"] = int(r["n"])
        r["matching_size"] = int(r["matching_size"])
        r["median_ms"] = float(r["median_ms"])
    draw_graph(rows)


if __name__ == "__main__":
    import sys
    if "--plot-only" in sys.argv:
        plot_only()
    else:
        main()
