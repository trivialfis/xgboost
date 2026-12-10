"""Compare in-memory CUDA hist training on master and a candidate build.

Run the same script on the same GPU with each build's Python environment:

    python benchmark_gpu_hist.py run master.csv
    python benchmark_gpu_hist.py run branch.csv
    python benchmark_gpu_hist.py plot master.csv branch.csv speedup.png

Each shape has 2**23 dense float32 entries. Increasing the width increases the
bytes per node histogram while holding the input size fixed. Depths 4, 8 and
10 take depthwise from small batches to levels wider than the histogram
workspace on the wider inputs. Lossguide expands one node at a time. Use
--cache-nodes 8 on both runs to stress parent eviction in a separate comparison.
"""

import argparse
import csv
from itertools import product
from time import perf_counter

import numpy as np

SHAPES = [(262144, 32), (32768, 256), (8192, 1024)]
DEPTHS = [4, 8, 12]
POLICIES = ["depthwise", "lossguide"]
CASE = ["rows", "features", "policy", "depth", "cache_nodes", "rounds"]


def run(args):
    import cupy as cp
    import xgboost as xgb

    print(f"Training with {xgb.build_info()['libxgboost']}", flush=True)
    params = {"device": "cuda", "tree_method": "hist", "max_bin": 256, "seed": 0}
    if args.cache_nodes is not None:
        params["max_cached_hist_node"] = args.cache_nodes

    with open(args.output, "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow([*CASE, "repeat", "seconds"])
        for rows, features in SHAPES:
            X = np.random.default_rng(0).random((rows, features), dtype=np.float32)
            y = X[:, :8].sum(axis=1)
            data = xgb.QuantileDMatrix(
                cp.asarray(X), cp.asarray(y), max_bin=params["max_bin"]
            )
            del X, y
            for policy, depth in product(POLICIES, DEPTHS):
                params.update(grow_policy=policy, max_depth=depth)
                case = (
                    rows,
                    features,
                    policy,
                    depth,
                    args.cache_nodes or "default",
                    args.rounds,
                )
                xgb.train(params, data, num_boost_round=1)  # Untimed warm-up.
                for repeat in range(1, args.repeats + 1):
                    cp.cuda.runtime.deviceSynchronize()
                    start = perf_counter()
                    booster = xgb.train(params, data, num_boost_round=args.rounds)
                    cp.cuda.runtime.deviceSynchronize()
                    seconds = perf_counter() - start
                    del booster
                    writer.writerow([*case, repeat, seconds])
                    out.flush()
                    print(
                        f"{rows}x{features} {policy} depth={depth} "
                        f"repeat={repeat}: {seconds:.3f}s",
                        flush=True,
                    )
            del data


def plot(args):
    import matplotlib
    import pandas as pd

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def medians(path):
        return pd.read_csv(path).groupby(CASE)["seconds"].median()

    master, branch = medians(args.master), medians(args.branch)
    if not master.index.equals(branch.index):
        raise ValueError("Master and branch timings cover different cases or settings.")
    speedup = (master / branch).droplevel(["cache_nodes", "rounds"])
    limit = max(0.01, np.abs(np.log2(speedup)).max())
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained", sharey=True)
    for ax, policy in zip(axes, POLICIES):
        table = speedup.xs(policy, level="policy").unstack("depth")
        values = table.loc[SHAPES, DEPTHS].to_numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"Missing or invalid timings for {policy}.")
        ax.imshow(np.log2(values), cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
        for (i, j), value in np.ndenumerate(values):
            color = "white" if abs(np.log2(value)) > 0.6 * limit else "black"
            ax.text(j, i, f"{value:.2f}×", ha="center", va="center", color=color)
        ax.set(
            title=policy,
            xlabel="Maximum tree depth",
            xticks=range(len(DEPTHS)),
            xticklabels=DEPTHS,
            yticks=range(len(SHAPES)),
            yticklabels=[f"{r:,} × {c:,}" for r, c in SHAPES],
        )
    axes[0].set_ylabel("Rows × features")
    fig.suptitle("Median training time, master / branch\nBlue (>1×) favors the branch")
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("run", help="time the active XGBoost build")
    train.add_argument("output", help="output CSV path")
    train.add_argument("--rounds", type=int, default=10)
    train.add_argument("--repeats", type=int, default=3)
    train.add_argument("--cache-nodes", type=int, help="override max_cached_hist_node")
    compare = sub.add_parser("plot", help="compare two timing CSVs")
    compare.add_argument("master")
    compare.add_argument("branch")
    compare.add_argument("output", help="output heatmap path, e.g. speedup.png")
    args = parser.parse_args()
    if args.command == "run":
        if min(args.rounds, args.repeats) < 1 or (
            args.cache_nodes is not None and args.cache_nodes < 1
        ):
            parser.error("rounds, repeats and cache-nodes must be positive")
        run(args)
    else:
        plot(args)
