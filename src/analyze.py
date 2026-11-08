"""Turn counts.csv into the numbers and plots the claim needs.

Outputs:
  accuracy_by_count.csv     exact-count accuracy per model / wording / steps / count
  claim_check.csv           accuracy for counts 2-3 vs 6-10, with 95% bootstrap CIs
  accuracy_vs_count.png     one line per model (and wording)
  hand_check.csv            random sample to label by hand (fill in the 'human' column)
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def bootstrap_ci(x, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", default="experiments/results/counts.csv")
    ap.add_argument("--outdir", default="experiments/results")
    ap.add_argument("--hand-sample", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.counts)
    df["correct"] = (df["predicted"] == df["requested"]).astype(int)
    df["error"] = df["predicted"] - df["requested"]
    keys = ["model", "wording", "steps"]

    by_count = df.groupby(keys + ["requested"]).agg(
        accuracy=("correct", "mean"), mean_error=("error", "mean"), n=("correct", "size")).reset_index()
    by_count.to_csv(os.path.join(args.outdir, "accuracy_by_count.csv"), index=False)

    rows = []
    for name, g in df.groupby(keys):
        for bucket, lo, hi in [("2-3", 2, 3), ("6-10", 6, 10)]:
            x = g[(g.requested >= lo) & (g.requested <= hi)]["correct"]
            if len(x) == 0:
                continue
            ci = bootstrap_ci(x)
            rows.append(dict(zip(keys, name), bucket=bucket, accuracy=x.mean(),
                             ci_low=ci[0], ci_high=ci[1], n=len(x)))
    claim = pd.DataFrame(rows)
    claim.to_csv(os.path.join(args.outdir, "claim_check.csv"), index=False)
    print(claim.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, g in by_count.groupby(keys):
        ax.plot(g["requested"], g["accuracy"], marker="o", label="/".join(map(str, name)))
    ax.axhline(0.5, ls="--", lw=0.8, color="gray")
    ax.axhline(0.2, ls=":", lw=0.8, color="gray")
    ax.set_xlabel("Requested count")
    ax.set_ylabel("Exact-count accuracy")
    ax.set_xticks(range(1, 11))
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "accuracy_vs_count.png"), dpi=150)

    if args.hand_sample:
        sample = df.sample(n=min(args.hand_sample, len(df)), random_state=0)
        sample = sample[["path", "prompt", "requested", "predicted"]].assign(human="")
        sample.to_csv(os.path.join(args.outdir, "hand_check.csv"), index=False)


if __name__ == "__main__":
    main()
