"""Compare the two counters (Qwen2.5-VL-3B vs OWLv2) on real photos and on the generated images.

Outputs (experiments/results/compare/):
  counter_validation_summary.csv   accuracy of each counter on the CountBenchQA test half
  counter_agreement.csv            how often the two counters give the same count on generated images
  claim_check_both.csv             claim buckets measured with each counter
  fig6_counters_on_real_photos.png, fig7_claim_both_counters.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = "experiments/results"
OUT = os.path.join(R, "compare")
BLUE, ORANGE, MUTED, GRID, TEXT = "#257de0", "#f47230", "#666666", "#e6e6e6", "#191919"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    os.makedirs(OUT, exist_ok=True)
    vlm_v = json.load(open(os.path.join(R, "vlm_validation.json")))
    owl_v = json.load(open(os.path.join(R, "counter_validation.json")))
    rows = [{"counter": "Qwen2.5-VL-3B", **vlm_v["test"]},
            {"counter": f"OWLv2 (best settings: '{owl_v['best_template']}', thr {owl_v['best_threshold']}, "
                        f"iou {owl_v['best_iou']})", **owl_v["test"]},
            {"counter": "OWLv2 (original plural query)", **owl_v["reference_plural_template_test"]}]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "counter_validation_summary.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))

    # fig 6: both counters on real photos, exact accuracy per true count
    ks = sorted(int(k) for k in vlm_v["test_by_count"])
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    style(ax)
    x = np.arange(len(ks))
    ax.bar(x - 0.2, [vlm_v["test_by_count"][str(k)]["exact"] for k in ks], 0.38, color=BLUE,
           label=f"Qwen2.5-VL-3B (overall {vlm_v['test']['exact']:.0%})")
    ax.bar(x + 0.2, [owl_v["test_by_count"][str(k)]["exact"] for k in ks], 0.38, color=ORANGE,
           label=f"OWLv2 (overall {owl_v['test']['exact']:.0%})")
    ax.set_xticks(x)
    ax.set_xticklabels(ks)
    ax.set(xlabel="True number of objects (CountBenchQA test half, real photos)",
           ylabel="Exact-count accuracy", ylim=(0, 1))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig6_counters_on_real_photos.png"), dpi=200)
    plt.close(fig)

    # agreement on generated images
    v = pd.read_csv(os.path.join(R, "counts_vlm.csv"))
    o = pd.read_csv(os.path.join(R, "counts.csv"))
    m = v.merge(o[["path", "predicted"]], on="path")
    m["agree"] = (m.predicted_vlm == m.predicted).astype(int)
    m["both_correct"] = ((m.predicted_vlm == m.requested) & (m.predicted == m.requested)).astype(int)
    agree = m.groupby(["model", "requested"]).agree.mean().unstack(0).round(3)
    agree.to_csv(os.path.join(OUT, "counter_agreement.csv"))
    print("\nagreement overall:", round(m.agree.mean(), 3))

    main = m[(m.wording == "word") & (m.steps == 1)].copy()
    main["bucket"] = main.requested.map(lambda n: "2-3" if 2 <= n <= 3 else "6-10" if n >= 6 else None)
    main = main.dropna(subset=["bucket"])
    claim = (main.groupby(["model", "bucket"])
             .apply(lambda g: pd.Series({"acc_vlm": (g.predicted_vlm == g.requested).mean(),
                                         "acc_owl": (g.predicted == g.requested).mean(),
                                         "agreement": g.agree.mean(), "n": len(g)}))
             .reset_index())
    claim.to_csv(os.path.join(OUT, "claim_check_both.csv"), index=False)
    print("\n", claim.round(3).to_string(index=False))

    # fig 7: SDXL-Turbo accuracy vs count measured by each counter (main setting)
    mm = m[(m.wording == "word") & (m.steps == 1)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, model, name in zip(axes, ["sdxl-turbo", "sd-turbo"], ["SDXL-Turbo", "SD-Turbo"]):
        style(ax)
        g = mm[mm.model == model]
        for col, c, lab in [("predicted_vlm", BLUE, "Qwen2.5-VL-3B counter"), ("predicted", ORANGE, "OWLv2 counter")]:
            acc = (g[col] == g.requested).groupby(g.requested).mean()
            ax.plot(acc.index, acc.values, color=c, lw=2, marker="o", ms=5, markeredgecolor="white",
                    markeredgewidth=1.2, label=lab)
        ax.axhline(0.5, ls="--", lw=1, color=MUTED)
        ax.axhline(0.2, ls=":", lw=1, color=MUTED)
        ax.set_title(name, fontsize=11, loc="left")
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("Requested number of objects")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].set_ylabel("Exact-count accuracy")
    axes[0].set_ylim(0, 1)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig7_claim_both_counters.png"), dpi=200)
    plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
