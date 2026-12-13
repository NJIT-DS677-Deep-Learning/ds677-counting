"""Turn the counting results into the tables and figures used in the report.

Run once per counter:
  python src/analyze.py --counter vlm   # main counter (Qwen2.5-VL-3B): counts_vlm.csv, vlm_validation.json
  python src/analyze.py --counter owl   # cross-check (OWLv2): counts.csv, detections.jsonl, counter_validation.json

Outputs (experiments/results/<counter>/ and experiments/results/<counter>/figures/):
  accuracy_by_count.csv, claim_check.csv, replication.csv, wording_effect.csv,
  steps_effect.csv, error_direction.csv, per_object.csv, threshold_sensitivity.csv,
  hand_check.csv and the PNG figures.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torchvision.ops import nms

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_COLOR = {"sdxl-turbo": BLUE, "sd-turbo": ORANGE}
MODEL_NAME = {"sdxl-turbo": "SDXL-Turbo", "sd-turbo": "SD-Turbo", "sd21": "SD v2.1-base", "sd15": "SD v1.5"}
WORDING_COLOR = {"word": BLUE, "digit": ORANGE, "exactly": AQUA}
WORDING_NAME = {"word": '"five apples"', "digit": '"5 apples"', "exactly": '"exactly five apples"'}
PUBLISHED = {"sd15": 0.35, "sd21": 0.44}   # GenEval Table 2, counting column
MAIN = dict(wording="word", steps=1)        # setting the claim is tested on


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def boot_ci(x, n_boot=4000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def summarize(x):
    lo, hi = boot_ci(x)
    return pd.Series({"accuracy": np.mean(x), "ci_low": lo, "ci_high": hi, "n": len(x)})


def bucket(n):
    return "1" if n == 1 else "2-3" if n <= 3 else "4-5" if n <= 5 else "6-10"


def recount(dets, thr, iou=0.5):
    s = torch.tensor(dets["scores"], dtype=torch.float32)
    if len(s) == 0 or (s >= thr).sum() == 0:
        return 0
    keep = s >= thr
    b = torch.tensor(dets["boxes"], dtype=torch.float32).reshape(-1, 4)[keep]
    return int(len(nms(b, s[keep], iou)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="experiments/results")
    ap.add_argument("--counter", choices=["vlm", "owl"], default="vlm")
    ap.add_argument("--hand-sample", type=int, default=60)
    args = ap.parse_args()
    IN = args.results
    R = os.path.join(IN, args.counter)
    F = os.path.join(R, "figures")
    os.makedirs(F, exist_ok=True)
    if args.counter == "vlm":
        df = pd.read_csv(os.path.join(IN, "counts_vlm.csv")).rename(columns={"predicted_vlm": "predicted"})
        val = json.load(open(os.path.join(IN, "vlm_validation.json")))
        counter_name = "Qwen2.5-VL-3B counter"
    else:
        df = pd.read_csv(os.path.join(IN, "counts.csv"))
        val = json.load(open(os.path.join(IN, "counter_validation.json")))
        counter_name = f"OWLv2 counter (threshold {val['best_threshold']})"
    print(f"{len(df)} images, counter = {counter_name}")
    df["correct"] = (df.predicted == df.requested).astype(int)
    df["error"] = df.predicted - df.requested
    df["bucket"] = df.requested.map(bucket)
    turbo = df[df.model.isin(["sd-turbo", "sdxl-turbo"]) & (df.wording != "geneval")]
    main_df = turbo[(turbo.wording == MAIN["wording"]) & (turbo.steps == MAIN["steps"])]

    # ---- accuracy by requested count (all turbo settings)
    by_count = (turbo.groupby(["model", "wording", "steps", "requested"])
                .apply(lambda g: summarize(g.correct)).reset_index())
    by_count["mean_error"] = turbo.groupby(["model", "wording", "steps", "requested"]).error.mean().values
    by_count.to_csv(os.path.join(R, "accuracy_by_count.csv"), index=False)

    # ---- claim check (main setting)
    claim = (main_df[main_df.bucket.isin(["2-3", "6-10"])]
             .groupby(["model", "bucket"]).apply(lambda g: summarize(g.correct)).reset_index())
    claim.to_csv(os.path.join(R, "claim_check.csv"), index=False)
    print("\nCLAIM CHECK (wording=word, steps=1)\n", claim.to_string(index=False))

    # ---- replication anchor (GenEval prompts, counts 2-4)
    rep = df[df.wording == "geneval"]
    if len(rep):
        rows = []
        for m, g in rep.groupby("model"):
            s = summarize(g.correct)
            rows.append({"model": m, "ours_owlv2": s.accuracy, "ci_low": s.ci_low, "ci_high": s.ci_high,
                         "n_images": int(s.n), "published_geneval": PUBLISHED.get(m, np.nan)})
        rep_t = pd.DataFrame(rows)
        rep_t.to_csv(os.path.join(R, "replication.csv"), index=False)
        print("\nREPLICATION\n", rep_t.to_string(index=False))

    # ---- wording effect (steps=1)
    w1 = turbo[turbo.steps == 1]
    word = (w1.groupby(["model", "wording", "bucket"]).apply(lambda g: summarize(g.correct)).reset_index())
    overall = (w1.groupby(["model", "wording"]).apply(lambda g: summarize(g.correct)).reset_index()
               .assign(bucket="all 1-10"))
    wording_t = pd.concat([overall, word]).sort_values(["model", "wording", "bucket"])
    wording_t.to_csv(os.path.join(R, "wording_effect.csv"), index=False)
    print("\nWORDING (overall)\n", overall.to_string(index=False))

    # ---- steps effect (wording=word)
    st = turbo[turbo.wording == "word"]
    if st.steps.nunique() > 1:
        steps_t = st.groupby(["model", "steps", "bucket"]).apply(lambda g: summarize(g.correct)).reset_index()
        steps_t.to_csv(os.path.join(R, "steps_effect.csv"), index=False)
        print("\nSTEPS\n", steps_t.to_string(index=False))

    # ---- error direction & per object (main setting)
    ed = main_df.assign(direction=np.sign(main_df.error).map({-1: "under", 0: "exact", 1: "over"}))
    err = (ed.groupby(["model", "requested", "direction"]).size().unstack(fill_value=0)
           .pipe(lambda t: t.div(t.sum(axis=1), axis=0)).reset_index())
    err.to_csv(os.path.join(R, "error_direction.csv"), index=False)
    po = main_df.groupby(["model", "object"]).correct.mean().unstack(0).round(3)
    po.to_csv(os.path.join(R, "per_object.csv"))

    # ---- OWLv2 threshold sensitivity (does the verdict depend on the threshold?)
    if args.counter == "owl":
        thr0, iou0 = val["best_threshold"], val.get("best_iou", 0.5)
        dets = {}
        with open(os.path.join(IN, "detections.jsonl")) as f:
            for line in f:
                d = json.loads(line)
                dets[d["path"]] = d
        rows = []
        for thr in sorted({round(thr0 - 0.1, 2), thr0, round(thr0 + 0.1, 2)}):
            if thr <= 0.05:
                continue
            pred = main_df.path.map(lambda p: recount(dets[p], thr, iou0))
            ok = (pred == main_df.requested).astype(int)
            for (m, b), idx in main_df.groupby(["model", "bucket"]).groups.items():
                if b in ("2-3", "6-10"):
                    rows.append({"threshold": thr, "model": m, "bucket": b, "accuracy": ok.loc[idx].mean()})
        sens = pd.DataFrame(rows)
        sens.to_csv(os.path.join(R, "threshold_sensitivity.csv"), index=False)
        print("\nTHRESHOLD SENSITIVITY\n", sens.pivot_table(index=["model", "bucket"], columns="threshold",
                                                             values="accuracy").round(3).to_string())

    # ---- hand-check sample (stratified across counts, main setting, SDXL-Turbo)
    if args.hand_sample:
        hs = (main_df[main_df.model == "sdxl-turbo"].groupby("requested")
              .sample(n=max(1, args.hand_sample // 10), random_state=0))
        hs[[c for c in ["path", "prompt", "requested", "predicted"] if c in hs.columns]].assign(human="").to_csv(
            os.path.join(R, "hand_check.csv"), index=False)

    # =================== figures ===================
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": TEXT})

    # Fig 1: accuracy vs requested count, main setting, both models with 95% CI
    fig, ax = plt.subplots(figsize=(7, 4.2))
    style(ax)
    mc = by_count[(by_count.wording == "word") & (by_count.steps == 1)]
    for m in ["sdxl-turbo", "sd-turbo"]:
        g = mc[mc.model == m]
        ax.fill_between(g.requested, g.ci_low, g.ci_high, color=MODEL_COLOR[m], alpha=0.12, lw=0)
        ax.plot(g.requested, g.accuracy, color=MODEL_COLOR[m], lw=2, marker="o", ms=6,
                markeredgecolor="white", markeredgewidth=1.5, label=MODEL_NAME[m])
    ax.axhline(0.5, ls="--", lw=1, color=MUTED)
    ax.axhline(0.2, ls=":", lw=1, color=MUTED)
    ax.text(10.6, 0.5, "50%", va="center", fontsize=8, color=MUTED)
    ax.text(10.6, 0.2, "20%", va="center", fontsize=8, color=MUTED)
    ax.set(xlabel="Requested number of objects", ylabel="Exact-count accuracy", ylim=(0, 1), xlim=(0.6, 11.0))
    ax.set_xticks(range(1, 11))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(F, "fig1_accuracy_vs_count.png"), dpi=200)
    plt.close(fig)

    # Fig 2: wording perturbation, one panel per model
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, m in zip(axes, ["sdxl-turbo", "sd-turbo"]):
        style(ax)
        g0 = by_count[(by_count.model == m) & (by_count.steps == 1)]
        for w in ["word", "digit", "exactly"]:
            g = g0[g0.wording == w]
            ax.plot(g.requested, g.accuracy, color=WORDING_COLOR[w], lw=2, marker="o", ms=5,
                    markeredgecolor="white", markeredgewidth=1.2, label=WORDING_NAME[w])
        ax.set_title(MODEL_NAME[m], fontsize=11, loc="left")
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("Requested number of objects")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].set_ylabel("Exact-count accuracy")
    axes[0].set_ylim(0, 1)
    axes[0].legend(frameon=False, fontsize=9, title="Prompt wording", title_fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(F, "fig2_wording_perturbation.png"), dpi=200)
    plt.close(fig)

    # Fig 3: steps (1 vs 4), wording=word
    if st.steps.nunique() > 1:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, m in zip(axes, ["sdxl-turbo", "sd-turbo"]):
            style(ax)
            g0 = by_count[(by_count.model == m) & (by_count.wording == "word")]
            for s_, c in zip(sorted(g0.steps.unique()), [BLUE, ORANGE]):
                g = g0[g0.steps == s_]
                ax.plot(g.requested, g.accuracy, color=c, lw=2, marker="o", ms=5,
                        markeredgecolor="white", markeredgewidth=1.2, label=f"{s_} step{'s' if s_ > 1 else ''}")
            ax.set_title(MODEL_NAME[m], fontsize=11, loc="left")
            ax.set_xticks(range(1, 11))
            ax.set_xlabel("Requested number of objects")
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        axes[0].set_ylabel("Exact-count accuracy")
        axes[0].set_ylim(0, 1)
        axes[0].legend(frameon=False, fontsize=9, title="Sampling steps", title_fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(F, "fig3_sampling_steps.png"), dpi=200)
        plt.close(fig)

    # Fig 4: requested vs predicted count heatmap (SDXL-Turbo, main setting)
    g = main_df[main_df.model == "sdxl-turbo"]
    top = 14
    mat = np.zeros((10, top + 1))
    for r, p in zip(g.requested, g.predicted.clip(upper=top)):
        mat[r - 1, p] += 1
    mat = mat / mat.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    im = ax.imshow(mat, cmap="Blues", aspect="auto", vmin=0, vmax=max(0.5, mat.max()))
    for r in range(10):
        ax.add_patch(plt.Rectangle((r + 1 - 0.5, r - 0.5), 1, 1, fill=False, ec=TEXT, lw=1.2))
    ax.set_xticks(range(top + 1))
    ax.set_xticklabels([str(i) if i < top else f"{top}+" for i in range(top + 1)], fontsize=8)
    ax.set_yticks(range(10))
    ax.set_yticklabels(range(1, 11), fontsize=8)
    ax.set(xlabel="Detected count", ylabel="Requested count")
    ax.set_title("SDXL-Turbo: where the counts land (outlined = correct)", fontsize=10, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.03)
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    cb.ax.tick_params(labelsize=8, colors=MUTED)
    fig.tight_layout()
    fig.savefig(os.path.join(F, "fig4_count_confusion_sdxl.png"), dpi=200)
    plt.close(fig)

    # Fig 5: counter validation on real photos, accuracy per true count
    tb = val["test_by_count"]
    ks = sorted(int(k) for k in tb)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    style(ax)
    ex = [tb[str(k)]["exact"] for k in ks]
    w1_ = [tb[str(k)]["within1"] for k in ks]
    x = np.arange(len(ks))
    ax.bar(x - 0.2, ex, 0.38, color=BLUE, label="exact")
    ax.bar(x + 0.2, w1_, 0.38, color="#a8cdf6", label="within ±1")
    ax.set_xticks(x)
    ax.set_xticklabels(ks)
    ax.set(xlabel="True number of objects (CountBenchQA real photos)", ylabel="Counter accuracy", ylim=(0, 1))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(f"{counter_name} on held-out real photos (CountBenchQA)", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(F, "fig5_counter_validation.png"), dpi=200)
    plt.close(fig)
    print("\nfigures written to", F)


if __name__ == "__main__":
    main()
