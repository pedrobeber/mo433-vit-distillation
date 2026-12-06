"""Figures: label-efficiency curve, t-SNE panels (A, B, C, D) and C-B gap vs. student parameters.

    python plots.py --dataset stl10
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize

from mo433.data import CLASS_NAMES, FRACS, load_arrays

COLORS = {"A": "#8c8c8c", "B": "#1f77b4", "C": "#d62728", "D": "#2ca02c"}
LABELS = {"A": "A: random", "B": "B: direct (VICReg)", "C": "C: distilled", "D": "D: teacher"}


def label_efficiency(summ, path):
    lin = summ[(summ.probe == "linear_svm") & (summ.abl == "100%")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, size in zip(axes, ["S", "L"]):
        for row in "ABCD":
            g = lin[(lin.row == row) & (lin["size"] == ("-" if row == "D" else size))].sort_values("frac")
            ax.errorbar(g.frac, 100 * g["mean"], yerr=100 * g["std"].fillna(0), marker="o", capsize=3,
                        color=COLORS[row], label=LABELS[row])
        ax.set_xscale("log"); ax.set_xticks(FRACS); ax.set_xticklabels(["1%", "10%", "50%", "100%"])
        ax.set_title(f"student {size}"); ax.set_xlabel("label fraction"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("linear-SVM accuracy (%)"); axes[0].legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def tsne_panel(feat_dir, size, y, names, path):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, row in zip(axes, "ABCD"):
        name = "D" if row == "D" else f"{row}_{size}_s0"
        with np.load(os.path.join(feat_dir, name + ".npz")) as z:
            f = normalize(z["test"])
        emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(f)
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=y, cmap="tab10", s=2, vmin=-0.5, vmax=9.5)
        ax.set_title(row); ax.set_xticks([]); ax.set_yticks([])
    handles = [plt.Line2D([], [], marker="o", ls="", color=plt.cm.tab10(i), label=n) for i, n in enumerate(names)]
    fig.legend(handles=handles, loc="lower center", ncol=10, fontsize=8, markerscale=1.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(path, dpi=150); plt.close(fig)


def gap_vs_params(grid, cost, path):
    params = dict(S=cost.loc[cost.encoder == "student_S", "params_M"].item(),
                  L=cost.loc[cost.encoder == "student_L", "params_M"].item())
    g = grid[grid.unlabeled == "100%"]
    fig, ax = plt.subplots(figsize=(5, 4))
    for frac in FRACS:
        h = g[g.frac == frac].set_index("size").loc[["S", "L"]]
        ax.errorbar([params[s] for s in h.index], h.gap, yerr=np.hypot(h.B_std, h.C_std),
                    marker="o", capsize=3, label=f"{int(frac * 100)}% labels")
    ax.set_xscale("log"); ax.set_xlabel("student parameters (M)"); ax.set_ylabel("C − B gap (points)")
    ax.grid(alpha=0.3); ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["stl10", "eurosat"], default="stl10")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    run_dir = os.path.join(args.out, args.dataset)
    res = os.path.join(run_dir, "results")
    summ = pd.read_csv(os.path.join(res, "summary.csv"))
    label_efficiency(summ, os.path.join(res, "label_efficiency.png"))
    y = load_arrays(args.dataset, args.data_root)["y_test"]
    for size in ["S", "L"]:
        tsne_panel(os.path.join(run_dir, "features"), size, y, CLASS_NAMES[args.dataset],
                   os.path.join(res, f"tsne_{size}.png"))
    cost_csv = os.path.join(res, "cost.csv")
    if os.path.exists(cost_csv):
        gap_vs_params(pd.read_csv(os.path.join(res, "ablation_grid.csv")), pd.read_csv(cost_csv),
                      os.path.join(res, "gap_vs_params.png"))
    print("figures written to", res)


if __name__ == "__main__":
    main()
