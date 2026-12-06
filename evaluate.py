"""Probe and characterize every encoder (rows A-D) with one identical evaluation.

1. extract features once per encoder (deterministic transform) and cache them;
2. choose SVM hyperparameters once, by 5-fold CV on B (size S, seed 0) at 100% labels,
   then freeze them for all encoders;
3. k-NN / linear SVM / RBF SVM at 1, 10, 50, 100% labels x 3 labeled subsets;
4. k-means NMI/ARI and embedding std on the test features;
5. write all_probes.csv, summary.csv, results_table.csv, diagnostics.csv, ablation_grid.csv.

    python evaluate.py --dataset stl10
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import SVC, LinearSVC

from mo433.data import FRACS, N_DRAWS, label_subsets, load_arrays
from mo433.models import SEEDS, Teacher, build_student
from mo433.utils import ensure_dir, extract

RBF_MAX_TRAIN = 10_000
LINEAR_GRID = {"C": [1e-3, 1e-2, 1e-1, 1, 10]}
RBF_GRID = {"C": [0.1, 1, 10, 100], "gamma": [2.0 ** -11, 2.0 ** -9, 2.0 ** -7, 2.0 ** -5]}


def encoders(ckpt_dir):
    """(name, row, size, seed, abl, loader) for every encoder whose weights exist."""
    out = []
    for size, seeds in SEEDS.items():
        for seed in seeds:
            out.append((f"A_{size}_s{seed}", "A", size, seed, "100%", None))
            for abl, suffix in [("100%", ""), ("50%", "_f50")]:
                for row, method in [("B", "vicreg"), ("C", "distill")]:
                    p = os.path.join(ckpt_dir, f"{method}_{size}_s{seed}{suffix}.pt")
                    if os.path.exists(p):
                        out.append((f"{row}_{size}_s{seed}{suffix}", row, size, seed, abl, p))
                    elif abl == "100%":
                        print(f"[warn] missing {p}")
    out.append(("D", "D", "-", 0, "100%", "teacher"))
    return out


def load_encoder(row, size, seed, path):
    if row == "D":
        return Teacher()
    model = build_student(size, seed)          # A: random init, never trained
    if path is not None:
        model.load_state_dict(torch.load(path, map_location="cpu")["backbone"])
    return model.eval()                         # BN in eval mode with default stats for A


def features(name, row, size, seed, path, arrays, feat_dir):
    f = os.path.join(feat_dir, name + ".npz")
    if not os.path.exists(f):
        model = load_encoder(row, size, seed, path)
        tr, _ = extract(model, arrays["x_train"], arrays["y_train"])
        te, _ = extract(model, arrays["x_test"], arrays["y_test"])
        np.savez(f, train=tr, test=te)
        del model
    with np.load(f) as z:
        return z["train"], z["test"]


def preprocess(f_tr, f_te):
    """L2-normalize, then standardize with a scaler fitted on the labeled training subset."""
    f_tr, f_te = normalize(f_tr), normalize(f_te)
    sc = StandardScaler().fit(f_tr)
    return sc.transform(f_tr), sc.transform(f_te)


def tune_svm(f_tr, y_tr, path):
    if os.path.exists(path):
        return json.load(open(path))
    x, _ = preprocess(f_tr, f_tr)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    lin = GridSearchCV(LinearSVC(max_iter=10_000), LINEAR_GRID, cv=cv, n_jobs=-1).fit(x, y_tr)
    rbf = GridSearchCV(SVC(kernel="rbf"), RBF_GRID, cv=cv, n_jobs=-1).fit(x, y_tr)
    params = {"linear_C": lin.best_params_["C"], "rbf_C": rbf.best_params_["C"],
              "rbf_gamma": rbf.best_params_["gamma"],
              "linear_cv": lin.best_score_, "rbf_cv": rbf.best_score_}
    json.dump(params, open(path, "w"), indent=1)
    print("SVM hyperparameters (frozen for all encoders):", params)
    return params


def probe_all(f_tr_all, f_te_all, y_tr_all, y_te, subsets, svm):
    rows = []
    for frac in FRACS:
        for draw in range(N_DRAWS):
            idx = subsets[(frac, draw)]
            y_tr = y_tr_all[idx]
            x_tr, x_te = preprocess(f_tr_all[idx], f_te_all)
            k = int(min(20, np.bincount(y_tr).min()))
            probes = {
                "knn": KNeighborsClassifier(n_neighbors=k, metric="cosine"),
                "linear_svm": LinearSVC(C=svm["linear_C"], max_iter=10_000),
                "rbf_svm": SVC(kernel="rbf", C=svm["rbf_C"], gamma=svm["rbf_gamma"]),
            }
            for pname, clf in probes.items():
                xs, ys = x_tr, y_tr
                if pname == "rbf_svm" and len(ys) > RBF_MAX_TRAIN:
                    sel = np.random.default_rng(0).choice(len(ys), RBF_MAX_TRAIN, replace=False)
                    xs, ys = xs[sel], ys[sel]
                acc = (clf.fit(xs, ys).predict(x_te) == y_te).mean()
                rows.append(dict(frac=frac, draw=draw, probe=pname, acc=acc))
    return rows


def diagnostics(f_te, y_te):
    z = normalize(f_te)
    pred = KMeans(n_clusters=len(np.unique(y_te)), n_init=10, random_state=0).fit_predict(z)
    return dict(nmi=normalized_mutual_info_score(y_te, pred), ari=adjusted_rand_score(y_te, pred),
                emb_std=z.std(0).mean(), dim=f_te.shape[1])


def fmt(m, s):
    return f"{100 * m:.1f} ± {100 * (0 if np.isnan(s) else s):.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["stl10", "eurosat"], default="stl10")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()

    run_dir = os.path.join(args.out, args.dataset)
    res_dir = ensure_dir(os.path.join(run_dir, "results"))
    feat_dir = ensure_dir(os.path.join(run_dir, "features"))
    arrays = load_arrays(args.dataset, args.data_root)
    y_tr, y_te = arrays["y_train"], arrays["y_test"]
    subsets = label_subsets(args.dataset, args.data_root, y_tr)
    encs = encoders(os.path.join(run_dir, "checkpoints"))

    # SVM hyperparameters: once, on B (S, seed 0) at 100% labels, by CV inside the training split
    ref = next(e for e in encs if e[0] == "B_S_s0")
    svm = tune_svm(features(*ref[:4], ref[5], arrays, feat_dir)[0], y_tr,
                   os.path.join(res_dir, "svm_params.json"))

    probe_rows, diag_rows = [], []
    for name, row, size, seed, abl, path in encs:
        print(f"[eval] {name}", flush=True)
        f_tr, f_te = features(name, row, size, seed, path, arrays, feat_dir)
        meta = dict(encoder=name, row=row, size=size, seed=seed, abl=abl)
        probe_rows += [{**meta, **r} for r in probe_all(f_tr, f_te, y_tr, y_te, subsets, svm)]
        diag_rows.append({**meta, **diagnostics(f_te, y_te)})

    probes = pd.DataFrame(probe_rows)
    probes.to_csv(os.path.join(res_dir, "all_probes.csv"), index=False)
    # spread = std over every (seed, labeled-subset draw) combination
    summ = probes.groupby(["row", "size", "abl", "probe", "frac"]).acc.agg(["mean", "std", "count"]).reset_index()
    summ.to_csv(os.path.join(res_dir, "summary.csv"), index=False)

    main_ = summ[summ.abl == "100%"].copy()
    main_["cell"] = [fmt(m, s) for m, s in zip(main_["mean"], main_["std"])]
    table = main_.pivot_table(index=["row", "size", "probe"], columns="frac", values="cell", aggfunc="first")
    table.to_csv(os.path.join(res_dir, "results_table.csv"))
    print(table.to_string())

    diag = pd.DataFrame(diag_rows).groupby(["row", "size", "abl"])[["nmi", "ari", "emb_std", "dim"]].agg(["mean", "std"])
    diag.to_csv(os.path.join(res_dir, "diagnostics.csv"))
    print(diag.round(3).to_string())

    # C - B gap (linear SVM) per (unlabeled fraction x size x label fraction)
    lin = summ[(summ.probe == "linear_svm") & summ.row.isin(["B", "C"])]
    grid = []
    for (abl, size, frac), g in lin.groupby(["abl", "size", "frac"]):
        if set(g.row) != {"B", "C"}:
            continue
        b, c = g[g.row == "B"].iloc[0], g[g.row == "C"].iloc[0]
        grid.append(dict(unlabeled=abl, size=size, frac=frac, B=100 * b["mean"], C=100 * c["mean"],
                         gap=100 * (c["mean"] - b["mean"]), B_std=100 * b["std"], C_std=100 * c["std"],
                         n_seeds=int(b["count"])))
    grid = pd.DataFrame(grid)
    grid.to_csv(os.path.join(res_dir, "ablation_grid.csv"), index=False)
    print(grid.round(2).to_string())


if __name__ == "__main__":
    main()
