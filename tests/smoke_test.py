"""End-to-end smoke test on tiny random data (no download of STL-10/EuroSAT; the DINO
teacher checkpoint is downloaded from the HF Hub). Runs every script of the pipeline with
1-2 epochs and checks that all expected outputs are written. Takes a few minutes on CPU.

    python tests/smoke_test.py [--keep DIR]
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPECTED = ["all_probes.csv", "summary.csv", "results_table.csv", "diagnostics.csv", "ablation_grid.csv",
            "svm_params.json", "cost.csv", "throughput.csv", "label_efficiency.png", "tsne_S.png",
            "tsne_L.png", "gap_vs_params.png", "train_cost.csv"]


def run(*args):
    print("$", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", default=None, help="work directory to keep (default: temporary)")
    a = ap.parse_args()
    work = a.keep or tempfile.mkdtemp(prefix="mo433_smoke_")
    data, out = os.path.join(work, "data"), os.path.join(work, "runs")
    os.makedirs(data, exist_ok=True)
    r = np.random.default_rng(0)
    img = lambda n, s: r.integers(0, 256, (n, s, s, 3), dtype=np.uint8)
    lab = lambda n: np.arange(n) % 10
    np.savez(os.path.join(data, "stl10_arrays.npz"), x_unlab=img(96, 96), x_train=img(1000, 48),
             y_train=lab(1000), x_test=img(300, 48), y_test=lab(300))

    common = ["--dataset", "stl10", "--data_root", data, "--out", out]
    tr = common + ["--epochs", "2", "--batch_size", "32", "--workers", "2", "--knn_every", "1"]
    for size, seeds in [("S", [0, 1, 2]), ("L", [0, 1])]:
        for seed in seeds:
            for method in ["vicreg", "distill"]:
                run("train.py", *tr, "--method", method, "--size", size, "--seed", str(seed))
                if size == "S" and seed == 0:
                    run("train.py", *tr, "--method", method, "--size", size, "--seed", "0",
                        "--unlabeled_frac", "0.5")
    run("train.py", *tr, "--method", "vicreg", "--size", "S", "--seed", "0")   # must be skipped
    run("bench.py", *common, "--batch_size", "32", "--iters", "2", "--workers", "2",
        "--lat_warmup", "1", "--lat_iters", "2")
    run("evaluate.py", *common)
    run("plots.py", *common)

    res = os.path.join(out, "stl10", "results")
    cost = os.path.join(out, "stl10")
    missing = [f for f in EXPECTED if not os.path.exists(os.path.join(res, f)) and not os.path.exists(os.path.join(cost, f))]
    import pandas as pd
    probes = pd.read_csv(os.path.join(res, "all_probes.csv"))
    n_enc = probes.encoder.nunique()
    # 5 A + 5 B + 5 C + 1 D + 2 ablation encoders (B, C of S seed 0 at 50%)
    assert n_enc == 18, f"expected 18 encoders, got {n_enc}"
    assert len(probes) == n_enc * 4 * 3 * 3, len(probes)
    c = pd.read_csv(os.path.join(res, "cost.csv")).set_index("encoder")
    assert abs(c.loc["student_S", "params_M"] - 0.700176) < 1e-6 and abs(c.loc["student_L", "params_M"] - 2.79504) < 1e-6
    if missing:
        sys.exit(f"FAILED, missing outputs: {missing}")
    print(f"\nSMOKE TEST PASSED ({n_enc} encoders, {len(probes)} probe results) in {work}")


if __name__ == "__main__":
    main()
