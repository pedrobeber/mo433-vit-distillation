# Distilling a self-supervised ViT into small convnets: is the detour worth it?

Code for the MO433 (Unsupervised Learning, UNICAMP) project. It compares four encoders on STL-10 and EuroSAT:

| Row | Encoder | Training |
|---|---|---|
| A | SmallNet, random initialization | none (BatchNorm in eval mode, default statistics) |
| B | SmallNet, trained directly | VICReg (lightly loss), two views per image |
| C | the same SmallNet, distilled | 1 − cosine to the frozen DINO ViT-S/16 class token, one view |
| D | DINO ViT-S/16 (`vit_small_patch16_224.dino`, timm) | frozen, fp16, input upsampled to 224 px |

> **Note on provenance.** The original code that produced the numbers in the report is not available.
> This repository was rewritten from the project specification and from the decisions documented in the report,
> and it reproduces the student architecture exactly (0.700176 M and 2.79504 M parameters). Running it again
> gives new results that will differ slightly from the report's, because seeds, library versions and GPU differ.

## Design (as in the report)

* **Student (SmallNet)**: 3×3 stride-2 stem (96 → 48 px), four stages of two basic residual blocks at 48, 24, 12 and
  6 px with widths w, 2w, 4w, 8w, global average pooling, no head. Size S has w = 16 (0.70 M parameters, 128-d),
  size L has w = 32 (2.80 M, 256-d). Only the width changes between sizes.
* **Same budget for B and C**: same architecture and initialization per seed, same augmentation (random resized crop
  0.2–1, flip, color jitter, grayscale, Gaussian blur), 50 epochs, batch 256, AdamW (lr 1e-3, wd 1e-4), 2 warm-up
  epochs + cosine schedule, mixed precision. No route is tuned.
* **Projectors** (discarded after training): B uses (Linear-BN-ReLU)×2 → Linear, 1024-d; C uses
  Linear(2048)-BN-GELU-Linear → 384-d.
* **Seeds**: 0, 1, 2 for S and 0, 1 for L.
* **Data**: STL-10 uses a fixed subset of 20,000 unlabeled images, the 5,000 labeled training images for probes, and
  the 8,000 test images. EuroSAT (RGB) uses a fixed, stratified, disjoint split: 16,600 unlabeled, 5,000 labeled,
  5,400 test images, upsampled from 64 to 96 px.
* **Probes**: labeled subsets at 1, 10, 50 and 100% (three stratified draws each, generated once and saved).
  Features are L2-normalized, then standardized with a scaler fitted on the labeled subset. The probes are k-NN
  (cosine, k = min(20, examples per class)), LinearSVC and RBF SVC. The SVM hyperparameters are chosen once, by 5-fold
  CV on B (S, seed 0) at 100% labels, then frozen for all encoders.
* **Diagnostics**: k-means (k = number of classes) NMI and ARI on the test features, the standard deviation of the
  L2-normalized embedding, and t-SNE with the same parameters for every encoder.
* **Ablation** (STL-10): 50% vs. 100% of the unlabeled subset, same number of epochs, both sizes.

## Layout

```
mo433/data.py     datasets, splits, labeled subsets, train/eval transforms
mo433/models.py   SmallNet, projectors, frozen teacher
mo433/utils.py    seeding, LR schedule, feature extraction, quick k-NN
train.py          one training (row B or C); skips runs whose checkpoint exists
evaluate.py       features, SVM tuning, probes, diagnostics, tables
bench.py          parameters, MACs, latency (cost.csv) and throughput (throughput.csv)
plots.py          label-efficiency curve, t-SNE panels, gap vs. parameters
run_all.sh        the full pipeline
colab_run.ipynb   the same pipeline on Google Colab, with results on Drive
tests/smoke_test.py  end-to-end test on tiny random data
```

## Reproduce

```bash
pip install -r requirements.txt
python tests/smoke_test.py          # optional, a few minutes on CPU
bash run_all.sh                     # everything: both datasets, 30 trainings, evaluation, figures
```

Single steps:

```bash
python bench.py    --dataset stl10
python train.py    --dataset stl10 --method vicreg  --size S --seed 0
python train.py    --dataset stl10 --method distill --size L --seed 1 --unlabeled_frac 0.5
python evaluate.py --dataset stl10
python plots.py    --dataset stl10
```

On Colab, open [`colab_run.ipynb`](https://colab.research.google.com/github/pedrobeber/mo433-vit-distillation/blob/main/colab_run.ipynb), select a GPU runtime and run the cells in order.
The datasets are downloaded by torchvision on first use.

## Outputs (`runs/<dataset>/`)

| File | Content |
|---|---|
| `checkpoints/*.pt` | student backbones (`vicreg_*` = B, `distill_*` = C, `_f50` = ablation) |
| `tb/` | TensorBoard logs: loss, learning rate, periodic k-NN accuracy and embedding std (collapse check) |
| `train_cost.csv` | GPU-hours and optimizer steps of each training |
| `results/results_table.csv` | accuracy (mean ± std over seeds × labeled subsets) per encoder, probe and label fraction |
| `results/all_probes.csv`, `summary.csv` | every probe result, and their aggregation |
| `results/diagnostics.csv` | k-means NMI/ARI, embedding std, feature dimension |
| `results/ablation_grid.csv` | C − B gap per unlabeled fraction × size × label fraction |
| `results/svm_params.json` | the frozen SVM hyperparameters and their CV scores |
| `results/cost.csv`, `throughput.csv` | parameters, MACs, latency; images/s of loader, B step, teacher |
| `results/*.png` | label-efficiency curve, t-SNE panels, gap vs. parameters |
