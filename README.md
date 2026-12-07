# MO433: distilling a self-supervised ViT into small convnets

Compares, on STL-10 and EuroSAT:

- **A**: SmallNet, random init
- **B**: SmallNet trained with VICReg
- **C**: SmallNet distilled from a frozen DINO ViT-S/16
- **D**: the teacher

This is a reimplementation of the original code, which is no longer available. Results may differ slightly from the report.

## Run

```bash
pip install -r requirements.txt
python tests/smoke_test.py   # optional, quick check on random data
bash run_all.sh              # 30 trainings, evaluation, figures
```

On Colab: open [`colab_run.ipynb`](https://colab.research.google.com/github/pedrobeber/mo433-vit-distillation/blob/main/colab_run.ipynb) with a GPU runtime.

## Files

| File | Purpose |
|---|---|
| `mo433/` | data, models, utilities |
| `train.py` | train one student (B or C) |
| `evaluate.py` | probes, diagnostics, tables |
| `bench.py` | parameters, MACs, latency, throughput |
| `plots.py` | figures |

Outputs go to `runs/<dataset>/` (checkpoints, TensorBoard logs, `results/`).
