"""Cost of each encoder and throughput of the pipeline (project spec, Secs. 2.1, 3.8, 3.9).

cost.csv:       parameters, MACs, feature dimension, latency (ms/image) of S, L and the teacher.
                Latency: batch 128, 10 warm-up batches, mean over 50 batches;
                students in fp32 at 96 px, teacher in fp16 at 224 px.
throughput.csv: images/s of (i) the data loader with augmentation alone, (ii) a training step
                of B for each size, (iii) a teacher forward pass at 224 px, with the training
                batch size and mixed precision. The slowest one is the bottleneck.

    python bench.py --dataset stl10
"""
import argparse
import os
import time

import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.utils.flop_counter import FlopCounterMode

from mo433.data import RES, UnlabeledDataset, load_arrays, train_transform
from mo433.models import SIZES, TEACHER_DIM, TEACHER_RES, Teacher, build_student, vicreg_projector
from mo433.utils import device, ensure_dir


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def macs(model, res):
    model = model.cpu().float().eval()
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            model(torch.randn(1, 3, res, res))
    return fc.get_total_flops() / 2          # 1 MAC = 2 FLOPs


@torch.no_grad()
def latency(model, res, fp16, bs=128, warmup=10, iters=50):
    dev = device()
    model = model.to(dev).eval()
    x = torch.randn(bs, 3, res, res, device=dev)
    amp = dict(device_type=dev.type, dtype=torch.float16, enabled=fp16 and dev.type == "cuda")
    for _ in range(warmup):
        with torch.autocast(**amp):
            model(x)
    sync(); t = time.time()
    for _ in range(iters):
        with torch.autocast(**amp):
            model(x)
    sync()
    return 1000 * (time.time() - t) / (iters * bs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="stl10")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--iters", type=int, default=20, help="batches timed for throughput")
    ap.add_argument("--lat_warmup", type=int, default=10)
    ap.add_argument("--lat_iters", type=int, default=50)
    args = ap.parse_args()
    dev = device()
    res_dir = ensure_dir(os.path.join(args.out, args.dataset, "results"))
    gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    print("device:", gpu, "| CPU workers:", args.workers)

    teacher = Teacher()
    # --- cost table
    cost = []
    for size in SIZES:
        m = build_student(size, 0)
        cost.append(dict(encoder=f"student_{size}", params_M=sum(p.numel() for p in m.parameters()) / 1e6,
                         MMACs=macs(m, RES) / 1e6, dim=m.num_features,
                         latency_ms_per_img=latency(m, RES, False, 128, args.lat_warmup, args.lat_iters)))
    cost.append(dict(encoder="teacher", params_M=sum(p.numel() for p in teacher.vit.parameters()) / 1e6,
                     MMACs=macs(teacher.vit, TEACHER_RES) / 1e6, dim=TEACHER_DIM,
                     latency_ms_per_img=latency(teacher.vit, TEACHER_RES, True, 128, args.lat_warmup, args.lat_iters)))
    cost = pd.DataFrame(cost); cost["device"] = gpu
    cost.to_csv(os.path.join(res_dir, "cost.csv"), index=False)
    print(cost.round(4).to_string())

    # --- throughput
    thr = []
    x_unlab = load_arrays(args.dataset, args.data_root)["x_unlab"]
    loader = DataLoader(UnlabeledDataset(x_unlab, train_transform(), 2), batch_size=args.batch_size,
                        shuffle=True, drop_last=True, num_workers=args.workers, persistent_workers=args.workers > 0)
    it = iter(loader); next(it)
    t = time.time()
    for _ in range(args.iters):
        next(it)
    thr.append(dict(stage="data loader (2 augmented views)", images_per_s=2 * args.batch_size * args.iters / (time.time() - t)))

    amp = dict(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda")
    from lightly.loss import VICRegLoss
    for size in SIZES:
        m = build_student(size, 0).to(dev).to(memory_format=torch.channels_last)
        p = vicreg_projector(m.num_features).to(dev)
        opt = torch.optim.AdamW(list(m.parameters()) + list(p.parameters()), lr=1e-3)
        scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
        crit = VICRegLoss()
        x = torch.randn(args.batch_size, 3, RES, RES, device=dev).to(memory_format=torch.channels_last)
        for i in range(args.iters + 3):
            if i == 3:
                sync(); t = time.time()
            with torch.autocast(**amp):
                loss = crit(p(m(x)).float(), p(m(x)).float())
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sync()
        thr.append(dict(stage=f"B training step, size {size} (2 views)",
                        images_per_s=2 * args.batch_size * args.iters / (time.time() - t)))

    teacher = teacher.to(dev)
    x = torch.randn(args.batch_size, 3, RES, RES, device=dev)
    for _ in range(3):
        teacher(x)
    sync(); t = time.time()
    for _ in range(args.iters):
        teacher(x)
    sync()
    thr.append(dict(stage="teacher forward, 224 px fp16", images_per_s=args.batch_size * args.iters / (time.time() - t)))
    thr = pd.DataFrame(thr); thr["device"] = gpu; thr["batch_size"] = args.batch_size
    thr.to_csv(os.path.join(res_dir, "throughput.csv"), index=False)
    print(thr.round(1).to_string())


if __name__ == "__main__":
    main()
