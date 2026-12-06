"""Train one student: row B (direct, VICReg) or row C (distilled from the frozen DINO ViT-S/16).

Both routes share architecture, initialization (per seed), augmentation, optimizer,
schedule, batch size and number of optimizer steps. Nothing is tuned per route.

    python train.py --dataset stl10 --method vicreg  --size S --seed 0
    python train.py --dataset stl10 --method distill --size L --seed 1 --unlabeled_frac 0.5

A run whose checkpoint already exists is skipped, so an interrupted Colab session can
simply re-run the same command list.
"""
import argparse
import csv
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from mo433.data import UnlabeledDataset, load_arrays, seed_worker, train_transform, unlabeled_subset
from mo433.models import Teacher, build_student, distill_projector, vicreg_projector
from mo433.utils import device, ensure_dir, extract, knn_accuracy, set_seed, warmup_cosine


def run_name(method, size, seed, frac):
    return f"{method}_{size}_s{seed}" + ("" if frac >= 1.0 else f"_f{int(round(frac * 100))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["stl10", "eurosat"], default="stl10")
    ap.add_argument("--method", choices=["vicreg", "distill"], required=True)
    ap.add_argument("--size", choices=["S", "L"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--unlabeled_frac", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup_epochs", type=int, default=2)
    ap.add_argument("--knn_every", type=int, default=10, help="epochs between k-NN collapse checks")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--limit", type=int, default=0, help="debug: use only the first N images")
    args = ap.parse_args()

    name = run_name(args.method, args.size, args.seed, args.unlabeled_frac)
    out_dir = ensure_dir(os.path.join(args.out, args.dataset))
    ckpt_path = os.path.join(ensure_dir(os.path.join(out_dir, "checkpoints")), name + ".pt")
    if os.path.exists(ckpt_path):
        print(f"[skip] {ckpt_path} exists")
        return

    dev = device()
    torch.backends.cudnn.benchmark = True
    arrays = load_arrays(args.dataset, args.data_root)
    x_unlab = unlabeled_subset(arrays["x_unlab"], args.unlabeled_frac)
    x_tr, y_tr, x_te, y_te = arrays["x_train"], arrays["y_train"], arrays["x_test"], arrays["y_test"]
    if args.limit:
        x_unlab, x_tr, y_tr, x_te, y_te = (a[: args.limit] for a in (x_unlab, x_tr, y_tr, x_te, y_te))

    # --- model: identical initialization for rows A, B and C with the same seed
    student = build_student(args.size, args.seed)
    set_seed(args.seed)
    d = student.num_features
    if args.method == "vicreg":
        from lightly.loss import VICRegLoss
        projector, criterion, n_views, teacher = vicreg_projector(d), VICRegLoss(), 2, None
    else:
        projector, criterion, n_views = distill_projector(d), None, 1
        teacher = Teacher().to(dev)
    student = student.to(dev).to(memory_format=torch.channels_last)
    projector = projector.to(dev)

    g = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(UnlabeledDataset(x_unlab, train_transform(), n_views),
                        batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.workers, pin_memory=dev.type == "cuda",
                        persistent_workers=args.workers > 0, worker_init_fn=seed_worker, generator=g)
    steps_per_epoch = len(loader)
    total = steps_per_epoch * args.epochs
    params = list(student.parameters()) + list(projector.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: warmup_cosine(s, total, args.warmup_epochs * steps_per_epoch))
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    writer = SummaryWriter(os.path.join(out_dir, "tb", name))
    print(f"[{name}] {len(x_unlab)} unlabeled images, {steps_per_epoch} steps/epoch, {total} steps")

    def to_dev(x):
        return x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)

    step, t0 = 0, time.time()
    for epoch in range(args.epochs):
        student.train(); projector.train()
        running = 0.0
        for batch in loader:
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                if args.method == "vicreg":
                    x1, x2 = to_dev(batch[0]), to_dev(batch[1])
                    z1, z2 = projector(student(x1)), projector(student(x2))
                    loss = criterion(z1.float(), z2.float())
                else:
                    x = to_dev(batch)
                    t = teacher(x)                        # same view, upsampled to 224 px
                    s = projector(student(x))
                    loss = 1 - F.cosine_similarity(s.float(), t, dim=-1).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            running += loss.item()
            writer.add_scalar("train/loss_step", loss.item(), step)
            writer.add_scalar("train/lr", sched.get_last_lr()[0], step)
        writer.add_scalar("train/loss_epoch", running / steps_per_epoch, epoch + 1)
        msg = f"[{name}] epoch {epoch + 1}/{args.epochs} loss {running / steps_per_epoch:.4f}"
        if (epoch + 1) % args.knn_every == 0 or epoch + 1 == args.epochs:
            # collapse check: a healthy-looking loss is not enough for joint-embedding methods
            f_tr, _ = extract(student, x_tr, y_tr, workers=min(args.workers, 4))
            f_te, _ = extract(student, x_te, y_te, workers=min(args.workers, 4))
            acc = knn_accuracy(f_tr, y_tr, f_te, y_te)
            emb_std = F.normalize(torch.as_tensor(f_te), dim=1).std(0).mean().item()
            writer.add_scalar("check/knn_acc", acc, epoch + 1)
            writer.add_scalar("check/emb_std", emb_std, epoch + 1)
            msg += f" | kNN {100 * acc:.1f}% emb_std {emb_std:.4f}"
        print(msg, flush=True)

    gpu_hours = (time.time() - t0) / 3600
    torch.save({"backbone": student.state_dict(), "args": vars(args), "steps": step,
                "gpu_hours": gpu_hours}, ckpt_path)
    cost_csv = os.path.join(out_dir, "train_cost.csv")
    new = not os.path.exists(cost_csv)
    with open(cost_csv, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["run", "gpu_hours", "steps"])
        w.writerow([name, gpu_hours, step])
    writer.close()
    print(f"[{name}] done: {step} steps, {60 * gpu_hours:.1f} min -> {ckpt_path}")


if __name__ == "__main__":
    main()
