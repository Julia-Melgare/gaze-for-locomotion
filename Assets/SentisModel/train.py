#!/usr/bin/env python3
"""
Train a tiny gaze-heatmap network from (image, gaze point) pairs. No pretrained weights.

Expected data
-------------
<data_dir>/labels.csv with columns:   filename,x,y[,scene]
  filename : image path relative to data_dir
  x, y     : gaze point normalised to [0,1], origin TOP-LEFT (x to the right, y down)
  scene    : (recommended) scene / trajectory id, used to split train/val without leakage
Images should be square and rendered with the same FOV you use at runtime.

Usage
-----
  python train_saliency.py --data_dir data --overfit_test     # sanity check first
  python train_saliency.py --data_dir data --epochs 30
"""
import argparse
import math
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset


# ----------------------------------------------------------------------------
# Geometry / targets / decoding
# ----------------------------------------------------------------------------
def to_dir(g, fov_deg):
    """Normalised image point (x right, y down, in [0,1]) -> unit view direction.
    Assumes a square image where the FOV applies to both axes."""
    t = math.tan(math.radians(fov_deg) / 2)
    x = (g[:, 0] * 2 - 1) * t
    y = (1 - g[:, 1] * 2) * t
    d = torch.stack([x, y, torch.ones_like(x)], 1)
    return d / d.norm(dim=1, keepdim=True)


def ang_err(a, b, fov_deg):
    """Angular error in degrees between two sets of normalised image points."""
    dot = (to_dir(a, fov_deg) * to_dir(b, fov_deg)).sum(1).clamp(-1, 1)
    return torch.rad2deg(torch.acos(dot))


def make_target(gaze, grid, sigma):
    """gaze [B,2] in [0,1] -> target distribution [B,grid,grid] summing to 1."""
    B = gaze.shape[0]
    if sigma <= 0:
        ix = (gaze[:, 0] * grid).long().clamp(0, grid - 1)
        iy = (gaze[:, 1] * grid).long().clamp(0, grid - 1)
        t = torch.zeros(B, grid, grid, device=gaze.device)
        t[torch.arange(B), iy, ix] = 1.0
        return t
    ax = torch.arange(grid, device=gaze.device).float()
    cx = gaze[:, 0] * grid - 0.5
    cy = gaze[:, 1] * grid - 0.5
    gx = torch.exp(-((ax[None] - cx[:, None]) ** 2) / (2 * sigma ** 2))
    gy = torch.exp(-((ax[None] - cy[:, None]) ** 2) / (2 * sigma ** 2))
    t = gy[:, :, None] * gx[:, None, :]
    return t / t.sum((1, 2), keepdim=True).clamp_min(1e-12)


def decode(logits, win=1):
    """Logits [B,1,G,G] -> gaze point [B,2] in [0,1] (argmax refined by a soft-argmax window)."""
    B, _, G, _ = logits.shape
    p = F.softmax(logits.flatten(1), dim=1).view(B, G, G)
    idx = p.flatten(1).argmax(1)
    py, px = idx // G, idx % G
    ax = torch.arange(G, device=logits.device)
    mx = ((ax[None] - px[:, None]).abs() <= win).float()
    my = ((ax[None] - py[:, None]).abs() <= win).float()
    w = p * my[:, :, None] * mx[:, None, :]
    w = w / w.sum((1, 2), keepdim=True).clamp_min(1e-12)
    ex = (w.sum(1) * (ax[None].float() + 0.5)).sum(1) / G
    ey = (w.sum(2) * (ax[None].float() + 0.5)).sum(1) / G
    return torch.stack([ex, ey], 1)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
class GazeDataset(Dataset):
    def __init__(self, df, root, img_size, train, hflip):
        self.files = df["filename"].tolist()
        self.gaze = df[["x", "y"]].to_numpy(dtype=np.float32)
        self.root, self.S, self.train, self.hflip = root, img_size, train, hflip

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(os.path.join(self.root, self.files[i])).convert("RGB")
        if img.size != (self.S, self.S):
            img = img.resize((self.S, self.S), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0
        gx, gy = float(self.gaze[i, 0]), float(self.gaze[i, 1])
        if self.train:
            if self.hflip and random.random() < 0.5:
                x = x.flip(-1)
                gx = 1.0 - gx
        return x, torch.tensor([gx, gy])


def split_df(df, val_frac, seed):
    if "scene" in df.columns:
        scenes = sorted(df["scene"].unique())
        random.Random(seed).shuffle(scenes)
        n_val = max(1, int(round(len(scenes) * val_frac)))
        val_scenes = set(scenes[:n_val])
        val = df[df["scene"].isin(val_scenes)]
        train = df[~df["scene"].isin(val_scenes)]
        print(f"Split by scene: {len(scenes) - n_val} train scenes / {n_val} val scenes")
    else:
        print("WARNING: no 'scene' column -> random split. Neighbouring frames leak into "
              "validation and the score will be optimistic.")
        val = df.sample(frac=val_frac, random_state=seed)
        train = df.drop(val.index)
    return train.reset_index(drop=True), val.reset_index(drop=True)


# ----------------------------------------------------------------------------
# Model (plain ops only: conv / depthwise conv / BN / ReLU6 / nearest upsample / concat)
# ----------------------------------------------------------------------------
def dw_block(cin, cout, stride):
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False),
        nn.BatchNorm2d(cin), nn.ReLU6(inplace=True),
        nn.Conv2d(cin, cout, 1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU6(inplace=True),
    )


class Encoder(nn.Module):
    def __init__(self, in_ch=5):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU6(inplace=True))
        self.s1 = dw_block(16, 32, 2)
        self.s2 = dw_block(32, 64, 2)
        self.s3 = nn.Sequential(dw_block(64, 96, 2), dw_block(96, 96, 1))

    def forward(self, x):
        x = self.stem(x)        # 1/2
        f4 = self.s1(x)         # 1/4  (output resolution)
        f8 = self.s2(f4)        # 1/8
        f16 = self.s3(f8)       # 1/16 (bottleneck)
        return f16, f8, f4


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.d8 = dw_block(96 + 64, 64, 1)
        self.d4 = dw_block(64 + 32, 32, 1)
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, f16, f8, f4):
        x = F.interpolate(f16, scale_factor=2, mode="nearest")
        x = self.d8(torch.cat([x, f8], 1))
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = self.d4(torch.cat([x, f4], 1))
        return self.head(x)     # [B,1,S/4,S/4] logits


class TinySaliency(nn.Module):
    """Input: RGB in [0,1] (Unity-friendly). Normalisation and CoordConv channels are built in.
    Output: logits [B,1,S/4,S/4]. Softmax/argmax are done outside the network."""

    def __init__(self, img_size=128):
        super().__init__()
        assert img_size % 16 == 0, "img_size must be a multiple of 16"
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, img_size),
                                torch.linspace(-1, 1, img_size), indexing="ij")
        self.register_buffer("coords", torch.stack([xs, ys])[None])
        self.encoder = Encoder(in_ch=5)
        self.decoder = Decoder()

    def forward(self, img):
        x = (img - 0.5) / 0.5
        # If the batch matches the stored coords (the case at ONNX export) they are used as a plain
        # constant, which avoids an Expand op that older runtimes such as Barracuda handle poorly.
        if self.coords.shape[0] == x.shape[0]:
            c = self.coords
        else:
            c = self.coords[:1].expand(x.shape[0], -1, -1, -1)
        x = torch.cat([x, c], 1)
        return self.decoder(*self.encoder(x))


# ----------------------------------------------------------------------------
# Loss / evaluation
# ----------------------------------------------------------------------------
def ce_loss(logits, target):
    logp = F.log_softmax(logits.flatten(1), dim=1)
    return -(target.flatten(1) * logp).sum(1).mean()


@torch.no_grad()
def evaluate(model, loader, device, fov, grid, sigma, topk=5):
    model.eval()
    losses, errs, hits = [], [], []
    for img, gaze in loader:
        img, gaze = img.to(device), gaze.to(device)
        logits = model(img)
        losses.append(ce_loss(logits, make_target(gaze, grid, sigma)).item() * len(img))
        errs.append(ang_err(decode(logits), gaze, fov).cpu())
        gt = ((gaze[:, 1] * grid).long().clamp(0, grid - 1) * grid
              + (gaze[:, 0] * grid).long().clamp(0, grid - 1))
        top = logits.flatten(1).topk(topk, dim=1).indices
        hits.append((top == gt[:, None]).any(1).float().cpu())
    errs, hits = torch.cat(errs), torch.cat(hits)
    n = len(errs)
    return {
        "loss": sum(losses) / n,
        "mean_deg": errs.mean().item(),
        "median_deg": errs.median().item(),
        "within5": (errs < 5).float().mean().item(),
        "within10": (errs < 10).float().mean().item(),
        f"top{topk}": hits.mean().item(),
    }


def report_baselines(train_gaze, val_gaze, grid, sigma, fov):
    """Trivial predictors the network has to beat."""
    t_tr = make_target(train_gaze, grid, sigma)
    mean_hm = t_tr.mean(0)
    mean_hm = mean_hm / mean_hm.sum()
    t_val = make_target(val_gaze, grid, sigma)
    ce = -(t_val * torch.log(mean_hm[None] + 1e-8)).sum((1, 2)).mean().item()
    py, px = divmod(mean_hm.flatten().argmax().item(), grid)
    pts = {
        "center": torch.full_like(val_gaze, 0.5),
        "mean-map peak": torch.tensor([[(px + 0.5) / grid, (py + 0.5) / grid]]).expand_as(val_gaze),
    }
    print("\nBaselines on validation set:")
    for name, p in pts.items():
        e = ang_err(p, val_gaze, fov)
        print(f"  {name:14s} mean {e.mean():6.2f} deg | median {e.median():6.2f} deg | "
              f"<5deg {(e < 5).float().mean():.3f} | <10deg {(e < 10).float().mean():.3f}")
    print(f"  mean-map prior cross-entropy: {ce:.4f}  (network val loss must go below this)\n")


# ----------------------------------------------------------------------------
# ONNX export
# ----------------------------------------------------------------------------
def export_onnx(model, path, img_size, batch, opset=9):
    model = model.eval().cpu()
    model.coords = model.coords[:1].expand(batch, -1, -1, -1).contiguous()  # constant, fixed batch
    dummy = torch.rand(batch, 3, img_size, img_size)
    kw = dict(opset_version=opset, input_names=["image"], output_names=["logits"],
              do_constant_folding=True)
    try:
        torch.onnx.export(model, dummy, path, dynamo=False, **kw)
    except TypeError:  # older PyTorch without the dynamo argument
        torch.onnx.export(model, dummy, path, **kw)
    print(f"Exported {path} (fixed input 1x3x{img_size}x{img_size} -> batch {batch})")
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        out = sess.run(None, {"image": dummy.numpy()})[0]
        with torch.no_grad():
            ref = model(dummy).numpy()
        print(f"Max abs diff ONNX vs PyTorch: {np.abs(out - ref).max():.2e}")
    except ImportError:
        print("onnxruntime not installed: skipped export verification (pip install onnxruntime)")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=None, help="not needed with --export_dummy")
    ap.add_argument("--export_dummy", action="store_true",
                    help="export an UNTRAINED model (random weights) to test Unity import; needs no data")
    ap.add_argument("--csv", default="labels.csv")
    ap.add_argument("--out_dir", default="runs/tiny")
    ap.add_argument("--img_size", type=int, default=128)
    ap.add_argument("--fov", type=float, default=110.0)
    ap.add_argument("--sigma", type=float, default=1.0, help="target blur in grid cells (0 = one-hot)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hflip", action="store_true", help="flip image+label (only if teacher is L/R symmetric)")
    ap.add_argument("--overfit_test", action="store_true", help="train on 64 samples to check the pipeline")
    ap.add_argument("--export_batch", type=int, default=1)
    ap.add_argument("--opset", type=int, default=9,
                    help="ONNX opset. 9 = widest Barracuda support (Unity 2021). Use 13-15 for Sentis.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    grid = args.img_size // 4
    os.makedirs(args.out_dir, exist_ok=True)

    if args.export_dummy:
        model = TinySaliency(args.img_size)
        print(f"Parameters: {sum(p.numel() for p in model.parameters()):,} (random weights)")
        path = os.path.join(args.out_dir, "saliency_dummy.onnx")
        export_onnx(model, path, args.img_size, args.export_batch, args.opset)
        # Deterministic reference: a constant mid-grey input (every value 0.5).
        # Feed the same constant tensor in Unity and compare these numbers with its output.
        with torch.no_grad():
            lg = model(torch.full((args.export_batch, 3, args.img_size, args.img_size), 0.5))
        print("Reference output for a constant 0.5 input (first batch item):")
        print(f"  shape {tuple(lg.shape)} | sum {lg[0].sum():.4f} | mean {lg[0].mean():.6f}")
        print(f"  logits[0,0,0,0] {lg[0, 0, 0, 0]:.6f} | logits[0,0,-1,-1] {lg[0, 0, -1, -1]:.6f}")
        return

    assert args.data_dir, "--data_dir is required unless --export_dummy is used"
    df = pd.read_csv(os.path.join(args.data_dir, args.csv))
    for col in ("filename", "x", "y"):
        assert col in df.columns, f"labels.csv needs a '{col}' column"
    assert df[["x", "y"]].min().min() >= 0 and df[["x", "y"]].max().max() <= 1, \
        "x,y must be normalised to [0,1]"
    train_df, val_df = split_df(df, args.val_frac, args.seed)
    print(f"{len(train_df)} train / {len(val_df)} val samples | grid {grid}x{grid} | device {device}")

    model = TinySaliency(args.img_size).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ---- overfit sanity check -------------------------------------------------
    if args.overfit_test:
        sub = train_df.iloc[:64]
        ds = GazeDataset(sub, args.data_dir, args.img_size, train=False, hflip=False)
        img, gaze = next(iter(DataLoader(ds, batch_size=len(ds))))
        img, gaze = img.to(device), gaze.to(device)
        target = make_target(gaze, grid, args.sigma)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        for step in range(301):
            model.train()
            loss = ce_loss(model(img), target)
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 50 == 0:
                model.eval()
                with torch.no_grad():
                    e = ang_err(decode(model(img)), gaze, args.fov).mean().item()
                print(f"step {step:3d} | loss {loss.item():.4f} | mean err {e:.2f} deg")
        print("If the loss did not drop clearly and the error did not shrink, fix the data/labels "
              "(coordinate convention, image-label pairing) before full training.")
        return

    # ---- baselines ------------------------------------------------------------
    report_baselines(torch.tensor(train_df[["x", "y"]].to_numpy(np.float32)),
                     torch.tensor(val_df[["x", "y"]].to_numpy(np.float32)),
                     grid, args.sigma, args.fov)

    train_dl = DataLoader(GazeDataset(train_df, args.data_dir, args.img_size, True, args.hflip),
                          batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                          drop_last=True, pin_memory=(device == "cuda"))
    val_dl = DataLoader(GazeDataset(val_df, args.data_dir, args.img_size, False, False),
                        batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total = args.epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=0.1)

    best, best_path = float("inf"), os.path.join(args.out_dir, "best.pt")
    for epoch in range(1, args.epochs + 1):
        model.train()
        run = 0.0
        for img, gaze in train_dl:
            img, gaze = img.to(device, non_blocking=True), gaze.to(device, non_blocking=True)
            loss = ce_loss(model(img), make_target(gaze, grid, args.sigma))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item()
        m = evaluate(model, val_dl, device, args.fov, grid, args.sigma)
        print(f"epoch {epoch:3d} | train {run / len(train_dl):.4f} | val loss {m['loss']:.4f} | "
              f"err {m['mean_deg']:.2f} deg (median {m['median_deg']:.2f}) | "
              f"<5deg {m['within5']:.3f} <10deg {m['within10']:.3f} | top5 {m['top5']:.3f}")
        if m["mean_deg"] < best:
            best = m["mean_deg"]
            torch.save(model.state_dict(), best_path)

    print(f"\nBest val mean angular error: {best:.2f} deg -> {best_path}")
    model.load_state_dict(torch.load(best_path, map_location=device))
    export_onnx(model, os.path.join(args.out_dir, "saliency.onnx"), args.img_size, args.export_batch, args.opset)


if __name__ == "__main__":
    main()