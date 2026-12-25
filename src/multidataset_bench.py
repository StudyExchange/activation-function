"""Controlled multi-dataset benchmark for activation functions.

Datasets: CIFAR10, CIFAR100, Flowers102, Food101 (ResNet-34 from scratch).
Controlled variables: same backbone, same data/splits/preprocessing,
same optimizer/schedule/epochs/batch size, only the activation changes.
Default optimization setting: AdamW (CLI value "adam", kept for legacy
command lines), cosine LR, weight decay 5e-4, AMP fp16, seeds 42/43/44.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from novel_activations import make_activation

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CACHE = DATA / "cache"
OUT_DIR = Path(__file__).resolve().parent / "novel_results"

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def setup_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def _cifar_batches(root, prefix, key_label):
    xs, ys = [], []
    for i in range(1, 6):
        with open(root / f"{prefix}_batch_{i}", "rb") as f:
            d = pickle.load(f, encoding="bytes")
        xs.append(torch.from_numpy(d[b"data"].reshape(-1, 3, 32, 32)))
        ys.extend(d[key_label])
    return torch.stack(xs).flatten(0, 1), torch.tensor(ys, dtype=torch.long)


def load_cifar10(device):
    root = DATA / "cifar-10-batches-py"
    tr_x, tr_y = _cifar_batches(root, "data", b"labels")
    with open(root / "test_batch", "rb") as f:
        d = pickle.load(f, encoding="bytes")
    te_x = torch.from_numpy(d[b"data"].reshape(-1, 3, 32, 32))
    te_y = torch.tensor(d[b"labels"], dtype=torch.long)
    return tr_x.to(device).to(torch.uint8), tr_y.to(device), te_x.to(device).to(torch.uint8), te_y.to(device), 10, 32


def load_cifar100(device):
    root = DATA / "cifar-100-python"
    with open(root / "train", "rb") as f:
        d = pickle.load(f, encoding="bytes")
    tr_x = torch.from_numpy(d[b"data"].reshape(-1, 3, 32, 32)).to(torch.uint8)
    tr_y = torch.tensor(d[b"fine_labels"], dtype=torch.long)
    with open(root / "test", "rb") as f:
        d = pickle.load(f, encoding="bytes")
    te_x = torch.from_numpy(d[b"data"].reshape(-1, 3, 32, 32)).to(torch.uint8)
    te_y = torch.tensor(d[b"fine_labels"], dtype=torch.long)
    return tr_x.to(device), tr_y.to(device), te_x.to(device), te_y.to(device), 100, 32


def _load_cache_nchw(name, device):
    x = np.load(CACHE / f"{name}_x.npy", mmap_mode="r")
    x = torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).contiguous()
    y = torch.from_numpy(np.load(CACHE / f"{name}_y.npy")).long()
    return x.to(device).to(torch.uint8), y.to(device)


def load_flowers(device):
    tr_x, tr_y = _load_cache_nchw("flowers_train", device)
    te_x, te_y = _load_cache_nchw("flowers_test", device)
    return tr_x, tr_y, te_x, te_y, 102, 128


def load_food101(device):
    # keep caches on CPU to save GPU memory; move uint8 batches to GPU on the fly
    tr_x = torch.from_numpy(np.ascontiguousarray(np.load(CACHE / "food101_train_x.npy", mmap_mode="r"))).permute(0, 3, 1, 2).contiguous()
    tr_y = torch.from_numpy(np.load(CACHE / "food101_train_y.npy")).long()
    te_x = torch.from_numpy(np.ascontiguousarray(np.load(CACHE / "food101_test_x.npy", mmap_mode="r"))).permute(0, 3, 1, 2).contiguous()
    te_y = torch.from_numpy(np.load(CACHE / "food101_test_y.npy")).long()
    return tr_x, tr_y, te_x, te_y, 101, 64


DATASET_LOADERS = {
    "CIFAR10": load_cifar10,
    "CIFAR100": load_cifar100,
    "Flowers102": load_flowers,
    "Food101": load_food101,
}

# Reasonable, fixed per-dataset presets (identical across activations/seeds).
PRESETS = {
    "CIFAR10": dict(epochs=30, batch_size=128, lr=0.001),
    "CIFAR100": dict(epochs=30, batch_size=128, lr=0.001),
    "Flowers102": dict(epochs=50, batch_size=32, lr=0.001),
    "Food101": dict(epochs=15, batch_size=256, lr=0.001),
}


# ---------------------------------------------------------------------------
# GPU data pipeline
# ---------------------------------------------------------------------------
def prepare_train_batch(x_u8, idx, resolution, device):
    """Return normalized augmented batch from uint8 NCHW tensor."""
    if resolution == 32:
        xb = x_u8[idx].to(device, non_blocking=True).float().div_(255.0)
        b = xb.shape[0]
        xb = F.pad(xb, (4, 4, 4, 4), mode="constant", value=0.0)
        top = torch.randint(0, 9, (b,), device=device)
        left = torch.randint(0, 9, (b,), device=device)
        ar = torch.arange(32, device=device)
        rows = top[:, None] + ar[None, :]
        cols = left[:, None] + ar[None, :]
        xb = xb[
            torch.arange(b, device=device)[:, None, None, None],
            torch.arange(3, device=device)[None, :, None, None],
            rows[:, None, :, None],
            cols[:, None, None, :],
        ]
        flip = torch.rand(b, device=device) < 0.5
        if flip.any():
            xb[flip] = xb[flip].flip(-1)
        xb = (xb - MEAN.to(device)) / STD.to(device)
        cy = torch.randint(0, 32, (b,), device=device)
        cx = torch.randint(0, 32, (b,), device=device)
        yy = torch.arange(32, device=device)[None, :, None]
        xx = torch.arange(32, device=device)[None, None, :]
        mask = ((yy - cy[:, None, None]).abs() < 8) & ((xx - cx[:, None, None]).abs() < 8)
        return xb.masked_fill(mask[:, None], 0.0)
    else:
        # caches leave an 8-pixel margin: 136->128 (Flowers102), 72->64 (Food101).
        # Both cases have 9x9 possible random-crop positions.
        xb = x_u8[idx].to(device, non_blocking=True).float().div_(255.0)
        b = xb.shape[0]
        top = torch.randint(0, 9, (b,), device=device)
        left = torch.randint(0, 9, (b,), device=device)
        off = resolution  # 128 for Flowers102, 64 for Food101
        ar = torch.arange(off, device=device)
        rows = top[:, None] + ar[None, :]
        cols = left[:, None] + ar[None, :]
        xb = xb[
            torch.arange(b, device=device)[:, None, None, None],
            torch.arange(3, device=device)[None, :, None, None],
            rows[:, None, :, None],
            cols[:, None, None, :],
        ]
        flip = torch.rand(b, device=device) < 0.5
        if flip.any():
            xb[flip] = xb[flip].flip(-1)
        xb = (xb - MEAN.to(device)) / STD.to(device)
        cy = torch.randint(0, off, (b,), device=device)
        cx = torch.randint(0, off, (b,), device=device)
        yy = torch.arange(off, device=device)[None, :, None]
        xx = torch.arange(off, device=device)[None, None, :]
        mask = ((yy - cy[:, None, None]).abs() < 8) & ((xx - cx[:, None, None]).abs() < 8)
        return xb.masked_fill(mask[:, None], 0.0)


@torch.no_grad()
def evaluate(model, x_u8, y, resolution, device, bs=512, amp=False):
    model.eval()
    correct = 0
    total = 0
    for i in range(0, x_u8.shape[0], bs):
        xb = x_u8[i : i + bs].to(device, non_blocking=True).float().div_(255.0)
        if resolution == 32:
            xb = (xb - MEAN.to(device)) / STD.to(device)
        else:
            off = (xb.shape[2] - resolution) // 2
            xb = xb[:, :, off : off + resolution, off : off + resolution]
            xb = (xb - MEAN.to(device)) / STD.to(device)
        with torch.amp.autocast("cuda", enabled=amp):
            logits = model(xb)
        correct += (logits.argmax(1) == y[i : i + bs].to(device)).sum().item()
        total += y[i : i + bs].shape[0]
    return correct / total


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride, act_name):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.act1 = make_activation(act_name, planes)
        self.act2 = make_activation(act_name, planes)
        self.downsample = None
        if stride != 1 or inplanes != planes * self.expansion:
            self.downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes * self.expansion, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion),
            )

    def forward(self, x):
        identity = x
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = out + identity
        return self.act2(out)


class ResNet34(nn.Module):
    def __init__(self, num_classes=10, act_name="relu"):
        super().__init__()
        self.inplanes = 64
        self.act_stem = make_activation(act_name, 64)
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 3, 1, act_name)
        self.layer2 = self._make_layer(128, 4, 2, act_name)
        self.layer3 = self._make_layer(256, 6, 2, act_name)
        self.layer4 = self._make_layer(512, 3, 2, act_name)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, planes, blocks, stride, act_name):
        layers = [BasicBlock(self.inplanes, planes, stride, act_name)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.inplanes, planes, 1, act_name))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.act_stem(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x).flatten(1)
        return self.fc(x)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def run_one(dataset, act_name, seed, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preset = PRESETS[dataset]
    epochs = args.epochs or preset["epochs"]
    bs = args.batch_size or preset["batch_size"]
    lr = args.lr if args.lr is not None else preset["lr"]

    setup_seed(seed)
    tr_x, tr_y, te_x, te_y, num_classes, resolution = DATASET_LOADERS[dataset](device)
    # Food101 keeps its large training cache on CPU (batches moved on the fly);
    # its test cache fits on GPU. Other datasets already live on device.
    if dataset == "Food101":
        te_x = te_x.to(device)
    model = ResNet34(num_classes=num_classes, act_name=act_name).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = nn.CrossEntropyLoss()
    if args.optimizer == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=args.weight_decay)
    else:  # CLI value "adam" maps to AdamW (matches the documented protocol)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    else:
        scheduler = None
    use_amp = bool(args.amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    n = tr_x.shape[0]
    steps = math.ceil(n / bs)
    print(
        f"[{dataset}/{act_name}/seed{seed}] n={n} steps={steps} epochs={epochs} bs={bs} lr={lr} "
        f"res={resolution} params={n_params}",
        flush=True,
    )
    t0 = time.time()
    best = -1.0
    hist = []
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        ep_loss = 0.0
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            if dataset == "Food101":
                xb = prepare_train_batch(tr_x[idx], torch.arange(idx.numel()), resolution, device)
            else:
                xb = prepare_train_batch(tr_x, idx, resolution, device)
            yb = tr_y[idx].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(xb)
                loss = criterion(out, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            ep_loss += loss.item() * idx.numel()
        test_acc = evaluate(model, te_x, te_y, resolution, device, amp=use_amp)
        best = max(best, test_acc)
        hist.append(test_acc)
        if scheduler is not None:
            scheduler.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"[{dataset}/{act_name}/s{seed}] ep{epoch:03d}/{epochs} loss={ep_loss/n:.4f} "
                f"test={test_acc*100:.2f} best={best*100:.2f} t={time.time()-t0:.0f}s",
                flush=True,
            )
    res = {
        "dataset": dataset,
        "activation": act_name,
        "seed": seed,
        "epochs": epochs,
        "batch_size": bs,
        "lr": lr,
        "optimizer": args.optimizer,
        "scheduler": args.scheduler,
        "resolution": resolution,
        "params": n_params,
        "best_acc": best,
        "final_acc": hist[-1],
        "history": hist,
        "secs": round(time.time() - t0, 1),
        "tag": args.tag,
    }
    print(f"[{dataset}/{act_name}/s{seed}] DONE best={best*100:.2f} final={hist[-1]*100:.2f} secs={res['secs']}", flush=True)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", type=str, default="CIFAR10")
    p.add_argument("--activations", type=str, default="relu,silu,DNRawEnergyLinearSkip")
    p.add_argument("--seeds", type=str, default="42")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--optimizer", type=str, default="adam", choices=["sgd", "adam"])
    p.add_argument("--scheduler", type=str, default="cosine", choices=["cosine", "none"])
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--amp", type=int, default=1)
    p.add_argument("--tag", type=str, default="multi")
    p.add_argument("--only", type=str, default="", help="run only this dataset:act:seed")
    args = p.parse_args()
    global MEAN, STD
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MEAN, STD = MEAN.to(device), STD.to(device)
    torch.backends.cudnn.benchmark = True
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jsonl = OUT_DIR / f"{args.tag}.jsonl"
    acts = [x.strip() for x in args.activations.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    for ds in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        for act in acts:
            for seed in seeds:
                if args.only and f"{ds}:{act}:{seed}" != args.only:
                    continue
                res = run_one(ds, act, seed, args)
                with open(jsonl, "a") as f:
                    f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
