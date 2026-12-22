"""Standalone CIFAR-10 benchmark for activation functions (torch only).

Replicates the protocol of main_dataset_model.py closely:
  * torchvision ResNet-34 architecture (7x7 stem + maxpool, layers [3,4,6,3])
  * Adam lr=1e-3, batch_size=8, seed=42, CrossEntropyLoss
  * train transform: pad-4 random crop, random horizontal flip, ImageNet
    normalization, Cutout(1, 16)
  * activation modules replace every ReLU in the network
  * test accuracy evaluated on the full 10k CIFAR-10 test set each epoch

Differences: no torchvision dependency (data loaded from ../data local
python batches, augmentation done on GPU); train accuracy not re-evaluated.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from novel_activations import make_activation

DATA_ROOT = Path(__file__).resolve().parent.parent / "data" / "cifar-10-batches-py"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def setup_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def load_cifar10(device):
    def read_batch(path):
        with open(path, "rb") as f:
            d = pickle.load(f, encoding="bytes")
        x = torch.from_numpy(d[b"data"].reshape(-1, 3, 32, 32)).to(torch.uint8)
        y = torch.tensor(d[b"labels"], dtype=torch.long)
        return x, y

    train_x, train_y = [], []
    for i in range(1, 6):
        x, y = read_batch(DATA_ROOT / f"data_batch_{i}")
        train_x.append(x)
        train_y.append(y)
    test_x, test_y = read_batch(DATA_ROOT / "test_batch")
    return (
        torch.cat(train_x).to(device),
        torch.cat(train_y).to(device),
        test_x.to(device),
        test_y.to(device),
    )


def augment_batch(x_uint8: torch.Tensor, device) -> torch.Tensor:
    """x_uint8: [B,3,32,32] uint8. Returns normalized augmented float batch."""
    b = x_uint8.shape[0]
    x = x_uint8.float().div_(255.0)
    # pad 4 + random crop 32
    x = F.pad(x, (4, 4, 4, 4), mode="constant", value=0.0)
    top = torch.randint(0, 9, (b,), device=device)
    left = torch.randint(0, 9, (b,), device=device)
    ar = torch.arange(32, device=device)
    rows = top[:, None] + ar[None, :]
    cols = left[:, None] + ar[None, :]
    x = x[
        torch.arange(b, device=device)[:, None, None, None],
        torch.arange(3, device=device)[None, :, None, None],
        rows[:, None, :, None],
        cols[:, None, None, :],
    ]
    # random horizontal flip
    flip = torch.rand(b, device=device) < 0.5
    if flip.any():
        x[flip] = x[flip].flip(-1)
    # normalize
    x = (x - MEAN) / STD
    # cutout: one 16x16 hole per image, fill 0 (after normalization)
    cy = torch.randint(0, 32, (b,), device=device)
    cx = torch.randint(0, 32, (b,), device=device)
    yy = torch.arange(32, device=device)[None, :, None]
    xx = torch.arange(32, device=device)[None, None, :]
    mask = ((yy - cy[:, None, None]).abs() < 8) & ((xx - cx[:, None, None]).abs() < 8)
    x = x.masked_fill(mask[:, None, :, :], 0.0)
    return x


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


@torch.no_grad()
def evaluate(model, test_x, test_y, device, bs=512):
    model.eval()
    correct = 0
    total = 0
    for i in range(0, test_x.shape[0], bs):
        xb = test_x[i : i + bs].float().div_(255.0)
        xb = (xb - MEAN) / STD
        yb = test_y[i : i + bs]
        logits = model(xb)
        correct += (logits.argmax(1) == yb).sum().item()
        total += yb.shape[0]
    return correct / total


def run_one(act_name, args, device, train_x, train_y, test_x, test_y):
    setup_seed(args.seed)
    model = ResNet34(num_classes=10, act_name=act_name).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    n_train = train_x.shape[0]
    steps_per_epoch = (n_train + args.batch_size - 1) // args.batch_size
    start = time.time()
    history = []
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        ep_loss = 0.0
        for i in range(0, n_train, args.batch_size):
            idx = perm[i : i + args.batch_size]
            if idx.numel() == 0:
                break
            xb = augment_batch(train_x[idx], device)
            yb = train_y[idx]
            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            ep_loss += loss.item() * idx.numel()
        test_acc = evaluate(model, test_x, test_y, device)
        best = max(best, test_acc)
        history.append(test_acc)
        print(
            f"[{act_name}] epoch {epoch}/{args.epochs} "
            f"loss={ep_loss / n_train:.4f} test_acc={test_acc:.4f} "
            f"elapsed={time.time() - start:.1f}s",
            flush=True,
        )
    secs = time.time() - start
    result = {
        "activation": act_name,
        "dataset": "CIFAR10",
        "model": "resnet34",
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "params": n_params,
        "best_acc": best,
        "final_acc": history[-1],
        "history": history,
        "secs": round(secs, 1),
        "tag": args.tag,
    }
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--activations", type=str, default="relu,gelu,silu,swish,mish")
    p.add_argument("--dataset", type=str, default="CIFAR10")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", type=str, default="")
    p.add_argument("--result_dir", type=str, default="novel_results")
    args = p.parse_args()
    assert args.dataset == "CIFAR10", "only CIFAR10 is implemented in this bench"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    global MEAN, STD
    MEAN, STD = MEAN.to(device), STD.to(device)
    torch.backends.cudnn.benchmark = True
    print("device:", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)
    train_x, train_y, test_x, test_y = load_cifar10(device)
    out_dir = Path(args.result_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / (f"{args.tag}.jsonl" if args.tag else "runs.jsonl")
    for act in [x.strip() for x in args.activations.split(",") if x.strip()]:
        print("=" * 20, act, "=" * 20, flush=True)
        res = run_one(act, args, device, train_x, train_y, test_x, test_y)
        print(
            f"[{act}] best_acc={res['best_acc']:.4f} final_acc={res['final_acc']:.4f} "
            f"params={res['params']} secs={res['secs']}",
            flush=True,
        )
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
