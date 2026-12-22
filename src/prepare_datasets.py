"""Pre-resize Flowers102 / Food101 images into compact uint8 .npy caches.

Output goes to ../data/cache/ (gitignored) so the GPU benchmark only has to
do fast tensor crops on GPU.  Flowers102 is cached at 136x136 (for 128 crops),
Food101 at 72x72 (for 64 crops); each leaves an 8-pixel crop margin.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
SIZE_FLOWERS = 136
SIZE_FOOD = 72
DATA = Path(__file__).resolve().parent.parent / "data"
CACHE = DATA / "cache"


def prep_one(args):
    path, size = args
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = size / min(w, h)
    nw, nh = max(size, round(w * scale)), max(size, round(h * scale))
    img = img.resize((nw, nh), Image.BILINEAR)
    left, top = (nw - size) // 2, (nh - size) // 2
    img = img.crop((left, top, left + size, top + size))
    return np.asarray(img, dtype=np.uint8).tobytes()


def build(name, paths, labels, size, workers=12):
    n = len(paths)
    out_x = CACHE / f"{name}_x.npy"
    out_y = CACHE / f"{name}_y.npy"
    arr = np.lib.format.open_memmap(out_x, mode="w+", dtype=np.uint8, shape=(n, size, size, 3))
    lab = np.asarray(labels, dtype=np.int64)
    np.save(out_y, lab)
    args = [(p, size) for p in paths]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, buf in enumerate(ex.map(prep_one, args, chunksize=64)):
            arr[i] = np.frombuffer(buf, dtype=np.uint8).reshape(size, size, 3)
            if (i + 1) % 5000 == 0:
                print(f"{name}: {i+1}/{n}", flush=True)
    arr.flush()
    print(f"saved {out_x} {arr.shape}, {out_y}", flush=True)


def build_flowers():
    from scipy.io import loadmat

    root = DATA / "flowers-102"
    labels = loadmat(root / "imagelabels.mat")["labels"].ravel().astype(np.int64) - 1
    setid = loadmat(root / "setid.mat")
    trn = setid["trnid"].ravel().astype(np.int64) - 1
    val = setid["valid"].ravel().astype(np.int64) - 1
    tst = setid["tstid"].ravel().astype(np.int64) - 1
    # official split: train+val (2,040) used for training, test (6,149) for evaluation
    train_ids = np.concatenate([trn, val])
    test_ids = tst
    paths_tr = [str(root / "jpg" / f"image_{i+1:05d}.jpg") for i in train_ids]
    paths_te = [str(root / "jpg" / f"image_{i+1:05d}.jpg") for i in test_ids]
    build("flowers_train", paths_tr, labels[train_ids], SIZE_FLOWERS)
    build("flowers_test", paths_te, labels[test_ids], SIZE_FLOWERS)


def build_food101():
    root = DATA / "food-101"
    classes = sorted((root / "meta" / "classes.txt").read_text().strip().splitlines())
    cls2id = {c: i for i, c in enumerate(classes)}
    img_root = root / "images"

    def read_list(fn):
        lines = [l.strip() for l in (root / "meta" / fn).read_text().splitlines() if l.strip()]
        paths = [str(img_root / f"{l}.jpg") for l in lines]
        labels = [cls2id[l.split("/")[0]] for l in lines]
        return paths, labels

    tr_p, tr_y = read_list("train.txt")
    te_p, te_y = read_list("test.txt")
    build("food101_train", tr_p, tr_y, SIZE_FOOD)
    build("food101_test", te_p, te_y, SIZE_FOOD)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("flowers", "all"):
        build_flowers()
    if what in ("food", "all"):
        build_food101()
