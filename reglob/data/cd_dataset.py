"""Bi-temporal change-detection datasets on a plain folder layout.

Layout: <root>/<split>/{A,B,label}/<name>.png  (binary label: 0 / 255 or 0 / 1)
Semantic CD adds <root>/<split>/{label1,label2}/<name>.png with class ids
(0 = unchanged / no label, 1..C = land-cover classes).

Training samples are random crops of the stored images. Validation and test
images are tiled into non-overlapping crops so that every labelled pixel is
evaluated exactly once.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def _read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _read_label(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.asarray(im)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr


def label_encoding_of(root: str, split: str) -> int:
    """Binarization threshold of a split: 127 for 0/255 (or lossy JPEG) masks, 0 for 0/1 masks.

    Every label file of the split is scanned once; mixed encodings (some files 0/1 with change, others
    with values > 1) raise. The result is cached in <root>/<split>/.label_encoding.json.
    """
    d = Path(root) / split / "label"
    files = sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)
    cache = Path(root) / split / ".label_encoding.json"
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("count") == len(files):
            return int(c["threshold"])
    small_pos = big = 0
    for f in files:
        m = int(_read_label(f).max())
        if m > 1:
            big += 1
        elif m == 1:
            small_pos += 1
    if big and small_pos:
        raise ValueError(f"{d}: mixed mask encodings ({small_pos} files with max 1, {big} with max > 1)")
    thr = 127 if big else 0
    try:
        cache.write_text(json.dumps({"count": len(files), "threshold": thr, "files_max_gt1": big, "files_max_eq1": small_pos}))
    except OSError:
        pass
    return thr


def list_names(root: Path, split: str) -> List[str]:
    a = root / split / "A"
    names = sorted(p.name for p in a.iterdir() if p.suffix.lower() in IMG_EXT)
    if not names:
        raise FileNotFoundError(f"no images under {a}")
    return names


class ChangeDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: str,
        crop: int = 256,
        train: bool = False,
        semantic: bool = False,
        swap_prob: float = 0.5,
        photometric: bool = True,
        names: Optional[List[str]] = None,
        max_items: Optional[int] = None,
        label_threshold: Optional[int] = None,
        aug_seed: int = 0,
        shift_aug: int = 0,
        shift_prob: float = 0.5,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.crop = crop
        self.train = train
        self.semantic = semantic
        self.swap_prob = swap_prob
        self.photometric = photometric
        self.names = names if names is not None else list_names(self.root, split)
        if max_items is not None:
            self.names = self.names[:max_items]
        # mask encoding: 0/255 masks (incl. lossy JPEG masks such as CDD) are binarized at 127,
        # 0/1 masks at 0. The caller passes the encoding decided on the TRAINING split
        # (``label_encoding_of``); evaluation splits never choose their own threshold.
        self.label_threshold = 127 if label_threshold is None else int(label_threshold)
        self.aug_seed = int(aug_seed)
        # misregistration augmentation: date 2 is translated by up to ``shift_aug`` px (reflect padding);
        # the label stays aligned with date 1, as when ground truth is drawn on one date of a misregistered pair
        self.shift_aug = int(shift_aug)
        self.shift_prob = float(shift_prob)
        self.epoch = 0
        self.index: List[Tuple[int, int, int]] = []
        if not train:
            for i, n in enumerate(self.names):
                with Image.open(self.root / split / "A" / n) as im:
                    w, h = im.size
                if h % crop or w % crop:
                    raise ValueError(f"{n}: {h}x{w} is not divisible by crop {crop}")
                for y in range(0, h, crop):
                    for x in range(0, w, crop):
                        self.index.append((i, y, x))

    def __len__(self) -> int:
        return len(self.names) if self.train else len(self.index)

    def _path(self, folder: str, n: str) -> Path:
        d = self.root / self.split
        p = d / folder / n
        if p.exists():
            return p
        stem = os.path.splitext(n)[0]
        for ext in IMG_EXT:
            q = d / folder / (stem + ext)
            if q.exists():
                return q
        raise FileNotFoundError(d / folder / n)

    def _load(self, i: int) -> Dict[str, np.ndarray]:
        n = self.names[i]

        def find(folder: str) -> Path:
            return self._path(folder, n)

        out = {"a": _read_rgb(find("A")), "b": _read_rgb(find("B")), "y": _read_label(find("label"))}
        if self.semantic:
            out["s1"] = _read_label(find("label1"))
            out["s2"] = _read_label(find("label2"))
        return out

    @staticmethod
    def _jitter(img: np.ndarray, rnd: random.Random) -> np.ndarray:
        x = img.astype(np.float32)
        if rnd.random() < 0.5:
            x = x * rnd.uniform(0.85, 1.15)
        if rnd.random() < 0.5:
            m = x.mean()
            x = (x - m) * rnd.uniform(0.85, 1.15) + m
        if rnd.random() < 0.3:
            g = x.mean(-1, keepdims=True)
            x = (x - g) * rnd.uniform(0.8, 1.2) + g
        return np.clip(x, 0, 255).astype(np.uint8)

    def __getitem__(self, idx: int):
        if self.train:
            # augmentation is a deterministic function of (seed, epoch, sample index): identical for any
            # number of workers, ranks or resume points
            rnd = random.Random(f"{self.aug_seed}-{self.epoch}-{idx}")
            s = self._load(idx)
            h, w = s["y"].shape
            c = self.crop
            if h < c or w < c:
                raise ValueError("image smaller than crop")
            y0 = rnd.randint(0, h - c)
            x0 = rnd.randint(0, w - c)
            s = {k: v[y0 : y0 + c, x0 : x0 + c] for k, v in s.items()}
            if rnd.random() < 0.5:
                s = {k: v[:, ::-1] for k, v in s.items()}
            if rnd.random() < 0.5:
                s = {k: v[::-1] for k, v in s.items()}
            k = rnd.randint(0, 3)
            if k:
                s = {kk: np.rot90(v, k) for kk, v in s.items()}
            if rnd.random() < self.swap_prob:
                s["a"], s["b"] = s["b"], s["a"]
                if self.semantic:
                    s["s1"], s["s2"] = s["s2"], s["s1"]
            if self.photometric:
                s["a"], s["b"] = self._jitter(s["a"], rnd), self._jitter(s["b"], rnd)
            if self.shift_aug > 0 and rnd.random() < self.shift_prob:
                k = self.shift_aug
                dy, dx = rnd.randint(-k, k), rnd.randint(-k, k)
                bb = np.pad(np.ascontiguousarray(s["b"]), ((k, k), (k, k), (0, 0)), mode="reflect")
                hh, ww = s["b"].shape[:2]
                s["b"] = bb[k + dy : k + dy + hh, k + dx : k + dx + ww]
            name = self.names[idx]
        else:
            i, y0, x0 = self.index[idx]
            s = self._load(i)
            c = self.crop
            s = {k: v[y0 : y0 + c, x0 : x0 + c] for k, v in s.items()}
            name = f"{self.names[i]}@{y0}_{x0}"

        def img(t: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(t)).permute(2, 0, 1).float().div_(127.5).sub_(1.0)

        y = (np.ascontiguousarray(s["y"]) > self.label_threshold).astype(np.int64)
        item = {"img1": img(s["a"]), "img2": img(s["b"]), "label": torch.from_numpy(y), "name": name}
        if self.semantic:
            item["sem1"] = torch.from_numpy(np.ascontiguousarray(s["s1"]).astype(np.int64))
            item["sem2"] = torch.from_numpy(np.ascontiguousarray(s["s2"]).astype(np.int64))
        return item
