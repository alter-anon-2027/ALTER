"""Content-level leakage audit: identical image files (or identical A/B pairs) across splits.

Usage: python tools/content_leakage_audit.py <dataset_root> [<dataset_root> ...] --out research/V2_LEAKAGE_AUDIT.json
Hashes every A and B image (SHA-256 of the file bytes) per split and reports cross-split collisions of
single images and of (A, B) pairs. Pair collisions are leakage; single-image collisions can be
legitimate (e.g. the same pre-change tile reused) and are reported for inspection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    report = {}
    pool = ThreadPoolExecutor(32)
    for root in args.roots:
        root = Path(root)
        splits = [s for s in ("train", "val", "test") if (root / s / "A").exists()]
        img, pair = {}, {}
        for sp in splits:
            names = sorted(p.name for p in (root / sp / "A").iterdir() if p.suffix.lower() in EXT)
            ha = list(pool.map(sha, [root / sp / "A" / n for n in names]))
            hb = list(pool.map(sha, [root / sp / "B" / n for n in names]))
            img[sp] = set(ha) | set(hb)
            pair[sp] = set(zip(ha, hb))
        res = {"splits": {s: len(pair[s]) for s in splits}}
        for i, a in enumerate(splits):
            for b in splits[i + 1:]:
                res[f"pair_overlap_{a}_{b}"] = len(pair[a] & pair[b])
                res[f"image_overlap_{a}_{b}"] = len(img[a] & img[b])
        report[root.name] = res
        print(root.name, res, flush=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
