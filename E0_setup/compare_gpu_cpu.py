"""Compare CPU and GPU features of one encoder. Prints summary numbers only.

Run:  python compare_gpu_cpu.py retfound_meh
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
name = sys.argv[1]

for split in ["val", "test", "train"]:
    cpu = np.load(HERE / "features" / f"{name}_{split}.npz")
    gpu = np.load(HERE / "features_gpu" / f"{name}_{split}.npz")
    assert list(cpu["image_id"]) == list(gpu["image_id"]), "image order differs"
    a, b = gpu["features"].astype(np.float32), cpu["features"].astype(np.float32)
    diff = np.abs(a - b)
    cosine = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    print(f"{split}: shape {a.shape}, finite {np.isfinite(a).all()}, "
          f"identical values {(diff == 0).mean():.3f}, max abs diff {diff.max():.4f}, "
          f"lowest cosine {cosine.min():.6f}")
