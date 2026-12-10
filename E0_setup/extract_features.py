"""Turn every BRSET image into a list of numbers (features) with a frozen encoder.

Run:  python extract_features.py retfound_green
      python extract_features.py dinov2
      python extract_features.py retfound_meh

Output: features/<encoder>_<split>.npz with "image_id" and "features" (float16).
A file that already exists is skipped. Runs on the GPU if there is one.
"""
import argparse
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import InterpolationMode, v2

from load_brset import load_split

HERE = Path(__file__).resolve().parent
TAG = os.environ.get("RUN_TAG", "")  # e.g. "_gpu" writes to features_gpu/ instead of features/
GREEN_URL = ("https://github.com/justinengelmann/RETFound_Green/"
             "releases/download/v0.1/retfoundgreen_statedict.pth")


def retfound_green():
    """Settings follow the RETFound-Green README."""
    weights = HERE / "weights" / "retfoundgreen_statedict.pth"
    if not weights.exists():
        weights.parent.mkdir(exist_ok=True)
        part = weights.with_suffix(".part")
        urllib.request.urlretrieve(GREEN_URL, part)
        part.rename(weights)
    model = timm.create_model("vit_small_patch14_reg4_dinov2", img_size=(392, 392),
                              num_classes=0, checkpoint_path=str(weights))
    model.global_pool = "avg"
    return model, 392, InterpolationMode.BILINEAR, (0.5,) * 3, (0.5,) * 3


def dinov2():
    """DINOv2 ViT-L at 224 pixels, a general (not retinal) encoder."""
    model = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=True,
                              img_size=224, num_classes=0)
    return (model, 224, InterpolationMode.BICUBIC,
            (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def retfound_meh():
    """RETFound-MEH (ViT-L/16, 224 px). The feature is the mean of the image
    tokens followed by a normalisation layer, as in the authors' code.
    The authors crop the centre of the image; here, as for the other encoders,
    the whole image is resized to a square (no crop)."""
    model = timm.create_model("vit_large_patch16_224", num_classes=0, global_pool="avg")
    with torch.serialization.safe_globals([argparse.Namespace]):  # the file stores its training settings
        checkpoint = torch.load(HERE / "weights" / "RETFound_mae_meh.pth",
                                map_location="cpu", weights_only=True)
    state = checkpoint.get("model", checkpoint)
    state = {k: v for k, v in state.items() if not k.startswith(("decoder", "head"))
             and k != "mask_token"}
    result = model.load_state_dict(state, strict=False)
    print("not in checkpoint:", result.missing_keys)
    print("ignored from checkpoint:", result.unexpected_keys)
    assert all(k.startswith("fc_norm") for k in result.missing_keys), "weights did not load"
    return (model, 224, InterpolationMode.BICUBIC,
            (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


ENCODERS = {"retfound_green": retfound_green, "dinov2": dinov2, "retfound_meh": retfound_meh}


class Images(torch.utils.data.Dataset):
    def __init__(self, records, transform):
        self.records, self.transform = records, transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        with Image.open(self.records[i]["path"]) as image:
            return self.transform(image.convert("RGB"))


def main(name):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, size, interpolation, mean, std = ENCODERS[name]()
    model.eval().to(device)
    transform = v2.Compose([
        v2.ToImage(),
        v2.Resize((size, size), interpolation=interpolation, antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean, std),
    ])
    (HERE / f"features{TAG}").mkdir(exist_ok=True)

    for split in ["val", "test", "train"]:
        out = HERE / f"features{TAG}" / f"{name}_{split}.npz"
        if out.exists():
            continue
        records = load_split(split)
        loader = DataLoader(Images(records, transform), batch_size=32, num_workers=6)
        batches = []
        with torch.inference_mode():
            for i, images in enumerate(loader):
                batches.append(model(images.to(device)).cpu().numpy().astype(np.float16))
                if i % 20 == 0:
                    print(f"{name} {split}: {i + 1}/{len(loader)} batches", flush=True)
        features = np.concatenate(batches)
        assert len(features) == len(records) and np.isfinite(features).all()
        np.savez(out, image_id=[r["path"].stem for r in records], features=features)
        print(f"saved {out.name} {features.shape}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
