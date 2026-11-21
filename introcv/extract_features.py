"""Batched official DINOv2 features; cached FP32, offline weights, all paths pinned."""

import argparse
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from .common import ROOT, SSD, CATEGORIES, MANDATORY, manifest, read_rgb, dump

sys.path.insert(0, str(ROOT / "vendor/AnomalyDINO"))
from src.backbones import DINOv2Wrapper
from src.utils import rotate_image, limit_cpu_threads


class OfflineDINO(DINOv2Wrapper):
    def load_model(self):
        model = torch.hub.load(
            str(ROOT / "vendor/dinov2"),
            "dinov2_vits14",
            source="local",
            pretrained=False,
        )
        model.load_state_dict(
            torch.load(
                SSD / "weights/dinov2_vits14_pretrain.pth",
                map_location="cpu",
                weights_only=True,
            )
        )
        self.patch_size = model.patch_size
        self.transform = self._dino_transform()
        return model.eval().requires_grad_(False).to(self.device)


class Images(Dataset):
    def __init__(self, records, rotation=False, corruption="clean"):
        self.records = records
        self.rotation = rotation
        self.corruption = corruption
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ]
        )

    def __len__(self):
        return len(self.records) * (8 if self.rotation else 1)

    def __getitem__(self, idx):
        i, a = divmod(idx, 8) if self.rotation else (idx, 0)
        im = read_rgb(self.records[i]["path"], self.corruption)
        if self.rotation:
            im = rotate_image(im, a * 45)
        return self.transform(im)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--categories", nargs="+", default=CATEGORIES)
    p.add_argument("--corruption", default="clean", choices=["clean", "dark", "blur"])
    p.add_argument("--batch-size", type=int, default=20)
    args = p.parse_args()
    limit_cpu_threads(4)
    torch.manual_seed(3407)
    wrapper = OfflineDINO("dinov2_vits14", "cuda", 448)
    torch.backends.cuda.matmul.allow_tf32 = False
    for cat in args.categories:
        m = manifest(cat)
        groups = {"test": (m["test"], False)}
        if args.corruption == "clean":
            groups.update(
                calibration=(m["calibration"], False),
                reference=(m["reference_pool"][:24], True),
            )
        for split, (records, rotation) in groups.items():
            directory = SSD / "cache/dinov2" / args.corruption / cat
            directory.mkdir(parents=True, exist_ok=True)
            marker = directory / f"{split}.json"
            if marker.exists():
                print("SKIP", marker, flush=True)
                continue
            ds = Images(records, rotation, args.corruption)
            dl = DataLoader(
                ds, batch_size=args.batch_size, num_workers=6, pin_memory=True
            )
            arrays = {
                name: np.lib.format.open_memmap(
                    directory / f"{split}_{name}.npy",
                    mode="w+",
                    dtype=np.float32,
                    shape=(len(ds), 1024, 384),
                )
                for name in ["last", "multi"]
            }
            t = time.perf_counter()
            pos = 0
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                for image in dl:
                    outputs = wrapper.model.get_intermediate_layers(
                        image.cuda(non_blocking=True), n=[3, 7, 11]
                    )
                    last = outputs[-1]
                    multi = torch.stack(
                        [F.normalize(x.float(), dim=-1) for x in outputs]
                    ).mean(0)
                    for key, x in [("last", last), ("multi", multi)]:
                        arrays[key][pos : pos + len(image)] = x.cpu().numpy()
                    pos += len(image)
                    if pos % 100 < args.batch_size:
                        print(cat, split, pos, "/", len(ds), flush=True)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t
            for ar in arrays.values():
                ar.flush()
            dump(
                marker,
                {
                    "records": records,
                    "rotation": rotation,
                    "corruption": args.corruption,
                    "images": len(ds),
                    "elapsed_s": elapsed,
                    "feature_ms_per_image": elapsed / len(ds) * 1000,
                    "peak_gpu_mb": torch.cuda.max_memory_allocated() / 1024**2,
                    "shape": [len(ds), 1024, 384],
                    "precision": "FP32",
                    "geometry": "RGB square 448, ImageNet normalization, 32x32 patches",
                    "backbone": "official DINOv2 ViT-S/14",
                    "multi_layers_0based": [3, 7, 11],
                },
            )
            print("DONE", marker, elapsed, flush=True)


if __name__ == "__main__":
    main()
