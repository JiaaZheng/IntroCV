"""Official AnomalyDINO masking and cosine 1NN with cached batched extraction.

Uniform square input/evaluation geometry is an explicit course adaptation,
not a claim to reproduce the original paper's aspect-preserving metrics.
"""

import argparse
import fcntl
import sys
import time
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .common import (
    ROOT,
    SSD,
    CATEGORIES,
    MANDATORY,
    manifest,
    to_map,
    tail_score,
    save_run,
)

sys.path.insert(0, str(ROOT / "vendor/AnomalyDINO"))
from src.backbones import DINOv2Wrapper
from src.utils import limit_cpu_threads


def foreground(features):
    # Use the upstream implementation exactly, including its documented flattened morphology.
    np.random.seed(3407)
    wrapper = DINOv2Wrapper.__new__(DINOv2Wrapper)
    wrapper.layers = None
    return wrapper.compute_background_mask(
        features, (32, 32), threshold=10, masking_type=True
    )


class Memory:
    def __init__(self, features, fraction=1.0, selection="random", seed=0):
        t = time.perf_counter()
        x = F.normalize(torch.as_tensor(np.array(features), device="cuda"), dim=-1)
        self.full_n = len(x)
        if fraction < 1:
            n = max(1, int(len(x) * fraction))
            g = torch.Generator(device="cuda").manual_seed(seed)
            if selection == "random":
                idx = torch.randperm(len(x), generator=g, device="cuda")[:n]
            else:
                # Coverage selection in a fixed random projection; chunked greedy k-center.
                # Prototype count is capped explicitly for practical construction cost.
                n = min(n, 2048)
                projection = torch.randn(x.shape[1], 32, generator=g, device="cuda") / (
                    32**0.5
                )
                z = x @ projection
                dist = torch.full((len(x),), float("inf"), device="cuda")
                indices = []
                j = 0
                for _ in range(n):
                    indices.append(j)
                    d = (z - z[j]).square().sum(-1)
                    dist = torch.minimum(dist, d)
                    j = int(dist.argmax())
                idx = torch.tensor(indices, device="cuda")
            x = x[idx]
        self.bank = x
        torch.cuda.synchronize()
        self.setup_s = time.perf_counter() - t

    def search(self, features):
        q = F.normalize(torch.as_tensor(np.array(features), device="cuda"), dim=-1)
        best = torch.full((len(q),), -float("inf"), device="cuda")

        for k in range(0, len(self.bank), 16384):
            b = self.bank[k : k + 16384]
            for j in range(0, len(q), 4096):
                sim = q[j : j + 4096] @ b.T
                best[j : j + 4096] = torch.maximum(
                    best[j : j + 4096], sim.max(-1).values
                )
        return (1 - best).clamp_min(0).cpu().numpy()


def score_set(features, last_features, memory, masking=True):
    maps = []
    scores = []
    search_t = 0.0
    mask_t = 0.0
    for f, l in zip(features, last_features):
        t = time.perf_counter()
        keep = foreground(l) if masking else np.ones(1024, bool)
        mask_t += time.perf_counter() - t
        t = time.perf_counter()
        raw = np.zeros(1024, np.float32)
        if keep.any():
            raw[keep] = memory.search(f[keep])
        search_t += time.perf_counter() - t
        scores.append(tail_score(raw))
        maps.append(to_map(raw.reshape(32, 32)))
    return np.array(scores), np.array(maps), search_t, mask_t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--categories", nargs="+", default=CATEGORIES)
    p.add_argument("--shots", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument(
        "--variant",
        choices=["last", "multi", "random25", "coreset", "nomask", "norotation"],
        default="last",
    )
    p.add_argument("--corruption", default="clean", choices=["clean", "dark", "blur"])
    args = p.parse_args()
    lockdir = SSD / "runs/.locks"
    lockdir.mkdir(exist_ok=True, parents=True)
    lock = (
        lockdir
        / f'dino_{args.variant}_{args.corruption}_{"_".join(args.categories)}.lock'
    ).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    limit_cpu_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    for cat in args.categories:
        m = manifest(cat)
        clean = SSD / "cache/dinov2/clean" / cat
        query = SSD / "cache/dinov2" / args.corruption / cat
        key = "multi" if args.variant == "multi" else "last"
        ref = np.load(clean / f"reference_{key}.npy", mmap_mode="r")
        cal = np.load(clean / f"calibration_{key}.npy", mmap_mode="r")
        cal_last = np.load(clean / "calibration_last.npy", mmap_mode="r")
        test = np.load(query / f"test_{key}.npy", mmap_mode="r")
        test_last = np.load(query / "test_last.npy", mmap_mode="r")
        for shot in args.shots:
            for seed in args.seeds:
                out = (
                    SSD
                    / "runs"
                    / f"dino_{args.variant}"
                    / args.corruption
                    / cat
                    / f"{shot}shot_seed{seed}"
                )
                if (out / "metrics.json").exists():
                    continue
                torch.cuda.reset_peak_memory_stats()
                start = seed * shot * 8
                stop = (seed + 1) * shot * 8
                r = ref[start:stop]
                if args.variant == "norotation":
                    r = r[::8]
                fraction = (
                    0.25
                    if args.variant == "random25"
                    else (0.05 if args.variant == "coreset" else 1.0)
                )
                memory = Memory(
                    r.reshape(-1, 384),
                    fraction,
                    "coreset" if args.variant == "coreset" else "random",
                    seed,
                )
                c, cm, ct, cmt = score_set(
                    cal, cal_last, memory, args.variant != "nomask"
                )
                s, am, st, smt = score_set(
                    test, test_last, memory, args.variant != "nomask"
                )
                feature_meta = json.loads((query / "test.json").read_text())
                metadata = {
                    "method": f"AnomalyDINO-{args.variant}",
                    "category": cat,
                    "shot": shot,
                    "seed": seed,
                    "corruption": args.corruption,
                    "reference_ids": [
                        r["id"]
                        for r in m["reference_pool"][seed * shot : (seed + 1) * shot]
                    ],
                    "feature_ms_per_image": feature_meta["feature_ms_per_image"],
                    "scoring_ms_per_image": st / len(test) * 1000,
                    "masking_ms_per_image": smt / len(test) * 1000,
                    "memory_setup_s": memory.setup_s,
                    "bank_vectors": len(memory.bank),
                    "full_bank_vectors": memory.full_n,
                    "bank_mb": memory.bank.numel()
                    * memory.bank.element_size()
                    / 1024**2,
                    "peak_gpu_mb_scoring": torch.cuda.max_memory_allocated() / 1024**2,
                    "peak_gpu_mb_feature": feature_meta["peak_gpu_mb"],
                    "feature_cache": True,
                    "geometry_adaptation": True,
                    "layers_0based": [3, 7, 11] if key == "multi" else [11],
                }
                save_run(out, m["test"], s, am, c, cm, metadata)
                del memory


if __name__ == "__main__":
    main()
