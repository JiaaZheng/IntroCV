"""Profile paired single-image inference through the final FP32 anomaly map."""

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from .common import ROOT, SSD, manifest, tail_score, to_map
from .study_crop_blur import (
    box_pixels,
    build_banks,
    five_views,
    read_image,
    resize,
    view_batches,
)
from .study_instance_pooling import commit, query_grid, read_csv, write_csv


def timestamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def inspect(model, wrapper, image, global_bank, expanded):
    torch.cuda.reset_peak_memory_stats()
    start = timestamp()
    rgb = read_image(image)
    views = [resize(rgb)] if expanded is None else five_views(rgb)
    ready = timestamp()
    feature = view_batches(model, views)
    encoded = timestamp()
    np.random.seed(3407)
    mask = wrapper.compute_background_mask(
        feature[0].cpu().numpy(), (32, 32), threshold=10, masking_type=True
    ).reshape(32, 32)
    masks = [mask]
    boxes = box_pixels(256, 256)
    if expanded is not None:
        fg = cv2.resize(
            mask.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST
        )
        for x, y, xx, yy in boxes:
            masks.append(
                cv2.resize(
                    fg[y:yy, x:xx], (32, 32), interpolation=cv2.INTER_NEAREST
                ).astype(bool)
            )
    grids = []
    for i, keep in enumerate(masks):
        valid = torch.from_numpy(keep.ravel()).cuda()
        normalized = F.normalize(feature[i][valid], dim=-1)
        grids.append(query_grid(normalized, global_bank if i == 0 else expanded, keep))
    score = max(tail_score(grid) for grid in grids)
    scored = timestamp()
    heat = to_map(grids[0])
    for grid, (x, y, xx, yy) in zip(grids[1:], boxes):
        tile_map = cv2.resize(
            to_map(grid), (xx - x, yy - y), interpolation=cv2.INTER_LINEAR
        )
        np.maximum(heat[y:yy, x:xx], tile_map, out=heat[y:yy, x:xx])
    finish = timestamp()
    timings = dict(
        decode_views_ms=(ready - start) * 1000,
        encoder_ms=(encoded - ready) * 1000,
        mask_retrieval_score_ms=(scored - encoded) * 1000,
        pixel_map_ms=(finish - scored) * 1000,
        total_ms=(finish - start) * 1000,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    return score, heat, timings


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visa", type=Path, default=SSD / "datasets/VisA_raw")
    parser.add_argument("--dino-source", type=Path, default=ROOT / "vendor/dinov2")
    parser.add_argument(
        "--anomaly-source", type=Path, default=ROOT / "vendor/AnomalyDINO"
    )
    parser.add_argument(
        "--weights", type=Path, default=SSD / "weights/dinov2_vits14_pretrain.pth"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/inspection_runtime"
    )
    args = parser.parse_args()
    expected = json.loads((ROOT / "configs/provenance.json").read_text())
    with args.weights.open("rb") as handle:
        weight_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    if (commit(args.dino_source), commit(args.anomaly_source), weight_hash) != (
        expected["dinov2"],
        expected["AnomalyDINO"],
        expected["dinov2_weight_sha256"],
    ):
        raise ValueError("Unexpected DINO source or weights")
    sys.path.insert(0, str(args.anomaly_source))
    from src.backbones import DINOv2Wrapper
    from src.utils import rotate_image

    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    threadpool_limits(2)
    torch.manual_seed(3407)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = torch.hub.load(
        str(args.dino_source), "dinov2_vits14", source="local", pretrained=False
    )
    model.load_state_dict(
        torch.load(args.weights, map_location="cpu", weights_only=True)
    )
    model.eval().requires_grad_(False).cuda()
    wrapper = DINOv2Wrapper.__new__(DINOv2Wrapper)
    wrapper.layers = None
    data = manifest("cashew")
    normals, defects = (
        [r for r in data["test"] if r["label"] == label][:4] for label in (0, 1)
    )
    images = [r for pair in zip(normals, defects, strict=True) for r in pair]
    if len(images) != 8:
        raise ValueError("Expected eight distinct test images")
    released = {
        r["id"]: r
        for r in read_csv(ROOT / "results/crop_blur/cashew_scores.csv")
        if r["split"] == "test" and r["condition"] == "clean"
    }
    global_peaks = {
        r["id"]: float(r["map_max"])
        for r in read_csv(ROOT / "results/final_visuals/image_diagnostics.csv")
        if r["category"] == "cashew"
    }
    bank, expanded = build_banks(
        model, data["reference_pool"][:8], args.visa, rotate_image
    )
    paired_maps = {}
    rows = []
    summaries = []
    for method in ("five_view", "global"):
        if method == "global":
            del expanded
            expanded = None
        torch.cuda.empty_cache()
        # Separate normal and anomalous warmups per method, outside the recorded passes.
        for record in images[:2]:
            inspect(model, wrapper, args.visa / record["id"], bank, expanded)
        for repeat in range(3):
            for record in images:
                uid = record["id"]
                score, heat, timings = inspect(
                    model, wrapper, args.visa / uid, bank, expanded
                )
                released_score = float(released[uid][method + "_score"])
                if (
                    abs(score - released_score) > 1e-4
                    or heat.shape != (256, 256)
                    or not np.isfinite(heat).all()
                ):
                    raise ValueError(
                        f"Invalid score or heatmap for {method}, {uid}: {score} vs {released_score}"
                    )
                if method == "five_view":
                    paired_maps[uid] = heat
                elif (heat - paired_maps[uid]).max() > 1e-4:
                    raise ValueError(f"Five-view map lower than global branch on {uid}")
                rows.append(
                    dict(
                        method=method,
                        repeat=repeat + 1,
                        id=uid,
                        label=record["label"],
                        score=score,
                        released_score=released_score,
                        map_max=float(heat.max()),
                        archived_global_map_max=global_peaks[uid],
                        **timings,
                    )
                )
        measurements = [r for r in rows if r["method"] == method]
        summary = {"method": method, "images": len(images), "repeats": 3}
        for k in timings:
            values = [r[k] for r in measurements]
            summary[k] = (
                max(values) if k == "peak_allocated_mib" else float(np.mean(values))
            )
        summary["bank_mib"] = (
            bank.nbytes + (0 if expanded is None else expanded.nbytes)
        ) / 2**20
        summaries.append(summary)
        print(summary, flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "measurements.csv", rows)
    write_csv(args.output / "summary.csv", summaries)
    meta = dict(
        category="cashew",
        selection=0,
        reference_ids=[r["id"] for r in data["reference_pool"][:8]],
        gpu=torch.cuda.get_device_name(),
        python=platform.python_version(),
        os=platform.system(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        numpy=np.__version__,
        opencv=cv2.__version__,
        weight_sha256=weight_hash,
        dinov2=expected["dinov2"],
        anomaly_dino=expected["AnomalyDINO"],
    )
    (args.output / "run.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
