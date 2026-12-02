"""Evaluate fixed image pooling rules on the four clean multi-instance VisA categories."""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import sklearn
import torch
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
from torch.nn import functional as F
from torchvision import transforms

from .common import ROOT, SSD, normal_threshold, tail_score

CATEGORIES = ("candle", "capsules", "macaroni1", "macaroni2")
SEEDS = (0, 1, 2)
METHODS = ("global_top11", "local_2x2", "component_tail")
CONNECTIVITY = ndimage.generate_binary_structure(2, 1)


def commit(path):
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def extract(model, records, visa, preprocess, rotate_image, rotate=False):
    pending = []

    def encode():
        batch = torch.stack(pending).cuda()
        return model.get_intermediate_layers(batch, n=[3, 7, 11])[-1]

    for record in records:
        image = cv2.imdecode(
            np.fromfile(visa / record["id"], dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if image is None:
            raise FileNotFoundError(record["id"])
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (448, 448), interpolation=cv2.INTER_AREA)
        for angle in range(0, 360, 45) if rotate else [0]:
            pending.append(preprocess(rotate_image(rgb, angle) if rotate else rgb))
            if len(pending) == 4:
                yield encode()
                pending.clear()
    if pending:
        yield encode()


def query_grid(normalized_queries, bank, keep):
    grid = np.zeros((32, 32), np.float32)
    if keep.any():
        best = torch.full((len(normalized_queries),), -float("inf"), device="cuda")
        for chunk in bank.split(16384):
            best = torch.maximum(best, (normalized_queries @ chunk.T).amax(dim=1))
        grid[keep] = (1 - best).clamp_min(0).cpu().numpy()
    return grid


def pooling_scores(grid, components):
    global_score = tail_score(grid)
    windows = np.lib.stride_tricks.sliding_window_view(grid, (2, 2))
    local_score = float(windows.mean(axis=(-1, -2)).max())
    component_score = max(
        (tail_score(grid[mask]) for mask in components), default=global_score
    )
    return dict(
        global_top11=global_score, local_2x2=local_score, component_tail=component_score
    )


def compare(records, metrics_records, published):
    """Each category's test and calibration identities recur across the three seeds."""
    test = [r for r in records if r["split"] == "test"]
    calibration = [r for r in records if r["split"] == "calibration"]
    labels = np.array([r["label"] for r in test], int)
    category = test[0]["category"]
    seed = test[0]["seed"]
    reference = metrics_records[(category, seed)]
    rows = []
    baseline_pred = None
    for method in METHODS:
        threshold = normal_threshold([r[method] for r in calibration])
        scores = np.array([r[method] for r in test])
        pred = scores > threshold
        if baseline_pred is None:
            baseline_pred = pred
        fp = int(np.sum((labels == 0) & pred))
        fn = int(np.sum((labels == 1) & ~pred))
        row = dict(
            category=category,
            seed=seed,
            method=method,
            threshold=threshold,
            auroc=roc_auc_score(labels, scores),
            ap=average_precision_score(labels, scores),
            fpr=float(fp / (labels == 0).sum()),
            fnr=float(fn / (labels == 1).sum()),
            fp=fp,
            fn=fn,
            n_normal=int((labels == 0).sum()),
            n_anomaly=int((labels == 1).sum()),
            repaired_fp=int(np.sum((labels == 0) & baseline_pred & ~pred)),
            new_fp=int(np.sum((labels == 0) & ~baseline_pred & pred)),
            repaired_fn=int(np.sum((labels == 1) & ~baseline_pred & pred)),
            new_fn=int(np.sum((labels == 1) & baseline_pred & ~pred)),
        )
        rows.append(row)
    base = rows[0]
    audit = dict(
        category=category,
        seed=seed,
        archive_delta_auroc=base["auroc"] - float(reference["image_auroc"]),
        archive_delta_ap=base["ap"] - float(reference["image_ap"]),
        archive_delta_fp=base["fp"] - int(reference["FP"]),
        archive_delta_fn=base["fn"] - int(reference["FN"]),
        seed0_decisions_compared=0,
        seed0_decisions_different="",
        seed0_max_abs_score_diff="",
    )
    if seed == 0:
        archive = {
            r["id"]: r
            for r in published
            if r["category"] == category and int(r["seed"]) == 0
        }
        assert {r["id"] for r in test} == archive.keys()
        archived_pred = np.array(
            [archive[r["id"]]["baseline_outcome"] in ("TP", "FP") for r in test]
        )
        audit["seed0_decisions_compared"] = len(test)
        audit["seed0_decisions_different"] = int(np.sum(archived_pred != baseline_pred))
        audit["seed0_max_abs_score_diff"] = max(
            abs(r["global_top11"] - float(archive[r["id"]]["baseline_score"]))
            for r in test
        )
    return rows, audit


def aggregate(metrics):
    summary = []
    for method in METHODS:
        subset = [r for r in metrics if r["method"] == method]
        row = dict(
            method=method, categories=len(CATEGORIES), reference_selections=len(SEEDS)
        )
        for key in ("auroc", "ap", "fpr", "fnr"):
            seeds = [
                np.mean([r[key] for r in subset if r["seed"] == seed]) for seed in SEEDS
            ]
            row[key + "_mean"] = np.mean(seeds)
            row[key + "_sd"] = np.std(seeds, ddof=1)
        for key in ("fp", "fn", "repaired_fp", "new_fp", "repaired_fn", "new_fn"):
            row[key + "_image_seed_decisions"] = sum(r[key] for r in subset)
        summary.append(row)
    return summary


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visa", type=Path, default=SSD / "datasets/VisA_raw")
    parser.add_argument("--dino-source", type=Path, default=ROOT / "vendor/dinov2")
    parser.add_argument(
        "--weights", type=Path, default=SSD / "weights/dinov2_vits14_pretrain.pth"
    )
    parser.add_argument("--output", type=Path, default=SSD / "multi_instance_pooling")
    parser.add_argument(
        "--published-dir", type=Path, default=ROOT / "results/final_visuals"
    )
    args = parser.parse_args()
    from importlib.metadata import version

    sys.path.insert(0, str(ROOT / "vendor/AnomalyDINO"))
    from src.backbones import DINOv2Wrapper
    from src.utils import rotate_image

    start = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(3407)
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    threadpool_limits(2)
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = json.loads((ROOT / "configs/provenance.json").read_text())
    with args.weights.open("rb") as stream:
        weight_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    assert weight_sha == provenance["dinov2_weight_sha256"]
    assert commit(args.dino_source) == provenance["dinov2"]
    assert commit(ROOT / "vendor/AnomalyDINO") == provenance["AnomalyDINO"]

    model = torch.hub.load(
        str(args.dino_source), "dinov2_vits14", source="local", pretrained=False
    )
    model.load_state_dict(
        torch.load(args.weights, map_location="cpu", weights_only=True)
    )
    model.eval().requires_grad_(False).cuda()
    preprocess = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    wrapper = DINOv2Wrapper.__new__(DINOv2Wrapper)
    wrapper.layers = None
    archive = read_csv(args.published_dir / "image_diagnostics.csv")
    archive_metrics = {
        (r["category"], int(r["seed"])): r
        for r in read_csv(args.published_dir / "method_metrics.csv")
        if r["scope"] == "all12" and r["method"] == "baseline"
    }
    all_records, metrics, audits, coverage = [], [], [], []
    ref_ids = {}
    for cat in CATEGORIES:
        manifest = json.loads(
            (ROOT / "configs/manifests" / (cat + ".json")).read_text()
        )
        ids = [
            r["id"]
            for records in (
                manifest["reference_pool"][:24],
                manifest["calibration"],
                manifest["test"],
            )
            for r in records
        ]
        assert len(set(ids)) == len(ids) and len(manifest["calibration"]) == 64
        banks = []
        ref_ids[cat] = {}
        for seed in SEEDS:
            refs = manifest["reference_pool"][8 * seed : 8 * (seed + 1)]
            ref_ids[cat][seed] = [r["id"] for r in refs]
            assert len(refs) == 8 and all(r["label"] == 0 for r in refs)
            features = torch.cat(
                list(
                    extract(
                        model, refs, args.visa, preprocess, rotate_image, rotate=True
                    )
                )
            )
            banks.append(F.normalize(features.reshape(-1, 384), dim=-1))
            del features
        for split in ("calibration", "test"):
            start_split = time.perf_counter()
            records = manifest[split]
            if split == "calibration":
                assert all(r["label"] == 0 for r in records)
            observed_counts = []
            for batch in extract(model, records, args.visa, preprocess, rotate_image):
                for features in batch:
                    r = records[len(observed_counts)]
                    np.random.seed(3407)
                    keep = wrapper.compute_background_mask(
                        features.cpu().numpy(),
                        (32, 32),
                        threshold=10,
                        masking_type=True,
                    )
                    keep = keep.reshape(32, 32)
                    cc, count = ndimage.label(keep, structure=CONNECTIVITY)
                    sizes = np.bincount(cc.ravel(), minlength=count + 1)
                    components = [cc == i for i in range(1, count + 1) if sizes[i] >= 4]
                    observed_counts.append(len(components))
                    q = F.normalize(
                        features[torch.from_numpy(keep.ravel()).cuda()], dim=-1
                    )
                    for seed, bank in enumerate(banks):
                        grid = query_grid(q, bank, keep)
                        scores = pooling_scores(grid, components)
                        all_records.append(
                            dict(
                                category=cat,
                                split=split,
                                id=r["id"],
                                label=r["label"],
                                seed=seed,
                                retained_components=len(components),
                                **scores,
                            )
                        )
            n = np.asarray(observed_counts)
            assert len(n) == len(records)
            coverage.append(
                dict(
                    category=cat,
                    split=split,
                    images=len(n),
                    median=float(np.median(n)),
                    zero_components=int((n == 0).sum()),
                    one_component=int((n == 1).sum()),
                    multiple_components=int((n > 1).sum()),
                    multiple_fraction=float((n > 1).mean()),
                )
            )
            print(
                cat,
                split,
                len(n),
                "images in",
                round(time.perf_counter() - start_split, 1),
                "s",
                flush=True,
            )
        for seed in SEEDS:
            rows, audit = compare(
                [r for r in all_records if r["category"] == cat and r["seed"] == seed],
                archive_metrics,
                archive,
            )
            metrics.extend(rows)
            audits.append(audit)
        del banks
    write_csv(args.output / "scores.csv", all_records)
    write_csv(args.output / "category_seed_metrics.csv", metrics)
    write_csv(args.output / "baseline_audit.csv", audits)
    write_csv(args.output / "component_coverage.csv", coverage)
    summary = aggregate(metrics)
    write_csv(args.output / "summary.csv", summary)
    run = dict(
        repo_commit_at_execution=commit(ROOT),
        dino_commit=provenance["dinov2"],
        anomalydino_commit=provenance["AnomalyDINO"],
        weights_sha256=weight_sha,
        categories=CATEGORIES,
        seeds=SEEDS,
        references=ref_ids,
        elapsed_seconds_after_imports=time.perf_counter() - start,
        torch=torch.__version__,
        torchvision=version("torchvision"),
        numpy=np.__version__,
        opencv=cv2.__version__,
        scikit_learn=sklearn.__version__,
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        system=platform.system(),
        python=platform.python_version(),
    )
    (args.output / "provenance.json").write_text(
        json.dumps(run, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "Complete in", round(run["elapsed_seconds_after_imports"], 1), "s", flush=True
    )


if __name__ == "__main__":
    main()
