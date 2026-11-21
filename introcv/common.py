"""Shared data, calibration and evaluation protocol for AIAA 3201 Project 2."""

from pathlib import Path
import json
import math
import os
import time
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, label
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = (
    Path(os.environ.get("CV_ROOT", Path(__file__).resolve().parents[1]))
    .expanduser()
    .resolve()
)
SSD = Path(os.environ.get("CV_STORAGE", ROOT / "artifacts")).expanduser().resolve()


def storage_path(value):
    """Resolve a data path relative to CV_STORAGE; accept legacy local archives."""
    path = Path(value)
    return path if path.is_absolute() else SSD / path


def portable(value):
    """Persist data identities without embedding machine-specific locations."""
    if isinstance(value, dict):
        return {k: portable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable(v) for v in value]
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, str):
        for base in (SSD, ROOT):
            prefix = str(base) + "/"
            if value.startswith(prefix):
                return value[len(prefix) :]
    return value


CATEGORIES = [
    "candle",
    "capsules",
    "cashew",
    "chewinggum",
    "fryum",
    "macaroni1",
    "macaroni2",
    "pcb1",
    "pcb2",
    "pcb3",
    "pcb4",
    "pipe_fryum",
]
MANDATORY = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
INPUT_SIZE = 448
EVAL_SIZE = 256


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(portable(value), indent=2, allow_nan=False))
    tmp.replace(path)


def manifest(category):
    return json.loads((ROOT / "configs" / "manifests" / f"{category}.json").read_text())


def read_rgb(path, corruption="clean"):
    im = cv2.cvtColor(cv2.imread(str(storage_path(path))), cv2.COLOR_BGR2RGB)
    im = cv2.resize(im, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    if corruption == "dark":
        im = (im.astype(np.float32) * 0.65).clip(0, 255).astype(np.uint8)
    elif corruption == "blur":
        im = cv2.GaussianBlur(im, (0, 0), 1.5)
    return im


def mask(record):
    if not record.get("mask"):
        return np.zeros((EVAL_SIZE, EVAL_SIZE), np.uint8)
    im = cv2.imread(str(storage_path(record["mask"])), cv2.IMREAD_GRAYSCALE)
    return (
        cv2.resize(im, (EVAL_SIZE, EVAL_SIZE), interpolation=cv2.INTER_NEAREST) > 0
    ).astype(np.uint8)


def to_map(patch):
    # Common geometry and smoothing for all feature methods; never per-image normalization.
    p = cv2.resize(
        patch.astype(np.float32),
        (INPUT_SIZE, INPUT_SIZE),
        interpolation=cv2.INTER_LINEAR,
    )
    p = gaussian_filter(p, 4)
    return cv2.resize(p, (EVAL_SIZE, EVAL_SIZE), interpolation=cv2.INTER_LINEAR)


def tail_score(patch):
    a = np.asarray(patch).ravel()
    n = max(1, int(np.ceil(a.size * 0.01)))
    return float(np.partition(a, -n)[-n:].mean())


def normal_threshold(scores, alpha=0.05):
    a = np.sort(np.asarray(scores, dtype=np.float64))
    if not len(a):
        raise ValueError("No normal calibration scores")
    k = min(len(a), math.ceil((len(a) + 1) * (1 - alpha)))
    return float(a[k - 1])


def aupro(masks, maps, limit=0.30, bins=4096):
    """Binned PRO integral, 4-connected components, normalized FPR range [0,.30].

    Each ground-truth component has equal total weight; histograms avoid a large
    threshold x pixels loop. Scores are quantized only for this reported metric.
    """
    lo, hi = float(maps.min()), float(maps.max())
    if hi <= lo:
        return 0.0
    hp = np.zeros(bins, np.float64)
    hn = np.zeros(bins, np.float64)
    regions = 0
    for gt, am in zip(masks, maps):
        ids = np.minimum(
            ((am - lo) / (hi - lo) * (bins - 1)).astype(np.int32), bins - 1
        )
        hn += np.bincount(ids[gt == 0], minlength=bins)
        components, n = label(gt)
        for c in range(1, n + 1):
            vals = ids[components == c]
            if len(vals):
                hp += np.bincount(vals, minlength=bins) / len(vals)
                regions += 1
    if not regions or hn.sum() == 0:
        return 0.0
    fpr = np.r_[0, np.cumsum(hn[::-1]) / hn.sum()]
    pro = np.r_[0, np.cumsum(hp[::-1]) / regions]
    keep = fpr < limit
    x = np.r_[fpr[keep], limit]
    y = np.r_[pro[keep], np.interp(limit, fpr, pro)]
    return float(np.trapezoid(y, x) / limit)


def evaluate(records, scores, maps, calibration_scores, calibration_maps, metadata):
    gt = np.stack([mask(r) for r in records])
    y = np.array([r["label"] for r in records], np.uint8)
    scores = np.asarray(scores, np.float32)
    maps = np.asarray(maps, np.float32)
    threshold = normal_threshold(calibration_scores)
    pixel_threshold = float(np.quantile(np.asarray(calibration_maps), 0.995))
    pred = scores > threshold
    flat_gt, flat_score = gt.ravel(), maps.ravel()
    result = dict(metadata)
    result.update(
        image_auroc=float(roc_auc_score(y, scores)),
        image_ap=float(average_precision_score(y, scores)),
        pixel_auroc=float(roc_auc_score(flat_gt, flat_score)),
        pixel_ap=float(average_precision_score(flat_gt, flat_score)),
        aupro_030=aupro(gt, maps),
        threshold=threshold,
        pixel_threshold=pixel_threshold,
        test_fpr=float(pred[y == 0].mean()),
        test_fnr=float((~pred[y == 1]).mean()),
        calibration_fpr=float((np.asarray(calibration_scores) > threshold).mean()),
        calibration_n=len(calibration_scores),
        test_n=len(records),
        metrics_protocol={
            "input_size": INPUT_SIZE,
            "eval_size": EVAL_SIZE,
            "aupro_fpr_limit": 0.30,
            "aupro_bins": 4096,
            "component_connectivity": 4,
            "threshold_source": "held-out normal training images only",
            "nominal_image_fpr": 0.05,
            "pixel_calibration_quantile": 0.995,
        },
    )
    return result, pred, pixel_threshold


def save_run(
    directory, records, scores, maps, calibration_scores, calibration_maps, metadata
):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    metrics, pred, pixel_t = evaluate(
        records, scores, maps, calibration_scores, calibration_maps, metadata
    )
    np.savez_compressed(
        directory / "predictions.npz",
        scores=np.asarray(scores, np.float32),
        maps=np.asarray(maps, np.float16),
        calibration_scores=np.asarray(calibration_scores, np.float32),
    )
    rows = []
    for r, s, p in zip(records, scores, pred):
        rows.append(
            dict(
                r,
                score=float(s),
                prediction=int(p),
                error=("FP" if p else "FN") if p != r["label"] else "correct",
            )
        )
    dump(directory / "predictions.json", rows)
    dump(directory / "metrics.json", metrics)
    print(json.dumps(metrics), flush=True)
    return metrics
