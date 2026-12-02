"""Controlled five-view blur comparison on the fixed clean-normal calibration split."""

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
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from .common import ROOT, SSD, normal_threshold, tail_score
from .study_instance_pooling import commit, read_csv, write_csv

BOXES = [(0, 0, 0.6, 0.6), (0.4, 0, 1, 0.6), (0, 0.4, 0.6, 1), (0.4, 0.4, 1, 1)]
DETECTORS = ("global_score", "five_view_score")
CONDITIONS = ("clean", "native_blur", "legacy_global_blur")


def box_pixels(width, height):
    return [
        (round(x * width), round(y * height), round(xx * width), round(yy * height))
        for x, y, xx, yy in BOXES
    ]


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def resize(image):
    return cv2.resize(image, (448, 448), interpolation=cv2.INTER_AREA)


def five_views(image):
    h, w = image.shape[:2]
    return [resize(image)] + [
        resize(image[y:yy, x:xx]) for x, y, xx, yy in box_pixels(w, h)
    ]


def view_batches(model, frames):
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[None, :, None, None]
    chunks = []
    for offset in range(0, len(frames), 5):
        x = (
            torch.from_numpy(np.stack(frames[offset : offset + 5]))
            .cuda()
            .permute(0, 3, 1, 2)
            .float()
            / 255
        )
        chunks.append(model.get_intermediate_layers((x - mean) / std, n=[11])[0])
    return torch.cat(chunks)


def build_banks(model, refs, visa, rotate_image):
    global_features = []
    tile_features = []
    for ref in refs:
        views = five_views(read_image(visa / ref["id"]))
        for deg in range(0, 360, 45):
            feats = view_batches(model, [rotate_image(view, deg) for view in views])
            global_features.append(feats[:1])
            tile_features.append(feats[1:])
    global_bank = F.normalize(torch.cat(global_features).reshape(-1, 384), dim=-1)
    tile_bank = F.normalize(torch.cat(tile_features).reshape(-1, 384), dim=-1)
    return global_bank, torch.cat([global_bank, tile_bank])


def search(features, masks, bank):
    """Exhaustive FP32 1-NN. Combine the valid descriptors from all query views."""
    rows = [f[torch.from_numpy(m).cuda()] for f, m in zip(features, masks)]
    q = F.normalize(torch.cat(rows), dim=-1)
    out = []
    if len(q):
        # Limit the maximum similarity tile to 128 MiB.
        for block in q.split(2048):
            best = torch.full((len(block),), -float("inf"), device="cuda")
            for chunk in bank.split(16384):
                best = torch.maximum(best, (block @ chunk.T).amax(dim=1))
            out.append((1 - best).clamp_min(0))
        all_dist = torch.cat(out).cpu().numpy()
    else:
        all_dist = np.empty(0, np.float32)
    scores, pos = [], 0
    for keep in masks:
        n = int(keep.sum())
        raw = np.zeros(1024, np.float32)
        raw[keep] = all_dist[pos : pos + n]
        scores.append(tail_score(raw))
        pos += n
    return scores


def view_scores(feature, wrapper, global_bank, expanded_bank):
    np.random.seed(3407)
    keep = wrapper.compute_background_mask(
        feature[0].cpu().numpy(), (32, 32), threshold=10, masking_type=True
    )
    global_score = search(feature[:1], [keep.ravel()], global_bank)[0]
    if len(feature) == 1:
        return [global_score] + [""] * 5
    fg = cv2.resize(
        keep.reshape(32, 32).astype(np.uint8),
        (256, 256),
        interpolation=cv2.INTER_NEAREST,
    )
    masks = [
        cv2.resize(fg[y:yy, x:xx], (32, 32), interpolation=cv2.INTER_NEAREST)
        .ravel()
        .astype(bool)
        for x, y, xx, yy in box_pixels(256, 256)
    ]
    tiles = search(feature[1:], masks, expanded_bank)
    return [global_score, *tiles, max(global_score, *tiles)]


def native_blur(rgb):
    h, w = rgb.shape[:2]
    return cv2.GaussianBlur(
        rgb,
        (0, 0),
        sigmaX=1.5 * w / 448,
        sigmaY=1.5 * h / 448,
        borderType=cv2.BORDER_DEFAULT,
    )


def score_record(model, rgb, wrapper, banks, split, matched_calibration):
    if matched_calibration:
        frames = five_views(native_blur(rgb))
        conditions = [("native_blur", slice(0, 5))]
    else:
        frames = five_views(rgb)
        conditions = [("clean", slice(0, 5))]
        if split == "test":
            frames.extend(five_views(native_blur(rgb)))
            frames.append(cv2.GaussianBlur(frames[0], (0, 0), 1.5))
            conditions.extend(
                [("native_blur", slice(5, 10)), ("legacy_global_blur", slice(10, 11))]
            )
    features = view_batches(model, frames)
    for condition, selection in conditions:
        yield condition, view_scores(features[selection], wrapper, *banks)


def collect(model, groups, visa, wrapper, banks, cat, matched_calibration):
    rows = []
    columns = ["global_score", "tile0", "tile1", "tile2", "tile3", "five_view_score"]
    splits = ["calibration"] if matched_calibration else ["calibration", "test"]
    for split in splits:
        start = time.perf_counter()
        for i, record in enumerate(groups[split], 1):
            rgb = read_image(visa / record["id"])
            for condition, scores in score_record(
                model, rgb, wrapper, banks, split, matched_calibration
            ):
                rows.append(
                    dict(
                        category=cat,
                        seed=0,
                        split=split,
                        id=record["id"],
                        label=record["label"],
                        condition=condition,
                        **dict(zip(columns, scores)),
                    )
                )
            if i % 40 == 0 or i == len(groups[split]):
                print(
                    cat,
                    split,
                    i,
                    "/",
                    len(groups[split]),
                    round(time.perf_counter() - start, 1),
                    "s",
                    flush=True,
                )
    return rows


def verify_scores(rows, groups, cat, matched_calibration):
    expected = {}
    splits = ["calibration"] if matched_calibration else ["test", "calibration"]
    for split in splits:
        conditions = (
            ["native_blur"]
            if matched_calibration
            else (CONDITIONS if split == "test" else ["clean"])
        )
        for condition in conditions:
            for record in groups[split]:
                expected[(split, condition, record["id"])] = int(record["label"])
    if len(rows) != len(expected):
        raise ValueError(f"Wrong score row count for {cat}")
    seen = set()
    for row in rows:
        key = (row["split"], row["condition"], row["id"])
        if (
            row["category"] != cat
            or int(row["seed"])
            or key in seen
            or expected.get(key) != int(row["label"])
        ):
            raise ValueError(f"Unmatched score row for {cat}: {key}")
        seen.add(key)
        if not np.isfinite(float(row["global_score"])):
            raise ValueError(f"Non-finite global score for {key}")
        if row["condition"] != "legacy_global_blur":
            view = [
                float(row[k])
                for k in ["global_score", "tile0", "tile1", "tile2", "tile3"]
            ]
            if not np.isfinite(view).all() or float(row["five_view_score"]) != max(
                view
            ):
                raise ValueError(f"Inconsistent five-view aggregation for {key}")


def check_text_digest(path, digest):
    # Recorded run hashes use original bytes. Git may convert LF and CRLF on checkout.
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() == digest:
        return
    lf = data.replace(b"\r\n", b"\n")
    if digest not in (
        hashlib.sha256(lf).hexdigest(),
        hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest(),
    ):
        raise ValueError(f"Content checksum mismatch for {path}")


def paired_counts(rows, metrics):
    cutoffs = {
        r["method"]: r["threshold"] for r in metrics if r["condition"] == "clean"
    }
    result = []
    for condition in ("clean", "native_blur"):
        records = [
            r for r in rows if r["condition"] == condition and r["split"] == "test"
        ]
        good = np.array([int(r["label"]) == 0 for r in records])
        global_ng, five_ng = [
            np.array([float(r[k]) > cutoffs[k] for r in records]) for k in DETECTORS
        ]
        result.append(
            dict(
                category=rows[0]["category"],
                condition=condition,
                repaired_fp=int(np.sum(good & global_ng & ~five_ng)),
                new_fp=int(np.sum(good & ~global_ng & five_ng)),
                repaired_fn=int(np.sum(~good & ~global_ng & five_ng)),
                new_fn=int(np.sum(~good & global_ng & ~five_ng)),
            )
        )
    return result


def summarize(output, protocol, metrics, pairs):
    summary, transitions = [], []
    for group, categories in [
        ("All 12", protocol["categories"]),
        ("Multiple instances", protocol["predeclared_subgroup"]),
    ]:
        for condition in CONDITIONS:
            for method in (
                DETECTORS[:1] if condition == "legacy_global_blur" else DETECTORS
            ):
                items = [
                    r
                    for r in metrics
                    if r["category"] in categories
                    and r["condition"] == condition
                    and r["method"] == method
                ]
                if {r["category"] for r in items} != set(categories) or len(
                    items
                ) != len(categories):
                    raise ValueError("Incomplete category metrics for " + group)
                summary.append(
                    dict(
                        group=group,
                        condition=condition,
                        method=method,
                        categories=len(items),
                        **{
                            k: np.mean([r[k] for r in items])
                            for k in ["image_auroc", "image_ap", "fpr", "fnr"]
                        },
                        n_test=sum(r["n_normal"] + r["n_anomaly"] for r in items),
                        fp=sum(r["fp"] for r in items),
                        fn=sum(r["fn"] for r in items),
                    )
                )
            if condition != "legacy_global_blur":
                items = [
                    r
                    for r in pairs
                    if r["condition"] == condition and r["category"] in categories
                ]
                transitions.append(
                    dict(
                        group=group,
                        condition=condition,
                        categories=len(categories),
                        **{
                            k: sum(r[k] for r in items)
                            for k in ["repaired_fp", "new_fp", "repaired_fn", "new_fn"]
                        },
                    )
                )
    write_csv(output / "summary.csv", summary)
    write_csv(output / "paired_summary.csv", transitions)


def summarize_primary(output, published, protocol, proto_path):
    archived_clean = read_csv(published / "final_visuals/image_diagnostics.csv")
    archived_metrics = read_csv(published / "domain_robustness/per_category.csv")
    metric_rows, audits, pairs = [], [], []
    for cat in protocol["categories"]:
        path = output / f"{cat}_scores.csv"
        meta = json.loads((output / f"{cat}_run.json").read_text(encoding="utf-8"))
        manifest_path = ROOT / "configs/manifests" / f"{cat}.json"
        check_text_digest(proto_path, meta["protocol_sha256"])
        check_text_digest(manifest_path, meta["manifest_sha256"])
        check_text_digest(path, meta["scores_sha256"])
        rows = read_csv(path)
        verify_scores(
            rows, json.loads(manifest_path.read_text(encoding="utf-8")), cat, False
        )
        metrics, parity = results_for_category(rows, archived_clean, archived_metrics)
        metric_rows.extend(metrics)
        audits.extend(parity)
        pairs.extend(paired_counts(rows, metrics))
    write_csv(output / "category_metrics.csv", metric_rows)
    write_csv(output / "parity.csv", audits)
    summarize(output, protocol, metric_rows, pairs)


def results_for_category(rows, archived_clean, archived_metrics):
    cat = rows[0]["category"]
    metrics, parity = [], []
    cal = [r for r in rows if r["split"] == "calibration"]
    assert len(cal) == 64 and all(int(r["label"]) == 0 for r in cal)
    clean_by_id = {
        r["id"]: r
        for r in archived_clean
        if r["category"] == cat and int(r["seed"]) == 0
    }
    for cond in CONDITIONS:
        rs = [r for r in rows if r["split"] == "test" and r["condition"] == cond]
        assert {r["id"] for r in rs} == set(clean_by_id)
        y = np.array([int(r["label"]) for r in rs])
        for method in DETECTORS[:1] if cond == "legacy_global_blur" else DETECTORS:
            theta = normal_threshold([float(r[method]) for r in cal])
            s = np.array([float(r[method]) for r in rs])
            pred = s > theta
            fp, fn = int(np.sum((y == 0) & pred)), int(np.sum((y == 1) & ~pred))
            row = dict(
                category=cat,
                seed=0,
                condition=cond,
                method=method,
                threshold=theta,
                image_auroc=roc_auc_score(y, s),
                image_ap=average_precision_score(y, s),
                fp=fp,
                fn=fn,
                n_normal=int((y == 0).sum()),
                n_anomaly=int((y == 1).sum()),
                fpr=float(fp / (y == 0).sum()),
                fnr=float(fn / (y == 1).sum()),
            )
            metrics.append(row)
            if cond == "clean":
                prefix = "baseline" if method == "global_score" else "crops"
                ap = [clean_by_id[r["id"]] for r in rs]
                orig = np.array([r[prefix + "_outcome"] in ("FP", "TP") for r in ap])
                ascores = np.array([float(r[prefix + "_score"]) for r in ap])
                parity.append(
                    dict(
                        category=cat,
                        method=method,
                        condition="clean",
                        n=len(y),
                        different_decisions=int(np.sum(orig != pred)),
                        max_score_difference=float(np.max(np.abs(ascores - s))),
                        auroc_delta=float(
                            row["image_auroc"] - roc_auc_score(y, ascores)
                        ),
                        fp_delta=int(fp - np.sum((y == 0) & orig)),
                        fn_delta=int(fn - np.sum((y == 1) & ~orig)),
                    )
                )
            if cond == "legacy_global_blur":
                a = next(
                    r
                    for r in archived_metrics
                    if r["category"] == cat
                    and int(r["seed"]) == 0
                    and r["condition"] == "blur"
                )
                parity.append(
                    dict(
                        category=cat,
                        method=method,
                        condition=cond,
                        n=len(y),
                        different_decisions="",
                        max_score_difference="",
                        auroc_delta=row["image_auroc"] - float(a["image_auroc"]),
                        fp_delta=fp - round(float(a["test_fpr"]) * (y == 0).sum()),
                        fn_delta=fn - round(float(a["test_fnr"]) * (y == 1).sum()),
                    )
                )
    return metrics, parity


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visa", type=Path, default=SSD / "datasets/VisA_raw")
    parser.add_argument("--dino-source", type=Path, default=ROOT / "vendor/dinov2")
    parser.add_argument(
        "--weights", type=Path, default=SSD / "weights/dinov2_vits14_pretrain.pth"
    )
    parser.add_argument("--published-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=SSD / "crop_blur")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--matched-calibration",
        action="store_true",
        help="Score the same 64 held-out normal images per category under native blur.",
    )
    modes.add_argument(
        "--summarize-only",
        action="store_true",
        help="Rebuild primary metrics, archive audit and paired summaries from all category score files.",
    )
    args = parser.parse_args()
    proto_path = ROOT / "docs/CROP_BLUR_PROTOCOL.json"
    protocol = json.loads(proto_path.read_text(encoding="utf-8"))
    if args.summarize_only:
        summarize_primary(args.output, args.published_dir, protocol, proto_path)
        return
    sys.path.insert(0, str(ROOT / "vendor/AnomalyDINO"))
    from src.backbones import DINOv2Wrapper
    from src.utils import rotate_image

    args.output.mkdir(parents=True, exist_ok=True)
    proto_sha = hashlib.sha256(proto_path.read_bytes()).hexdigest()
    provenance = json.loads((ROOT / "configs/provenance.json").read_text())
    assert (
        commit(args.dino_source) == provenance["dinov2"]
        and commit(ROOT / "vendor/AnomalyDINO") == provenance["AnomalyDINO"]
    )
    with args.weights.open("rb") as stream:
        assert (
            hashlib.file_digest(stream, "sha256").hexdigest()
            == provenance["dinov2_weight_sha256"]
        )
    torch.manual_seed(3407)
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    threadpool_limits(2)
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
    for cat in protocol["categories"]:
        start = time.perf_counter()
        mpath = ROOT / "configs/manifests" / (cat + ".json")
        manifest = json.loads(mpath.read_text())
        groups = dict(
            reference=manifest["reference_pool"][:8],
            calibration=manifest["calibration"],
            test=manifest["test"],
        )
        all_ids = [r["id"] for group in groups.values() for r in group]
        assert len(all_ids) == len(set(all_ids)) and len(groups["reference"]) == 8
        assert all(r["label"] == 0 for r in groups["reference"] + groups["calibration"])
        suffix = "_blur_calibration" if args.matched_calibration else ""
        out = args.output / (cat + suffix + (".csv" if suffix else "_scores.csv"))
        meta_path = args.output / (cat + suffix + "_run.json")
        if out.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            check_text_digest(proto_path, meta["protocol_sha256"])
            check_text_digest(mpath, meta["manifest_sha256"])
            check_text_digest(out, meta["scores_sha256"])
            rows = read_csv(out)
        else:
            print("Building", cat, "banks", flush=True)
            banks = build_banks(model, groups["reference"], args.visa, rotate_image)
            assert [len(bank) for bank in banks] == [65536, 327680]
            rows = collect(
                model, groups, args.visa, wrapper, banks, cat, args.matched_calibration
            )
            verify_scores(rows, groups, cat, args.matched_calibration)
            del banks
            tmp = out.with_suffix(".tmp")
            write_csv(tmp, rows)
            tmp.replace(out)
            meta = dict(
                category=cat,
                manifest_sha256=hashlib.sha256(mpath.read_bytes()).hexdigest(),
                reference_ids=[r["id"] for r in groups["reference"]],
                protocol_sha256=proto_sha,
                scores_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
                elapsed_s=time.perf_counter() - start,
                repo_commit=commit(ROOT),
                dino_commit=provenance["dinov2"],
                upstream_commit=provenance["AnomalyDINO"],
                weights_sha256=provenance["dinov2_weight_sha256"],
                torch=torch.__version__,
                opencv=cv2.__version__,
                numpy=np.__version__,
                cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(),
                system=platform.system(),
            )
            tmp_meta = meta_path.with_suffix(".tmp")
            tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            tmp_meta.replace(meta_path)
        verify_scores(rows, groups, cat, args.matched_calibration)
        print("Finished", cat, round(meta["elapsed_s"], 1), "s", flush=True)
    if not args.matched_calibration:
        summarize_primary(args.output, args.published_dir, protocol, proto_path)


if __name__ == "__main__":
    main()
