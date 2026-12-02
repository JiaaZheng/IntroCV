"""Evaluate paired defect-size recall and known-shift normal calibration for the VisA blur study."""

import argparse
import csv
import hashlib
import json
import math
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

CATEGORIES = (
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
)
MULTIPLE = {"candle", "capsules", "macaroni1", "macaroni2"}
BINS = ("Tiny <=0.1%", "Small 0.1-0.5%", "Medium 0.5-2%", "Large >2%")
METHODS = {"global": "global_score", "five_view": "five_view_score"}
CONDITIONS = ("clean", "native_blur")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def view_scores(row):
    scores = {model: float(row[column]) for model, column in METHODS.items()}
    views = [scores["global"], *[float(row[f"tile{v}"]) for v in range(4)]]
    if not all(map(math.isfinite, [*scores.values(), *views])) or not math.isclose(
        max(views), scores["five_view"], abs_tol=1e-7, rel_tol=0
    ):
        raise ValueError(f"Invalid five-view maximum for {row['id']}")
    return scores


def thresholds_for(calibration):
    # The original protocol rejects only strict exceedances of sorted score 62 of 64.
    if len(calibration) != 64:
        raise ValueError("Expected 64 normal calibration scores per model and category")
    return {
        model: sorted(row[model] for row in calibration.values())[61]
        for model in METHODS
    }


def calibration_control(scores_dir, category, expected, groups, clean_thresholds):
    scores_path = scores_dir / f"{category}_blur_calibration.csv"
    matched_run = json.loads(
        (scores_dir / f"{category}_blur_calibration_run.json").read_text(
            encoding="utf-8"
        )
    )
    primary_run = json.loads(
        (scores_dir / f"{category}_run.json").read_text(encoding="utf-8")
    )
    if (
        hashlib.sha256(scores_path.read_bytes()).hexdigest()
        != matched_run["scores_sha256"]
    ):
        raise ValueError(
            f"{category}: condition-matched calibration scores failed checksum"
        )
    for field in (
        "category",
        "reference_ids",
        "protocol_sha256",
        "dino_commit",
        "upstream_commit",
        "weights_sha256",
    ):
        if matched_run[field] != primary_run[field]:
            raise ValueError(
                f"{category}: calibration and test runs disagree on {field}"
            )
    adapted = {}
    for row in read_csv(scores_path):
        uid = row["id"]
        if (
            row["category"] != category
            or int(row["seed"]) != 0
            or int(row["label"]) != 0
            or row["condition"] != "native_blur"
            or row["split"] != "calibration"
            or uid in adapted
            or uid not in expected["calibration"]
        ):
            raise ValueError(f"Invalid condition-matched calibration record for {uid}")
        adapted[uid] = view_scores(row)
    if set(adapted) != set(expected["calibration"]):
        raise ValueError(
            f"{category}: condition-matched calibration IDs differ from clean"
        )
    matched_thresholds = thresholds_for(adapted)
    rows = []
    labels = expected["test"]
    n_defects = sum(labels.values())
    n_normal = len(labels) - n_defects
    for model in METHODS:
        for source, cutoffs in [
            ("clean", clean_thresholds),
            ("native_blur", matched_thresholds),
        ]:
            cutoff = cutoffs[model]
            fp = fn = 0
            for uid, scores in groups["test", "native_blur"].items():
                decision = scores[model] > cutoff
                fp += labels[uid] == 0 and decision
                fn += labels[uid] == 1 and not decision
            rows.append(
                dict(
                    category=category,
                    model=model,
                    threshold_source=source,
                    cutoff=cutoff,
                    n_normal=n_normal,
                    n_defects=n_defects,
                    fpr=fp / n_normal,
                    fnr=fn / n_defects,
                    fp=fp,
                    fn=fn,
                )
            )
    return rows


def category_decisions(root, scores_dir, category, diagnostics, sizes_only):
    manifest = json.loads(
        (root / "configs/manifests" / f"{category}.json").read_text(encoding="utf-8")
    )
    expected = {
        split: {s["id"]: int(s["label"]) for s in manifest[split]}
        for split in ("test", "calibration")
    }
    if (
        set(expected["test"]) & set(expected["calibration"])
        or len(expected["calibration"]) != 64
    ):
        raise ValueError(
            f"{category}: expected separate test IDs and 64 calibration IDs"
        )
    if set(expected["calibration"].values()) != {0} or set(expected["test"]) != set(
        diagnostics
    ):
        raise ValueError(
            f"{category}: verify the calibration labels and release test IDs"
        )
    groups = defaultdict(dict)
    for row in read_csv(scores_dir / f"{category}_scores.csv"):
        if row["condition"] not in CONDITIONS:
            continue  # The historical after-resize control has no five-view counterpart.
        split, condition, uid = row["split"], row["condition"], row["id"]
        if row["category"] != category or int(row["seed"]) != 0:
            raise ValueError(f"Unexpected category or reference selection for {uid}")
        if uid in groups[split, condition] or int(row["label"]) != expected[split][uid]:
            raise ValueError(f"Duplicate or inconsistent record for {uid}")
        groups[split, condition][uid] = view_scores(row)
    if set(groups) != {
        ("calibration", "clean"),
        ("test", "clean"),
        ("test", "native_blur"),
    }:
        raise ValueError(f"{category}: unexpected split or condition coverage")
    for (split, condition), by_id in groups.items():
        if set(by_id) != set(expected[split]):
            raise ValueError(f"{category}: incomplete {split} {condition} coverage")

    thresholds = thresholds_for(groups["calibration", "clean"])
    observations = []
    for uid, label in expected["test"].items():
        diag = diagnostics[uid]
        if label != int(diag["label"]):
            raise ValueError(f"Released diagnostic label mismatch for {uid}")
        if not label:
            continue
        area = float(diag["area_fraction"])
        size = BINS[bisect_left((0.001, 0.005, 0.02), area)]
        if not 0 < area <= 1 or diag["size_bin"] != size:
            raise ValueError(f"Released area and bin disagree for {uid}")
        decisions = {
            (condition, model): groups["test", condition][uid][model] > threshold
            for model, threshold in thresholds.items()
            for condition in CONDITIONS
        }
        observations.append((category, size, decisions))
    image_changes = []
    for model, cutoff in thresholds.items():
        row = dict(
            category=category,
            model=model,
            n_test=len(expected["test"]),
            resolved_fp=0,
            new_fp=0,
            resolved_fn=0,
            new_fn=0,
        )
        for uid, label in expected["test"].items():
            was_wrong = (groups["test", "clean"][uid][model] > cutoff) != bool(label)
            now_wrong = (groups["test", "native_blur"][uid][model] > cutoff) != bool(
                label
            )
            outcome = "fn" if label else "fp"
            row["resolved_" + outcome] += was_wrong and not now_wrong
            row["new_" + outcome] += now_wrong and not was_wrong
        image_changes.append(row)
    controls = (
        []
        if sizes_only
        else calibration_control(scores_dir, category, expected, groups, thresholds)
    )
    return observations, controls, image_changes


def paired_counts(before, after):
    recovered = sum(not a and b for a, b in zip(before, after))
    introduced = sum(a and not b for a, b in zip(before, after))
    return recovered, introduced


def analyze(root, scores_dir, dest, sizes_only=False):
    diagnostic_rows = read_csv(root / "results/final_visuals/image_diagnostics.csv")
    diagnostics = defaultdict(dict)
    for row in diagnostic_rows:
        category, uid = row["category"], row["id"]
        if uid in diagnostics[category] or int(row["seed"]) != 0:
            raise ValueError(f"Repeated ID or unexpected reference seed: {uid}")
        diagnostics[category][uid] = row
    if set(diagnostics) != set(CATEGORIES):
        raise ValueError("Incomplete released diagnostics")
    observations, controls, changes = [], [], []
    for category in CATEGORIES:
        size_data, calibration_data, image_changes = category_decisions(
            root, scores_dir, category, diagnostics[category], sizes_only
        )
        observations.extend(size_data)
        controls.extend(calibration_data)
        changes.extend(image_changes)

    recall_rows, transition_rows = [], []
    for scope, categories in [("all12", CATEGORIES), ("multiple4", MULTIPLE)]:
        for size in BINS:
            cohort = [p for c, b, p in observations if c in categories and b == size]
            n = len(cohort)
            for model in METHODS:
                clean = [p["clean", model] for p in cohort]
                blur = [p["native_blur", model] for p in cohort]
                recovered, newly_missed = paired_counts(clean, blur)
                recall_rows.append(
                    dict(
                        scope=scope,
                        size_bin=size,
                        model=model,
                        n_defects=n,
                        clean_detected=sum(clean),
                        blur_detected=sum(blur),
                        clean_recall=sum(clean) / n if n else None,
                        blur_recall=sum(blur) / n if n else None,
                        recovered_under_blur=recovered,
                        missed_under_blur=newly_missed,
                    )
                )
            for condition in CONDITIONS:
                global_pred = [p[condition, "global"] for p in cohort]
                five_view_pred = [p[condition, "five_view"] for p in cohort]
                recovered, newly_missed = paired_counts(global_pred, five_view_pred)
                transition_rows.append(
                    dict(
                        scope=scope,
                        size_bin=size,
                        condition=condition,
                        n_defects=n,
                        global_detected=sum(global_pred),
                        five_view_detected=sum(five_view_pred),
                        recovered_by_five_view=recovered,
                        missed_by_five_view=newly_missed,
                    )
                )
    dest.mkdir(parents=True, exist_ok=True)
    write_csv(dest / "size_recall.csv", recall_rows)
    write_csv(dest / "size_model_transitions.csv", transition_rows)
    write_csv(dest / "blur_decision_changes.csv", changes)
    if controls:
        control_summary = []
        for scope, categories in [("all12", CATEGORIES), ("multiple4", MULTIPLE)]:
            for model in METHODS:
                for source in CONDITIONS:
                    cohort = [
                        r
                        for r in controls
                        if r["category"] in categories
                        and r["model"] == model
                        and r["threshold_source"] == source
                    ]
                    control_summary.append(
                        dict(
                            scope=scope,
                            model=model,
                            threshold_source=source,
                            fpr=sum(r["fpr"] for r in cohort) / len(cohort),
                            fnr=sum(r["fnr"] for r in cohort) / len(cohort),
                            fp=sum(r["fp"] for r in cohort),
                            fn=sum(r["fn"] for r in cohort),
                        )
                    )
        write_csv(dest / "matched_calibration_by_category.csv", controls)
        write_csv(dest / "matched_calibration_summary.csv", control_summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument(
        "--scores-dir", type=Path, help="Directory of <category>_scores.csv"
    )
    parser.add_argument("--out", type=Path, help="Directory for derived tables")
    parser.add_argument(
        "--sizes-only",
        action="store_true",
        help="Run the fixed-threshold size analysis only",
    )
    args = parser.parse_args()
    source = args.scores_dir or args.root / "results/crop_blur"
    analyze(args.root, source, args.out or source, args.sizes_only)
