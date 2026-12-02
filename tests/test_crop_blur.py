from pathlib import Path

import pytest

from introcv.analyze_crop_blur_sizes import analyze, read_csv


def test_blur_calibration_and_size_counts_replay_from_released_scores(tmp_path):
    root = Path(__file__).resolve().parents[1]
    release = root / "results/crop_blur"
    analyze(root, release, tmp_path)

    control = read_csv(tmp_path / "matched_calibration_summary.csv")
    published = read_csv(release / "matched_calibration_summary.csv")
    for actual, archived in zip(control, published, strict=True):
        for field in ("scope", "model", "threshold_source", "fp", "fn"):
            assert actual[field] == archived[field]
        for field in ("fpr", "fnr"):
            assert float(actual[field]) == pytest.approx(float(archived[field]))

    # Pooled defect counts must also agree with the independent primary evaluation.
    sizes = read_csv(tmp_path / "size_recall.csv")
    for result in read_csv(release / "summary.csv"):
        if result["condition"] == "legacy_global_blur":
            continue
        scope = {"All 12": "all12", "Multiple instances": "multiple4"}[result["group"]]
        model = result["method"].removesuffix("_score")
        cohort = [r for r in sizes if r["scope"] == scope and r["model"] == model]
        detected = (
            "clean_detected" if result["condition"] == "clean" else "blur_detected"
        )
        assert sum(int(r["n_defects"]) - int(r[detected]) for r in cohort) == int(
            result["fn"]
        )
