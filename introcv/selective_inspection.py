"""Evaluate a prespecified review band using released clean VisA diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


FACTORS = (1.00, 1.05, 1.10, 1.20, 1.50)
METHODS = ("baseline", "crops")
DRAWS = 2000
SEED = 3407
ROOT = Path(__file__).resolve().parents[1]


def category_metrics(group, method, bad_weights, good_weights):
    label = group["label"].to_numpy()
    score = group[f"{method}_score"].to_numpy()
    threshold = group[f"{method}_threshold"].to_numpy()
    if len(np.unique(threshold)) != 1 or not np.isfinite(threshold).all() or min(threshold) <= 0:
        raise ValueError("Expected one finite, positive threshold per category")
    if not np.isfinite(score).all() or set(label) != {0, 1}:
        raise ValueError("Expected finite scores and both binary labels in each category")
    # The no-review setting must agree image by image with the published decisions.
    binary_reject = score > threshold
    outcome = np.where(label == 1, np.where(binary_reject, "TP", "FN"),
                       np.where(binary_reject, "FP", "TN"))
    if not np.array_equal(outcome, group[f"{method}_outcome"].to_numpy()):
        raise ValueError(f"Published {method} outcomes disagree with supplied score/threshold")

    factors = np.asarray(FACTORS)[None, :]
    accept = score[:, None] <= threshold[:, None] / factors
    reject = score[:, None] > threshold[:, None] * factors
    review = ~(accept | reject)
    bad = label == 1
    good = ~bad
    review_rate = review.mean(axis=0)
    missed = accept[bad].sum(axis=0)
    false_alarms = reject[good].sum(axis=0)
    decided = (~review).sum(axis=0)
    rates = pd.DataFrame({
        "factor": FACTORS,
        "test_images": len(group),
        "anomalous_images": int(bad.sum()),
        "normal_images": int(good.sum()),
        "review_count": review.sum(axis=0),
        "automatic_miss_count": missed,
        "automatic_false_alarm_count": false_alarms,
        "review_rate": review_rate,
        "coverage": 1 - review_rate,
        "automatic_miss_rate": missed / bad.sum(),
        "automatic_false_alarm_rate": false_alarms / good.sum(),
        "decided_error_rate": np.divide(missed + false_alarms, decided,
                                        out=np.full(len(FACTORS), np.nan), where=decided > 0),
        "random_review_expected_miss_rate": (missed[0] / bad.sum()) * (1 - review_rate),
    })

    n_factors = len(FACTORS)
    anomaly_draws = bad_weights @ np.column_stack([review[bad], accept[bad]]).astype(np.int64)
    good_reviews = good_weights @ review[good].astype(np.int64)
    reviews = (anomaly_draws[:, :n_factors] + good_reviews) / len(group)
    misses = anomaly_draws[:, n_factors:] / bad.sum()
    return rates, reviews, misses


def run(source, dest):
    frame = pd.read_csv(source)
    if set(frame["seed"]) != {0} or frame["id"].duplicated().any() or frame["id"].isna().any():
        raise ValueError("Expected one row per image from reference seed 0")
    if frame["category"].nunique() != 12 or len(frame) != 2162:
        raise ValueError("Expected the complete released 12-category clean diagnostic table")
    rng = np.random.default_rng(SEED)
    by_category = []
    draws = {metric: {method: [] for method in METHODS} for metric in ("review_rate", "automatic_miss_rate")}
    for category, group in frame.sort_values(["category", "id"]).groupby("category", sort=True):
        counts = group["label"].value_counts()
        # Shared image multiplicities keep both methods and every factor paired.
        if set(counts.index) != {0, 1} or counts.sum() != len(group):
            raise ValueError(f"Expected both binary labels in {category}")
        weights = {}
        for label in (1, 0):
            n = int(counts[label])
            weights[label] = rng.multinomial(n, np.full(n, 1.0 / n), size=DRAWS)
        for method in METHODS:
            rates, reviews, misses = category_metrics(group, method, weights[1], weights[0])
            rates.insert(0, "category", category)
            rates.insert(0, "method", method)
            by_category.append(rates)
            draws["review_rate"][method].append(reviews)
            draws["automatic_miss_rate"][method].append(misses)

    detail = pd.concat(by_category, ignore_index=True)
    grouped = detail.groupby(["method", "factor"], sort=True)
    rate_columns = ["review_rate", "coverage", "automatic_miss_rate", "automatic_false_alarm_rate",
                    "decided_error_rate", "random_review_expected_miss_rate"]
    summary = grouped[rate_columns].mean()
    count_columns = ["test_images", "anomalous_images", "normal_images", "review_count",
                     "automatic_miss_count", "automatic_false_alarm_count"]
    totals = grouped[count_columns].sum()
    summary = summary.join(totals)
    for col, out in [("automatic_miss_count", "original_misses_deferred_share"),
                     ("automatic_false_alarm_count", "original_false_alarms_deferred_share")]:
        base = totals[col].groupby(level="method").transform("first")
        summary[out] = (base - totals[col]) / base.replace(0, np.nan)
    paired = pd.DataFrame(index=pd.Index(FACTORS, name="factor"))
    for metric, by_method in draws.items():
        model_means = {}
        for method, samples in by_method.items():
            model_means[method] = np.mean(samples, axis=0)
            interval = np.quantile(model_means[method], [0.025, 0.975], axis=0)
            for suffix, values in zip(["_lo95", "_hi95"], interval):
                summary.loc[method, metric + suffix] = values
        paired[metric + "_delta"] = summary.loc["crops", metric] - summary.loc["baseline", metric]
        difference = model_means["crops"] - model_means["baseline"]
        interval = np.quantile(difference, [0.025, 0.975], axis=0)
        paired[[metric + "_delta_lo95", metric + "_delta_hi95"]] = interval.T

    dest.mkdir(exist_ok=True, parents=True)
    detail.to_csv(dest / "per_category.csv", index=False, float_format="%.9f", lineterminator="\n")
    summary.to_csv(dest / "summary.csv", float_format="%.9f", lineterminator="\n")
    paired.to_csv(dest / "paired_differences.csv", float_format="%.9f", lineterminator="\n")
    source_lf = source.read_bytes().replace(b"\r\n", b"\n")
    metadata = {
        "source_file": source.name, "sha256_lf_normalized": hashlib.sha256(source_lf).hexdigest(),
        "methods": {"baseline": "single-view AnomalyDINO", "crops": "matched five-view AnomalyDINO"},
        "shots": 8, "reference_seed": 0, "unperturbed_test_only": True,
        "band_factors": FACTORS, "prespecified_example_factor": 1.2,
        "bootstrap_draws": DRAWS, "bootstrap_rng_seed": SEED,
        "averaging": "Rates are unweighted means over categories. Counts and shares of each model's original errors deferred pool all images.",
        "bootstrap": "Resample images within category and label, preserving class counts and image pairing across both models and all factors. Intervals condition on the observed categories, class mix, and reference seed.",
    }
    (dest / "provenance.json").write_bytes((json.dumps(metadata, indent=2) + "\n").encode("utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/final_visuals/image_diagnostics.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "results/selective_inspection")
    args = parser.parse_args()
    run(args.input, args.out)
