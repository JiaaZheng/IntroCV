"""Regenerate the Final manuscript and its few-shot plot from published results.

Run from the repository root with python -m introcv.build_final_report. The
separate analysis and plotting modules create the underlying result files.
"""

import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


METRICS = ["image_auroc", "image_ap", "pixel_auroc", "pixel_ap", "aupro_030", "test_fpr", "test_fnr"]
BANK_CONFIGS = [
    ("baseline", "Global", "---", "96"),
    ("fixedbank", "Global", "Global", "96"),
    ("bankonly", "Expanded", "---", "480"),
    ("crops", "Global", "Expanded", "480"),
]


def pct(value):
    return f"{100 * value:.2f}"


def pm(row, metric):
    return pct(row[metric + "_mean"]) + r"$\pm$" + pct(row[metric + "_std"])


def unique_index(frame, columns):
    indexed = frame.set_index(columns)
    if not indexed.index.is_unique:
        raise ValueError(f"Duplicate result rows for {columns}")
    return indexed


def table(caption, label, headings, rows, wide=False):
    """Typeset the report's scaled tables in the existing CVPR layout."""
    opening = r"\begin{table*}[!t]" if wide else r"\par\medskip\noindent\begin{minipage}{\columnwidth}"
    closing = r"\end{table*}" if wide else r"\end{minipage}\par\medskip"
    caption_cmd = r"\caption" if wide else r"\captionof{table}"
    width = r"\textwidth" if wide else r"\columnwidth"
    columns = "l" + "r" * (len(headings) - 1)
    return "\n".join([
        opening,
        r"\centering\small\setlength{\tabcolsep}{4pt}",
        rf"{caption_cmd}{{{caption}}}\label{{{label}}}",
        rf"\resizebox{{{width}}}{{!}}{{\begin{{tabular}}{{{columns}}}\toprule",
        " & ".join(headings) + r" \\\midrule",
        *[" & ".join(row) + r" \\" for row in rows],
        r"\bottomrule\end{tabular}}", closing,
    ])


def main_table(original, crops):
    methods = [
        ("template", "Template + ECC", 8),
        ("autoencoder", "Compact autoencoder", 8),
        ("AnomalyCLIP", "AnomalyCLIP", 0),
        ("AnomalyDINO-last", "Global DINO", 8),
        ("AnomalyDINO-multi", "Multi-layer", 8),
        ("DINO-CLIP-scorefusion", "DINO--CLIP image fusion", 8),
    ]
    rows = []
    for method, label, shots in methods:
        row = original.loc[("all12", method, shots)]
        values = [pct(row[k + "_mean"]) if shots == 0 else pm(row, k) for k in METRICS]
        rows.append([f"{label} ({shots})", *values])
    rows.append(["Global + crops (8)", *[pm(crops, k) for k in METRICS]])
    return table(
        r"All twelve VisA categories. Percentages are category-macro mean $\pm$ SD over three reference selections, except fixed AnomalyCLIP. Parentheses count normal references; all methods additionally use 64 normal calibration images. Image fusion retains global DINO pixel maps.",
        "tab:main", ["Method (references)", "Image AUROC", "Image AP", "Pixel AUROC", "Pixel AP", "AUPRO", "FPR", "FNR"],
        rows, wide=True,
    )


def category_table(metrics, categories):
    data = metrics[metrics.scope.eq("all12") & metrics.method.isin(["baseline", "crops"])]
    data = unique_index(data, ["category", "method", "seed"])
    expected = pd.MultiIndex.from_product([categories, ["baseline", "crops"], range(3)])
    if len(data) != len(expected) or len(expected.difference(data.index)):
        raise ValueError("Table 2 requires both methods for every category and selection")
    means = data.groupby(level=["category", "method"])[["image_auroc", "test_fnr"]].mean()
    rows = []
    for category in categories:
        base = means.loc[(category, "baseline")]
        crop = means.loc[(category, "crops")]
        values = [base.image_auroc, crop.image_auroc, base.test_fnr, crop.test_fnr]
        rows.append([category.replace("_", r"\_"), *map(pct, values)])
    return table(
        "Per-category mean over three selections, in percent. G: global DINO. C: global + crops. Complete metrics and SDs are in the CSV.",
        "tab:categories", ["Category", "G AUROC", "C AUROC", "G FNR", "C FNR"], rows,
    )


def bank_control_table(all12):
    rows = []
    for method, global_bank, crop_bank, mib in BANK_CONFIGS:
        row = all12.loc[method]
        rows.append([global_bank, crop_bank, mib, pct(row.image_auroc_mean), pct(row.test_fpr_mean), pct(row.test_fnr_mean)])
    return table(
        "Banks queried by each branch. Every setting includes a global query. A dash omits the crop branch. Each setting uses the same 64 normals to calibrate its merged score. MiB describes the largest bank in the setting.",
        "tab:cropablation", ["Global query", "Crop queries", "MiB", "AUROC", "FPR", "FNR"], rows,
    )


def memory_table(efficiency, original):
    """Timing comes from isolated searches, accuracy from the clean 8-shot runs."""
    means = efficiency.groupby("variant")[["bank_mb", "search_ms_mean"]].mean()
    rows = []
    for method, label, key in [
        ("AnomalyDINO-last", "Full", "full"),
        ("AnomalyDINO-random25", r"Random 25\%", "random25"),
        ("AnomalyDINO-coreset", "Coverage 2048", "coreset"),
    ]:
        run = original.loc[("all12", method, 8)]
        cost = means.loc[key]
        rows.append([label, f"{cost.bank_mb:.0f}", f"{cost.search_ms_mean:.2f}",
                     pct(run.image_auroc_mean), pct(run.pixel_ap_mean)])
    return table("Bank size and cached search time, averaged across twelve categories. Timings exclude encoding and masking.",
                 "tab:memory", ["Bank", "MiB", "Search ms", "AUROC", "Pixel AP"], rows)


def resource_table(runs, crops):
    clean = runs[runs.corruption.eq("clean") & runs.shot.isin([0, 8])]
    rows = []

    def add(label, times, peaks=None):
        if times.isna().any() or times.empty or (peaks is not None and peaks.isna().any()):
            raise ValueError(f"Incomplete resource measurements for {label}")
        rows.append([label, f"{times.mean():.2f}", "---" if peaks is None else f"{peaks.max():.1f}"])

    for method, label in [("template", "Template + ECC"), ("autoencoder", "Autoencoder"),
                          ("AnomalyCLIP", "AnomalyCLIP")]:
        data = clean[clean.method.eq(method)]
        add(label, data.inference_ms_per_image, data.peak_gpu_mb)
    for method, label in [("AnomalyDINO-last", "Global search + mask"),
                          ("AnomalyDINO-multi", "Multi-layer search + mask")]:
        data = clean[clean.method.eq(method)]
        if method == "AnomalyDINO-last":
            add("DINO feature extraction", data.feature_ms_per_image, data.peak_gpu_mb_feature)
        add(label, data.scoring_ms_per_image + data.masking_ms_per_image, data.peak_gpu_mb_scoring)
    add("Four crop encodings", crops.crop_feature_ms_per_image)
    add("Crop searches + merge", crops.crop_scoring_and_merge_ms_per_image, crops.peak_gpu_mb)
    return table(
        "Clean test runs on RTX 4090 GPUs. Time is the mean per image across category runs. "
        "Peak is the largest recorded PyTorch CUDA allocation across runs for the indicated stage. "
        "The dash marks an unrecorded peak.",
        "tab:resources", ["Method or stage", "ms/image", "Peak MiB"], rows,
    )


def paired_runtime_finding(root):
    profile = unique_index(pd.read_csv(root / "results/inspection_runtime/summary.csv"), ["method"])
    global_view, five_views = profile.loc["global"], profile.loc["five_view"]
    return (
        f"On an RTX 4060 Laptop GPU, we timed both detectors on the same {int(global_view.images)} cashew images "
        f"({int(global_view.repeats)} warmed passes, one image at a time). From file decoding to the image score "
        f"and final pixel map, the global detector averaged {global_view.total_ms:.1f} ms and five views "
        f"averaged {five_views.total_ms:.1f} ms. Peak allocated GPU memory, including the encoder and resident "
        f"banks, was {global_view.peak_allocated_mib:.1f} and {five_views.peak_allocated_mib:.1f} MiB, respectively. "
        "These timings exclude reference setup, calibration and the user interface."
    )


def calibration_table(draws):
    means = draws.groupby(["calibration_n", "repeat"])[["test_fpr", "test_fnr"]].mean()
    estimates = means.groupby(level="calibration_n").agg(["mean", "std"])
    rows = []
    for n in (8, 16, 32, 64):
        row = estimates.loc[n]
        vals = [pct(row[k, "mean"]) + r"$\pm$" + pct(row[k, "std"]) for k in ["test_fpr", "test_fnr"]]
        rows.append([str(n), *vals])
    return table(
        r"Normal calibration subsets: 200 draws within the existing 64-image pool. Values are test category-macro rates (percent), mean $\pm$ calibration-draw SD, not new-population uncertainty. Test AUROC is fixed at 92.72\%.",
        "tab:calbudget", ["Calibration images", "FPR", "FNR"], rows,
    )


def five_view_blur_study(root):
    source = root / "results/crop_blur"
    primary = unique_index(pd.read_csv(source / "summary.csv"), ["group", "method", "condition"])
    control = unique_index(pd.read_csv(source / "matched_calibration_summary.csv"),
                           ["scope", "model", "threshold_source"])
    rows = []
    for label, method, model in [("Global", "global_score", "global"),
                                 ("Five views", "five_view_score", "five_view")]:
        clean = primary.loc[("All 12", method, "clean")]
        blur = primary.loc[("All 12", method, "native_blur")]
        matched = control.loc[("all12", model, "native_blur")]
        if clean.categories != 12 or blur.categories != 12 or clean.n_test != 2162 or blur.n_test != 2162:
            raise ValueError("Blur comparison requires all 2,162 test images in all twelve categories")
        for input_name, calibration, rank, error in [
            ("Clean", "Clean", clean, clean), ("Blur", "Clean", blur, blur),
            ("Blur", "Blur", blur, matched),
        ]:
            rows.append([label, input_name, calibration, pct(rank.image_auroc), pct(error.fpr), pct(error.fnr)])
    grid = table(
        "Image-level performance at one blur severity. Test and calibration columns give the "
        "image condition. Percentages weight the twelve categories equally.",
        "tab:nativeblur", ["Detector", "Test", "Calibration", "AUROC", "FPR", "FNR"], rows,
    )
    global_blur = primary.loc[("All 12", "global_score", "native_blur")]
    crop_blur = primary.loc[("All 12", "five_view_score", "native_blur")]
    global_clean = primary.loc[("All 12", "global_score", "clean")]
    crop_clean = primary.loc[("All 12", "five_view_score", "clean")]
    matched = control.loc[("all12", "five_view", "native_blur")]
    sizes = unique_index(pd.read_csv(source / "size_recall.csv"), ["scope", "model", "size_bin"])
    tiny = sizes.loc[("all12", "five_view", "Tiny <=0.1%")]
    parity = pd.read_csv(source / "parity.csv")
    clean_replay = parity.loc[parity.condition.eq("clean")]
    decisions = int(clean_replay.n.sum())
    mismatches = int(clean_replay.different_decisions.sum())
    finding = (
        r"Blur reverses the five-view AUROC advantage (Table~\ref{tab:nativeblur}). Crops lead by "
        f"{pct(crop_clean.image_auroc - global_clean.image_auroc)} percentage points on clean images "
        f"and trail by {pct(global_blur.image_auroc - crop_blur.image_auroc)} under blur. "
        f"With the clean cutoff, five-view recall rises from {pct(tiny.clean_recall)}\\% "
        f"to {pct(tiny.blur_recall)}\\% on the {int(tiny.n_defects)} smallest defects "
        f"($\\leq$0.1\\% area), while FPR rises from {pct(crop_clean.fpr)}\\% to {pct(crop_blur.fpr)}\\%. "
        "Recalibrating on blurred normals changes "
        f"false alarms from {int(crop_blur.fp)} to {int(matched.fp)} among 962 normals and "
        f"missed defects from {int(crop_blur.fn)} to {int(matched.fn)} among 1,200 defects. "
        "This calibration requires normals representative of the blur. "
        "The clean rerun reproduces "
        f"{decisions - mismatches:,} of {decisions:,} archived image decisions across both detectors."
    )
    return grid + "\n\n" + finding


def domain_results(stress):
    if len(stress) != 9 or not stress.seeds.eq(3).all():
        raise ValueError("The domain study requires three conditions and three selections in every domain")
    domains = unique_index(stress, ["domain", "condition"])
    clean = domains.xs("clean", level="condition")
    blur = domains.xs("blur", level="condition")
    worst = (blur.test_fpr_mean - clean.test_fpr_mean).idxmax()
    shift_finding = (
        f"Under blur, the largest false-alarm increase occurs in {worst.lower()}: "
        f"FPR changes from {pct(clean.loc[worst, 'test_fpr_mean'])}\\% to {pct(blur.loc[worst, 'test_fpr_mean'])}\\%, "
        f"while image AUROC changes from {pct(clean.loc[worst, 'image_auroc_mean'])}\\% to {pct(blur.loc[worst, 'image_auroc_mean'])}\\%."
    )
    return shift_finding


def pooling_finding(root):
    results = root / "results/instance_pooling"
    summary = unique_index(pd.read_csv(results / "summary.csv"), ["method"])
    coverage = unique_index(pd.read_csv(results / "component_coverage.csv"), ["category", "split"]).sort_index()
    audit = unique_index(pd.read_csv(results / "baseline_audit.csv"), ["category", "seed"]).sort_index()
    test = coverage.xs("test", level="split")
    calibration = coverage.xs("calibration", level="split")
    seed_zero = audit.xs(0, level="seed")
    if not (test.index.equals(calibration.index) and test.index.equals(seed_zero.index)
            and test.images.equals(seed_zero.seed0_decisions_compared)):
        raise ValueError("Pooling coverage and seed-zero audit must cover the same test set")
    capsule = test.loc["capsules"]
    component = summary.loc["component_tail"]
    n_test = int(test.images.sum())
    n_calibration = int(calibration.images.sum())
    n_decisions = n_test * int(component.reference_selections)
    n_matching = n_test - int(seed_zero.seed0_decisions_different.sum())
    rows = []
    for key, label in [("global_top11", "Global top-11"), ("local_2x2", r"Local $2\times2$"),
                       ("component_tail", "Component tail")]:
        row = summary.loc[key]
        if row.categories != 4 or row.reference_selections != 3:
            raise ValueError("Pooling comparison requires four categories and three selections")
        rows.append([label, *[pct(row[metric + "_mean"]) for metric in ["auroc", "ap", "fpr", "fnr"]]])
    grid = table("Regenerated global DINO on the four multiple-instance categories. "
                 "Each readout uses the same patch scores and its own normal calibration. "
                 "Entries are category-macro means across three reference selections, in percent.",
                 "tab:pooling", ["Image readout", "AUROC", "AP", "FPR", "FNR"], rows)
    return "\n\n".join([
        f"We recomputed the global branch on {n_test:,} test images and {n_calibration:,} held-out normal calibration images "
        r"from four categories, using each of the three original eight-reference selections. "
        r"Two alternatives to the global top-11 mean were fixed for a capsules pilot and retained "
        r"when extending the study. The first takes the largest mean in any $2\times2$ patch window. "
        r"The second takes the largest top-1\% mean across four-connected foreground components of "
        r"at least four patches (ceil rounding, global fallback). Each readout has its own normal-only cutoff.",
        grid,
        r"Local windows reduced false alarms but increased misses (Table~\ref{tab:pooling}). "
        f"Component pooling recovered {int(component.repaired_fn_image_seed_decisions)} previous misses and "
        f"introduced {int(component.new_fn_image_seed_decisions)} across the {n_decisions:,} image--selection decisions. "
        f"Only {int(capsule.multiple_components)} of {int(capsule.images)} capsule test images "
        r"had two or more retained foreground components. "
        r"Foreground connectivity is therefore a weak proxy for individual capsules in this pipeline. "
        f"All paired comparisons use the same regenerated baseline, which matches {n_matching:,} of {n_test:,} released "
        r"binary decisions for selection zero.",
    ])


def review_finding(review):
    example = unique_index(review, ["method", "factor"]).loc[("crops", 1.2)]
    original = review[(review.method == "crops") & (review.factor == 1)].iloc[0]
    return (
        f"At the prespecified factor $f=1.20$, the five-view detector routes {int(example.review_count)} "
        f"images to review ({pct(example.review_rate)}\\% category-macro). Automatically accepted defects "
        f"fall from {int(original.automatic_miss_count)} to {int(example.automatic_miss_count)} of "
        f"{int(example.anomalous_images):,}. The remaining automatic miss rate is "
        f"{pct(example.automatic_miss_rate)}\\% (95\\% stratified image-bootstrap interval "
        f"{pct(example.automatic_miss_rate_lo95)}--{pct(example.automatic_miss_rate_hi95)}\\%). "
        f"Uniform random deferral at the same within-category workload gives an expected "
        f"{pct(example.random_review_expected_miss_rate)}\\% automatic miss rate. "
        r"Figure~\ref{fig:review} gives all five operating points for both detectors. "
        "Review outcomes and production prevalence were unobserved."
    )


def plot_selective_review(review, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(3.35, 2.15))
        for method, label, color, marker in [
            ("baseline", "Global", "#335C89", "s"),
            ("crops", "Five views", "#A05020", "o"),
        ]:
            data = review[review.method == method].sort_values("factor")
            x = 100 * data.review_rate
            ax.plot(x, 100 * data.automatic_miss_rate, marker=marker, color=color,
                    lw=1.6, ms=3.4, label=label + ", band")
            ax.plot(x, 100 * data.random_review_expected_miss_rate, "--", color=color,
                    lw=1.1, label=label + ", random")
        ax.set(xlabel="Test items sent to review (%)", ylabel="Automatic miss rate (%)",
               xlim=(-1.5, 75), ylim=(-1.5, 36), xticks=[0, 20, 40, 60])
        ax.grid(axis="y", alpha=.20)
        ax.legend(frameon=False, fontsize=6.4, handlelength=1.8, loc="upper right")
        fig.tight_layout(pad=.55)
        fig.savefig(destination, metadata={"CreationDate": None})
        plt.close(fig)


def render_manuscript(root, original):
    source = root / "results/final_visuals"
    domains = root / "results/domain_robustness"
    templates = root / "report/templates"
    suite = json.loads((root / "results/completion_audit.json").read_text(encoding="utf-8"))
    if not suite["all_checks_passed"] or suite["verified_runs"] != 456:
        raise ValueError("The original experiment suite must pass its 456-configuration audit")
    audit = json.loads((root / "configs/data_audit.json").read_text(encoding="utf-8"))["categories"]
    categories = [row["category"] for row in audit]
    test_count = sum(row["test_normal"] + row["test_anomaly"] for row in audit)

    original = unique_index(original, ["scope", "method", "shot"])
    final = unique_index(pd.read_csv(source / "method_summary.csv"), ["scope", "method"])
    all12 = final.loc["all12"]
    crop = all12.loc["crops"]
    domain_finding = domain_results(pd.read_csv(domains / "summary.csv"))
    sizes = pd.read_csv(source / "size_summary.csv").groupby(["method", "size_bin"]).recall.mean()
    pairs = pd.read_csv(source / "paired_transitions.csv")
    change_columns = ["rescued_FN", "new_FN", "removed_FP", "new_FP"]
    changes = pairs[pairs.method.eq("crops")].groupby("seed")[change_columns].sum().mean()
    runtime = unique_index(pd.read_csv(source / "crop_runtime.csv"), ["category", "seed"])
    expected = pd.MultiIndex.from_product([categories, range(3)])
    if len(runtime) != len(expected) or len(expected.difference(runtime.index)):
        raise ValueError("Crop runtime requires one measurement per category and reference selection")
    values = {
        "TESTCOUNT": str(test_count),
        "MAIN_TABLE": main_table(original, crop),
        "CATEGORY_TABLE": category_table(pd.read_csv(source / "method_metrics.csv"), categories),
        "MEMORY_TABLE": memory_table(pd.read_json(root / "results/isolated_efficiency.json"), original),
        "RESOURCE_TABLE": resource_table(pd.read_csv(root / "results/all_runs.csv"), runtime),
        "PAIRED_RUNTIME": paired_runtime_finding(root),
        "CROP_ABLATION_TABLE": bank_control_table(all12),
        "CALIBRATION_TABLE": calibration_table(pd.read_csv(source / "calibration_draws.csv")),
        "DOMAIN_FINDING": domain_finding,
        "FIVE_VIEW_BLUR_STUDY": five_view_blur_study(root),
        "REVIEW_STUDY": review_finding(pd.read_csv(root / "results/selective_inspection/summary.csv")),
        "POOLING_STUDY": pooling_finding(root),
        "CROP_AUROC": pct(crop.image_auroc_mean), "CROP_PIXEL_AP": pct(crop.pixel_ap_mean),
        "CROP_FNR": pct(crop.test_fnr_mean), "CROP_FPR": pct(crop.test_fpr_mean),
        "CROP_SIX_AUROC": pct(final.loc[("mandatory6", "crops"), "image_auroc_mean"]),
        "TINY_BASE": pct(sizes["baseline", "Tiny <=0.1%"]), "TINY_CROP": pct(sizes["crops", "Tiny <=0.1%"]),
        "SMALL_BASE": pct(sizes["baseline", "Small 0.1-0.5%"]), "SMALL_CROP": pct(sizes["crops", "Small 0.1-0.5%"]),
        "LARGE_BASE": pct(sizes["baseline", "Large >2%"]), "LARGE_CROP": pct(sizes["crops", "Large >2%"]),
        "RESCUED": f"{changes.rescued_FN:.1f}", "NEW_MISSES": f"{changes.new_FN:.1f}",
        "REMOVED_FP": f"{changes.removed_FP:.1f}", "NEW_FP": f"{changes.new_FP:.1f}",
    }
    body = "\n".join((templates / name).read_text(encoding="utf-8") for name in ["final_body.tex", "final_results.tex"])
    for key, value in values.items():
        body = body.replace(f"@@{key}@@", value)
    if "@@" in body:
        raise ValueError("A Final report template still contains an unresolved result")
    return (templates / "final_header.tex").read_text(encoding="utf-8") + body + "\n\\end{document}\n"


def plot_reference_counts(summary, destination):
    """Figure 3 shows macro averages and reference-selection SDs for 1/2/4/8 shots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {"font.family": "DejaVu Sans", "font.size": 8,
             "axes.spines.top": False, "axes.spines.right": False}
    panels = [("image_auroc", "Image AUROC"), ("pixel_ap", "Pixel AP"), ("aupro_030", "AUPRO")]
    with plt.rc_context(style):
        figure, axes = plt.subplots(1, 3, figsize=(7.0, 1.85))
        for scope, color, label in [("mandatory6", "#53759A", "Required six"), ("all12", "#006A69", "All twelve")]:
            data = summary[summary.scope.eq(scope) & summary.method.eq("AnomalyDINO-last")].sort_values("shot")
            for ax, (metric, title) in zip(axes, panels):
                ax.errorbar(data.shot, data[metric + "_mean"] * 100, yerr=data[metric + "_std"] * 100,
                            marker="s" if scope == "mandatory6" else "o", ms=3.4, capsize=2,
                            linestyle="--" if scope == "mandatory6" else "-", color=color, label=label)
                ax.set(title=title, xlabel="References", ylabel="%", xticks=[1, 2, 4, 8])
                ax.grid(axis="y", alpha=.15)
        axes[0].legend(fontsize=7, frameon=False)
        figure.tight_layout(pad=.4)
        figure.savefig(destination, metadata={"CreationDate": None})
        plt.close(figure)


def main():
    root = Path(os.environ.get("CV_ROOT", Path(__file__).resolve().parents[1])).expanduser().resolve()
    report = root / "report"
    results = root / "results"
    summary = pd.read_csv(results / "summary.csv")
    manuscript = render_manuscript(root, summary)
    figures = report / "figures"
    figures.mkdir(exist_ok=True)
    sources = {
        "report_success_failure.png": results / "final_visuals/figures/report_success_failure.png",
        "report_crop_pair.png": results / "final_visuals/figures/report_crop_pair.png",
    }
    with TemporaryDirectory(dir=report) as working:
        temp = Path(working)
        for filename, source in sources.items():
            shutil.copyfile(source, temp / filename)
        plot_reference_counts(summary, temp / "report_fewshot.pdf")
        plot_selective_review(pd.read_csv(results / "selective_inspection/summary.csv"), temp / "selective_review.pdf")
        (temp / "main.tex").write_text(manuscript, encoding="utf-8")
        for filename in [*sources, "report_fewshot.pdf", "selective_review.pdf"]:
            (temp / filename).replace(figures / filename)
        (temp / "main.tex").replace(report / "main.tex")
    print("Final report sources ready:", report / "main.tex")


if __name__ == "__main__":
    main()
