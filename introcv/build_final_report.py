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


METRICS = ["image_auroc", "image_ap", "pixel_auroc", "pixel_ap", "aupro_030", "test_fnr"]
BANK_CONFIGS = [
    ("baseline", "Global / original bank", "96"),
    ("fixedbank", "Crops / original bank", "96"),
    ("bankonly", "Global / expanded bank", "480"),
    ("crops", "Crops / expanded bank", "480"),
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
    env = "table*" if wide else "table"
    width = r"\textwidth" if wide else r"\columnwidth"
    columns = "l" + "r" * (len(headings) - 1)
    return "\n".join([
        rf"\begin{{{env}}}[t]",
        r"\centering\small\setlength{\tabcolsep}{4pt}",
        rf"\caption{{{caption}}}\label{{{label}}}",
        rf"\resizebox{{{width}}}{{!}}{{\begin{{tabular}}{{{columns}}}\toprule",
        " & ".join(headings) + r" \\\midrule",
        *[" & ".join(row) + r" \\" for row in rows],
        rf"\bottomrule\end{{tabular}}}}\end{{{env}}}",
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
        "tab:main", ["Method (references)", "Image AUROC", "Image AP", "Pixel AUROC", "Pixel AP", "AUPRO", "FNR"],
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
    for method, label, mib in BANK_CONFIGS:
        row = all12.loc[method]
        rows.append([label, mib, pct(row.image_auroc_mean), pct(row.test_fpr_mean), pct(row.test_fnr_mean)])
    return table(
        "Crop/bank controls on all twelve categories, eight references and three selections. Each configuration recalibrates its final image score using the same 64 normal images. Rates are percentages.",
        "tab:cropablation", ["Queries / normal bank", "MiB", "AUROC", "FPR", "FNR"], rows,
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
    return "\n".join([
        r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{4pt}",
        r"\caption{Bank size and isolated cached-feature search, averaged over twelve categories. Timing excludes feature extraction and masking. Accuracy averages three reference selections.}\label{tab:memory}",
        r"\begin{tabular}{lrrrr}\toprule Bank & MiB & Search ms & AUROC & Pixel AP \\\midrule",
        *[" & ".join(row) + r" \\" for row in rows],
    ]) + r"\bottomrule\end{tabular}\end{table}"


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


def domain_results(stress, clean_methods):
    if len(stress) != 9 or not stress.seeds.eq(3).all():
        raise ValueError("The domain study requires three conditions and three selections in every domain")
    domains = unique_index(stress, ["domain", "condition"])
    rows = []
    for domain, short in [("Single objects", "Single"), ("Multiple instances", "Multiple"), ("PCBs", "PCB")]:
        for condition in ["clean", "dark", "blur"]:
            row = domains.loc[(domain, condition)]
            rows.append([short, condition, pct(row.image_auroc_mean), pct(row.test_fpr_mean), pct(row.test_fnr_mean)])
    grid = table(
        "Object-domain stress test for global DINO: all twelve categories, four per group, three reference selections. Clean normal thresholds remain fixed. Category-macro means, percent; SDs are in the CSV.",
        "tab:domains", ["Domain", "Condition", "AUROC", "FPR", "FNR"], rows,
    )
    clean = domains.xs("clean", level="condition")
    blur = domains.xs("blur", level="condition")
    worst = (blur.test_fpr_mean - clean.test_fpr_mean).idxmax()
    shift_finding = (
        f"Under blur, the largest false-alarm increase occurs in {worst.lower()}: "
        f"FPR changes from {pct(clean.loc[worst, 'test_fpr_mean'])}\\% to {pct(blur.loc[worst, 'test_fpr_mean'])}\\%, "
        f"while image AUROC changes from {pct(clean.loc[worst, 'image_auroc_mean'])}\\% to {pct(blur.loc[worst, 'image_auroc_mean'])}\\%."
    )
    multiple = clean_methods[clean_methods.domain.eq("Multiple instances")].groupby("method").test_fnr.mean()
    crop_finding = (
        f"On clean multiple-instance categories, mean FNR is {pct(multiple['baseline'])}\\% for global DINO and "
        f"{pct(multiple['crops'])}\\% for crops. The overall crop gain therefore does not imply a uniform improvement across domains."
    )
    return grid, shift_finding, crop_finding


def render_manuscript(root, original):
    source = root / "results/final_visuals"
    domains = root / "results/domain_robustness"
    templates = root / "report/templates"
    suite = json.loads((root / "results/completion_audit.json").read_text())
    if not suite["all_checks_passed"] or suite["verified_runs"] != 456:
        raise ValueError("The original experiment suite must pass its 456-configuration audit")
    audit = json.loads((root / "configs/data_audit.json").read_text())["categories"]
    categories = [row["category"] for row in audit]
    test_count = sum(row["test_normal"] + row["test_anomaly"] for row in audit)

    original = unique_index(original, ["scope", "method", "shot"])
    final = unique_index(pd.read_csv(source / "method_summary.csv"), ["scope", "method"])
    all12 = final.loc["all12"]
    crop = all12.loc["crops"]
    fixed = all12.loc["fixedbank"]
    expanded = all12.loc["bankonly"]
    ablation_finding = (
        f"Crop queries with the original bank give {pct(fixed.image_auroc_mean)}\\% AUROC and {pct(fixed.test_fnr_mean)}\\% FNR. "
        f"Expanding the bank alone gives {pct(expanded.image_auroc_mean)}\\% AUROC and {pct(expanded.test_fnr_mean)}\\% FNR. "
        f"The combination gives {pct(crop.image_auroc_mean)}\\% AUROC and {pct(crop.test_fnr_mean)}\\% FNR, "
        "showing that matched normal-view coverage matters alongside query detail."
    )
    domain_grid, domain_finding, crop_domain_finding = domain_results(
        pd.read_csv(domains / "summary.csv"), pd.read_csv(domains / "clean_method_domains.csv")
    )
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
        "CROP_ABLATION_TABLE": bank_control_table(all12),
        "CALIBRATION_TABLE": calibration_table(pd.read_csv(source / "calibration_draws.csv")),
        "DOMAIN_TABLE": domain_grid, "DOMAIN_FINDING": domain_finding, "CROP_DOMAIN_FINDING": crop_domain_finding,
        "CROP_ABLATION_FINDING": ablation_finding,
        "CROP_AUROC": pct(crop.image_auroc_mean), "CROP_PIXEL_AP": pct(crop.pixel_ap_mean),
        "CROP_FNR": pct(crop.test_fnr_mean), "CROP_FPR": pct(crop.test_fpr_mean),
        "CROP_SIX_AUROC": pct(final.loc[("mandatory6", "crops"), "image_auroc_mean"]),
        "TINY_BASE": pct(sizes["baseline", "Tiny <=0.1%"]), "TINY_CROP": pct(sizes["crops", "Tiny <=0.1%"]),
        "SMALL_BASE": pct(sizes["baseline", "Small 0.1-0.5%"]), "SMALL_CROP": pct(sizes["crops", "Small 0.1-0.5%"]),
        "LARGE_BASE": pct(sizes["baseline", "Large >2%"]), "LARGE_CROP": pct(sizes["crops", "Large >2%"]),
        "RESCUED": f"{changes.rescued_FN:.1f}", "NEW_MISSES": f"{changes.new_FN:.1f}",
        "REMOVED_FP": f"{changes.removed_FP:.1f}", "NEW_FP": f"{changes.new_FP:.1f}",
        "CROP_FEATURE_MS": f"{runtime.crop_feature_ms_per_image.mean():.2f}",
        "CROP_SCORE_MS": f"{runtime.crop_scoring_and_merge_ms_per_image.mean():.2f}",
    }
    body = "\n".join((templates / name).read_text() for name in ["final_body.tex", "final_results.tex"])
    for key, value in values.items():
        body = body.replace(f"@@{key}@@", value)
    if "@@" in body:
        raise ValueError("A Final report template still contains an unresolved result")
    return (templates / "final_header.tex").read_text() + body + "\n\\end{document}\n"


def plot_reference_counts(summary, destination):
    """Figure 3 shows macro averages and reference-selection SDs for 1/2/4/8 shots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {"font.family": "DejaVu Sans", "font.size": 8,
             "axes.spines.top": False, "axes.spines.right": False}
    panels = [("image_auroc", "Image AUROC"), ("pixel_ap", "Pixel AP"), ("aupro_030", "AUPRO")]
    with plt.rc_context(style):
        figure, axes = plt.subplots(1, 3, figsize=(7.0, 2.0))
        for scope, color, label in [("mandatory6", "#087f8c", "Required six"), ("all12", "#d97922", "All twelve")]:
            data = summary[summary.scope.eq(scope) & summary.method.eq("AnomalyDINO-last")].sort_values("shot")
            for ax, (metric, title) in zip(axes, panels):
                ax.errorbar(data.shot, data[metric + "_mean"] * 100, yerr=data[metric + "_std"] * 100,
                            marker="o", ms=3, capsize=2, color=color, label=label)
                ax.set(title=title, xlabel="References", ylabel="%", xticks=[1, 2, 4, 8])
                ax.grid(alpha=.15)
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
        "object_domain_robustness.png": results / "domain_robustness/object_domain_robustness_report.png",
    }
    with TemporaryDirectory(dir=report) as working:
        temp = Path(working)
        for filename, source in sources.items():
            shutil.copyfile(source, temp / filename)
        plot_reference_counts(summary, temp / "report_fewshot.pdf")
        (temp / "main.tex").write_text(manuscript)
        for filename in [*sources, "report_fewshot.pdf"]:
            (temp / filename).replace(figures / filename)
        (temp / "main.tex").replace(report / "main.tex")
    print("Final report sources ready:", report / "main.tex")


if __name__ == "__main__":
    main()
