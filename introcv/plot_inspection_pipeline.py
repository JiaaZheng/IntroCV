"""Draw the paper's pipeline with one archived VisA prediction, using CPU only."""

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

from .common import ROOT, manifest, normal_threshold, read_rgb
from .final_analysis import load


def draw_pipeline(output):
    records, data, metrics = load("crops", "cashew", seed=0)
    sample_id = "cashew/Data/Images/Anomaly/084.JPG"
    index = next(i for i, record in enumerate(records) if record["id"] == sample_id)
    sample = records[index]
    split = manifest("cashew")
    reference = next(r for r in split["reference_pool"] if r["id"] == metrics["reference_ids"][0])
    assert len(metrics["reference_ids"]) == 8 and len(metrics["calibration_ids"]) == 64
    assert sample_id not in set(metrics["reference_ids"] + metrics["calibration_ids"])
    image_threshold = normal_threshold(data["calibration_scores"])
    assert np.isclose(image_threshold, metrics["threshold"])
    score = float(data["scores"][index])
    assert score > image_threshold and sample["prediction"] == sample["label"] == 1
    pixel_threshold = metrics["pixel_threshold"]
    response = data["maps"][index].astype("float32")
    test_image = cv2.resize(read_rgb(sample["path"]), response.shape[::-1], interpolation=cv2.INTER_AREA)
    normal_image = read_rgb(reference["path"])
    red_overlay = test_image.copy()
    flagged = response > pixel_threshold
    red_overlay[flagged] = .32 * test_image[flagged] + .68 * np.array([245, 45, 58])

    ink, muted, arrow_color = "#192F3D", "#384B59", "#576F7B"
    blue, teal = "#17587B", "#0A695F"
    pale_blue, pale_teal, pale_gray = "#E9F3F9", "#E6F4EF", "#F1F4F5"
    width, height = 504, 278
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()

    def label(x, y, words, size=8, color=ink, bold=False, align="left"):
        ax.text(x, y, words, fontsize=size, color=color, va="center", ha=align,
                fontweight="bold" if bold else "normal")

    def section(y, letter, title):
        ax.add_patch(Rectangle((1, y - 6), 13, 12, facecolor=ink, edgecolor="none"))
        label(7.5, y, letter, 8.2, "white", True, "center")
        label(20, y, title, 10.1, bold=True)

    def box(x, y, w, h, title, subtitle, fill, accent=ink):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor="none"))
        label(x + 6, y + h / 2 - 5.1, title, 8.2, accent, True)
        label(x + 6, y + h / 2 + 5.5, subtitle, 7.65, muted)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                     mutation_scale=6.7, linewidth=.85, shrinkA=0, shrinkB=1.2,
                     color=arrow_color))

    section(7, "A", "Build the normal banks and calibrate thresholds for one category")
    box(1, 18, 118, 26, "8 normal references", "Shared by both banks", pale_blue, blue)
    box(132, 18, 153, 26, "Encode normal views", "8 rotations per reference view", pale_blue, blue)
    box(298, 18, 205, 26, "Store normal patch descriptors", "Global bank (96 MiB)  /  expanded bank (480 MiB)", pale_blue, blue)
    box(1, 48, 118, 26, "64 held-out normals", "Separate from references", pale_teal, teal)
    box(132, 48, 153, 26, "Score each calibration image", "Use the five-view scoring path in B", pale_teal, teal)
    box(298, 48, 205, 26, "Set thresholds after merging views", "Image: 62nd of 64  /  pixel: 99.5th percentile", pale_teal, teal)
    for y in [31, 61]:
        arrow(119, y, 132, y)
        arrow(285, y, 298, y)

    section(88, "B", "Inspect a test image with the frozen DINOv2 encoder")
    box(1, 99, 94, 26, "Whole image", "One 448 × 448 view", pale_blue, blue)
    box(1, 129, 94, 26, "Four fixed crops", "448 × 448 per crop", pale_blue, blue)
    box(108, 99, 141, 26, "Match global patches", "Cosine 1-NN in the global bank", pale_blue, blue)
    box(108, 129, 141, 26, "Match crop patches", "1-NN in the global + crop bank", pale_blue, blue)
    for y in (112, 142):
        arrow(95, y, 108, y)
    ax.plot([249, 256, 256, 249], [112, 112, 142, 142], color=arrow_color, lw=.85)
    arrow(256, 127, 266, 127)
    box(266, 110, 109, 34, "Merge the five views", "Max score and map", pale_gray)
    arrow(375, 127, 389, 127)
    box(389, 110, 114, 34, "Apply thresholds", "OK/NG and pixel mask", pale_teal, teal)
    label(1, 163, "Each view averages its top 1% of patch distances. Project crop maps back before taking the pixelwise maximum.", 7.8)

    section(180, "C", "One inspection on VisA")
    label(503, 180, "Cashew   /   test image 084   /   reference selection 0", 8, muted, align="right")
    size = 56
    images = [(40, normal_image, "Reference"),
              (127, test_image, "Test image"),
              (218, plt.get_cmap("inferno")(np.clip(response / (2 * pixel_threshold), 0, 1)), "Anomaly heatmap"),
              (309, red_overlay, "Predicted pixels")]
    for cx, picture, caption in images:
        left = cx - size / 2
        ax.imshow(picture, extent=(left, left + size, 247, 191), aspect="auto",
                  interpolation="nearest", zorder=1)
        label(cx, 254, caption, 8.0, bold=True, align="center")
    label(40, 267, f'{Path(reference["id"]).stem} (1 of 8)', 7.5, muted, align="center")
    label(127, 267, "Full model view", 7.5, muted, align="center")
    # Render the same inferno scale used for the heatmap, in threshold units.
    ax.imshow(np.linspace(0, 1, 128)[None, :], extent=(195, 240, 269, 265),
              aspect="auto", cmap="inferno", interpolation="nearest")
    label(190, 267, "0", 7.3, muted, align="right")
    label(243, 267, "2τₚ", 7.3, muted)
    label(309, 267, "Red = above τₚ", 7.5, muted, align="center")
    ax.add_patch(Rectangle((361, 191), 142, 82, facecolor=pale_teal, edgecolor="none"))
    label(370, 205, "NG  /  defect detected", 9.0, teal, True)
    label(370, 223, f"Image score         {score:.4f}", 8.2)
    label(370, 238, f"Image threshold   {image_threshold:.4f}", 8.2)
    label(370, 257, f"Pixel threshold τₚ   {pixel_threshold:.4f}", 7.9, muted)

    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"Title": "Normal-only inspection pipeline on VisA"}
    if output.suffix.lower() == ".pdf":
        metadata["CreationDate"] = None
    fig.savefig(output, dpi=300, metadata=metadata)
    plt.close(fig)


if __name__ == "__main__":
    draw_pipeline(ROOT / "report/figures/inspection_pipeline.pdf")
