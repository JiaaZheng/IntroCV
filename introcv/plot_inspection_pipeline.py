"""Render the paper figure and its slide-resolution PNG.

The bundled strip preserves the four rendered panels of the original VisA cashew
084 figure (f8e6a06, report/figures/inspection_pipeline.pdf, selection 0):
normal reference 403, test image, merged heatmap and threshold overlay, in order.
The colors and decisions come from the published prediction. Run with
--from-cache to reconstruct the same example from original images and score maps.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = "cashew/Data/Images/Anomaly/084.JPG"
PANELS = ROOT / "assets/figures/cashew_084_readouts.png"
INK, MUTED, RULE = "#182E39", "#435B64", "#BBCCCE"
GLOBAL, CROP, ACCENT = "#265883", "#006A69", "#87391F"


def example_from_archive():
    """Rebuild the reference, test, heatmap and overlay from archived predictions."""
    import cv2
    from .common import manifest, normal_threshold, read_rgb
    from .final_analysis import load

    records, data, metrics = load("crops", "cashew", seed=0)
    i = next(i for i, r in enumerate(records) if r["id"] == SAMPLE)
    reference = next(r for r in manifest("cashew")["reference_pool"]
                     if r["id"] == metrics["reference_ids"][0])
    assert Path(reference["id"]).stem == "403"
    assert len(metrics["reference_ids"]) == 8 and len(metrics["calibration_ids"]) == 64
    assert SAMPLE not in set(metrics["reference_ids"] + metrics["calibration_ids"])
    score = float(data["scores"][i])
    cutoff = normal_threshold(data["calibration_scores"])
    assert np.isclose(cutoff, metrics["threshold"])
    assert score > cutoff and records[i]["prediction"] == records[i]["label"] == 1
    pixel_cutoff = metrics["pixel_threshold"]
    response = data["maps"][i].astype(np.float32)
    test = cv2.resize(read_rgb(records[i]["path"]), response.shape[::-1], interpolation=cv2.INTER_AREA)
    overlay = test.copy()
    flagged = response > pixel_cutoff
    overlay[flagged] = .32 * test[flagged] + .68 * np.array([245, 45, 58])
    heat = plt.get_cmap("inferno")(np.clip(response / (2 * pixel_cutoff), 0, 1))[:, :, :3]
    return (read_rgb(reference["path"]), test, heat, overlay), (score, cutoff, pixel_cutoff)


def published_example():
    with Image.open(PANELS) as strip:
        return np.split(np.asarray(strip.convert("RGB")), 4, axis=1), (.2994, .2063, .1216)


def draw_pipeline(output, *, from_cache=False):
    (normal, test, heat, overlay), (score, cutoff, pixel_cutoff) = (
        example_from_archive() if from_cache else published_example()
    )
    width, height = 504, 284
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(width / 72, height / 72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0), aspect="auto")
    ax.axis("off")

    def label(x, y, words, size=8, color=INK, *, bold=False, align="left"):
        ax.text(x, y, words, color=color, fontsize=size,
                va="center", ha=align, fontweight="bold" if bold else "normal", zorder=6)

    def box(x, y, w, h, fill, edge="none", lw=.55):
        ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec=edge, lw=lw, zorder=1))

    def line(points, color=RULE, lw=.8):
        ax.plot(*zip(*points), color=color, linewidth=lw, solid_capstyle="butt", zorder=4)

    def arrow(x1, y1, x2, y2, color=MUTED):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",
                     linewidth=.95, mutation_scale=7.1, color=color,
                     shrinkA=0, shrinkB=0, zorder=4))

    def picture(x, y, side, pixels):
        ax.imshow(pixels, extent=(x,x+side,y+side,y), aspect="auto",
                  interpolation="nearest", zorder=2)
        ax.add_patch(Rectangle((x,y),side,side,fc="none",ec="#879B9F",lw=.45,zorder=4))

    def section(x, y, letter, title):
        box(x, y-5.8, 12.2, 11.6, INK)
        label(x+6.1,y,letter,8,"white",bold=True,align="center")
        label(x+17,y,title,10.1,bold=True)

    section(1, 8, "A", "Build the banks and calibrate each product category")
    box(1, 21, 246, 50, "#EEF4F8")
    box(253, 21, 250, 50, "#F0F5F3")
    picture(7, 27, 38, normal)
    label(52, 32, "8 normal references", 9.7, GLOBAL, bold=True)
    label(52, 46, "Encode each view at eight rotations.", 8)
    label(52, 59, "Store global and expanded patch banks.", 8)
    label(261, 32, "64 separate normal images", 9.7, CROP, bold=True)
    label(261, 46, "Image cutoff: 62nd of 64 merged image scores.", 8)
    label(261, 59, "Pixel cutoff: 99.5th percentile of merged maps.", 8)

    section(1, 85, "B", "Inspect five views of the same test image")
    # Fork the actual full image into two query pathways. Thumbnails reproduce
    # normalized crop windows for illustration; inference crops original pixels.
    picture(3, 106, 47, test)
    label(26.5, 164, "Cashew 084", 7.5, bold=True, align="center")
    h, w = test.shape[:2]
    line([(50,130),(56,130),(56,111),(63,111)], GLOBAL)
    arrow(58,111,66,111,GLOBAL)
    line([(56,130),(56,148),(62,148)], CROP)
    arrow(58,148,66,148,CROP)
    picture(69, 99, 24, test)
    crop_side=10.7
    for row in range(2):
        for col in range(2):
            left, top = round(col*.4*w), round(row*.4*h)
            tile = test[top:round((row*.4+.6)*h),left:round((col*.4+.6)*w)]
            picture(69+col*13.1,136+row*13.1,crop_side,tile)
    label(98,111,"Whole image",7.8,GLOBAL,bold=True)
    label(98,148,"Four crops",7.8,CROP,bold=True)
    for y, color in ((111, GLOBAL), (148, CROP)):
        arrow(156,y,164,y,color)
    box(167,99,91,62,"#EDF0F4")
    label(212.5,113,"Frozen DINOv2",9, bold=True,align="center")
    label(212.5,128,"ViT-S/14",8, align="center")
    label(212.5,146,"Shared encoder",7.4,MUTED,align="center")
    for y, color in ((111,GLOBAL),(148,CROP)):
        arrow(258,y,271,y,color)
    box(274,96,143,30,"#EEF4F8")
    box(274,133,143,30,"#E7F3F0")
    label(280,105,"Global bank",8.6,GLOBAL,bold=True)
    label(280,118,"Whole-image patches · 96 MiB",7.45)
    label(280,142,"Expanded bank",8.6,CROP,bold=True)
    label(280,155,"Global + crop patches · 480 MiB",7.45)
    line([(417,111),(425,111),(425,148),(417,148)],MUTED)
    arrow(425,129.5,437,129.5)
    label(441,121,"Five grids",8.2,bold=True)
    label(441,134,"of distances",8.2,bold=True)
    label(1,177,"Each crop spans 60% of each axis. All views use 448 × 448 inputs and cosine nearest-neighbor retrieval on foreground patches.",7.65,MUTED)

    line([(1,188),(503,188)],RULE,.75)
    section(1,201,"C","Classify and localize the defect")
    box(1,213,230,69,"#F8EEE8")
    label(8,225,"Image decision",9.5,ACCENT,bold=True)
    label(8,240,"Average the 11 largest distances per view.",7.7)
    label(8,251,"Take the maximum over the five view scores.",7.7)
    label(8,270,"NG",13.5,ACCENT,bold=True)
    label(34,270,f"{score:.4f}  >  {cutoff:.4f} image cutoff",8.8,bold=True)
    picture(239,220,46,heat)
    picture(290,220,46,overlay)
    label(262,275,"Heatmap",7.35,bold=True,align="center")
    label(313,275,"Prediction",7.35,bold=True,align="center")
    label(344,225,"Pixel localization",9.5,CROP,bold=True)
    label(344,240,"Project crop maps to image space.",7.6)
    label(344,251,"Take the maximum at each pixel.",7.6)
    label(344,265,f"Red pixels exceed {pixel_cutoff:.4f}.",7.6)
    label(344,276,"Heat scale: 0 to 2× pixel cutoff.",7.3,MUTED)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".svg":
        with plt.rc_context({"svg.fonttype": "none"}):
            fig.savefig(output, dpi=300, metadata={"Date": None})
    else:
        fig.savefig(output.with_suffix(".pdf"), dpi=300,
                    metadata={"Title": "Five-view anomaly inspection on VisA", "CreationDate": None})
        fig.savefig(output.with_suffix(".png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-cache", action="store_true", help="Read original experiment artifacts.")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "report/figures/inspection_pipeline.pdf")
    args = parser.parse_args()
    draw_pipeline(args.output, from_cache=args.from_cache)
