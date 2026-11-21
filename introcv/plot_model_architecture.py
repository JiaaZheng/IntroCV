"""Illustrate the frozen patch detector using the five actual views of one VisA test image."""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from introcv.common import ROOT, SSD, manifest, storage_path, tail_score, to_map
from introcv.final_analysis import load
from introcv.run_crop_study import crop_boxes


def patch_distances(query, keep, bank_parts):
    """Exact cosine 1-NN on CPU, using bounded chunks of the archived FP32 memory."""
    raw = np.zeros(1024, np.float32)
    if not np.any(keep):
        return raw.reshape(32, 32)
    q = query[keep] / np.maximum(np.linalg.norm(query[keep], axis=1, keepdims=True), 1e-12)
    best = np.full(len(q), -np.inf, dtype=np.float32)
    for part in bank_parts:
        memory = part.reshape(-1, 384)
        for start in range(0, len(memory), 8192):
            chunk = memory[start:start + 8192]
            unit = chunk / np.maximum(np.linalg.norm(chunk, axis=1, keepdims=True), 1e-12)
            best = np.maximum(best, (q @ unit.T).max(axis=1))
    raw[keep] = np.maximum(0, 1 - best)
    return raw.reshape(32, 32)


def collect_example():
    category = "pcb3"
    image_id = "pcb3/Data/Images/Anomaly/026.JPG"
    run = SSD / "final_studies/crops_v1"
    global_cache = SSD / "cache/dinov2/clean" / category
    crop_cache = run / "cache" / category
    records, predictions, meta = load("crops", category, 0)
    global_records, baseline, _ = load("baseline", category, 0)
    idx = next(i for i, record in enumerate(records) if record["id"] == image_id)
    def ids(path):
        return json.loads(path.read_text())
    assert global_records[idx]["id"] == ids(global_cache / "test.json")["records"][idx]["id"] == image_id
    assert ids(crop_cache / "test.json")["ids"][idx] == image_id
    refs = [r["id"] for r in manifest(category)["reference_pool"][:8]]
    assert refs == meta["reference_ids"] == ids(crop_cache / "reference.json")["ids"][:8]
    assert refs == [r["id"] for r in ids(global_cache / "reference.json")["records"][:8]]

    def cached(folder, name):
        return np.load(folder / (name + ".npy"), mmap_mode="r")

    tokens = cached(global_cache, "test_last")[idx]
    crop_tokens = cached(crop_cache, "test")[4*idx:4*idx + 4]
    bank = cached(global_cache, "reference_last")[:8*8]
    extra_bank = cached(crop_cache, "reference")[:8*8*4]
    assert tokens.shape == (1024, 384) and crop_tokens.shape == (4, 1024, 384)
    assert bank.shape == (64, 1024, 384) and extra_bank.shape == (256, 1024, 384)
    keep = cached(crop_cache, "test_foreground")[idx].astype(np.uint8)
    keep256 = cv2.resize(keep, (256, 256), interpolation=cv2.INTER_NEAREST)
    raw_maps = [patch_distances(tokens, keep.ravel().astype(bool), [bank])]
    assert np.isclose(tail_score(raw_maps[0]), baseline["scores"][idx], atol=2e-5)
    merged = baseline["maps"][idx].astype(np.float32).copy()  # Same archived global branch as the detector
    for tile, (x0, y0, x1, y1) in enumerate(crop_boxes(256, 256)):
        valid = cv2.resize(keep256[y0:y1, x0:x1], (32, 32), interpolation=cv2.INTER_NEAREST)
        patch_map = patch_distances(crop_tokens[tile], valid.ravel().astype(bool), [bank, extra_bank])
        raw_maps.append(patch_map)
        projected = cv2.resize(to_map(patch_map), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        merged[y0:y1, x0:x1] = np.maximum(merged[y0:y1, x0:x1], projected)
    score = max(tail_score(r) for r in raw_maps)
    archive_map = predictions["maps"][idx].astype(np.float32)
    assert abs(score - predictions["scores"][idx]) < 2e-5
    assert np.max(np.abs(merged - archive_map)) < 2.5e-4  # The archived map is FP16.
    assert meta["threshold"] < score and records[idx]["prediction"] == 1
    rgb = cv2.cvtColor(cv2.imread(str(storage_path(records[idx]["path"]))), cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    crops = [rgb[y0:y1, x0:x1] for x0, y0, x1, y1 in crop_boxes(w, h)]
    projected = PCA(n_components=3, svd_solver="full").fit_transform(tokens)
    lo, hi = np.percentile(projected, [2, 98], axis=0)
    feature_rgb = np.clip((projected - lo) / np.maximum(hi - lo, 1e-12), 0, 1).reshape(32, 32, 3)
    return rgb, crops, feature_rgb, raw_maps, archive_map, score, meta


def draw(output):
    with threadpool_limits(limits=4):
        rgb, crops, feature_rgb, raw, merged, score, meta = collect_example()
    width, height = 510, 255
    ink, muted, line = "#152B3C", "#465A67", "#71838A"
    teal, orange, blue = "#117E75", "#AC521F", "#355F90"
    deep = "#234659"
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})
    fig = plt.figure(figsize=(width/72, height/72))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()

    def text(x, y, string, size=8.2, color=ink, weight="normal", align="left"):
        ax.text(x, y, string, va="center", ha=align, fontsize=size, color=color, weight=weight, zorder=9)

    def path(points, color=line, lw=.8):
        ax.plot(*zip(*points), color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=5)

    def arrow(x1, y1, x2, y2, color=line):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=6.5,
                                    shrinkA=0, shrinkB=0, linewidth=.8, color=color, zorder=5))

    def picture(x, y, size, array, nearest=False):
        if array.ndim == 3 and array.shape[0] > 512:
            array = cv2.resize(array, (256, 256), interpolation=cv2.INTER_AREA)
        ax.imshow(array, extent=(x, x+size, y+size, y), aspect="auto",
                  interpolation="nearest" if nearest else "bilinear", zorder=3)

    def mosaic(x, y, size, arrays, nearest=False):
        side = (size-2)/2
        for i, array in enumerate(arrays):
            picture(x+(i%2)*(side+2), y+(i//2)*(side+2), side, array, nearest)

    def panel(x, y, letter, title):
        text(x, y, letter, 10.1, teal, "bold")
        text(x+16, y, title, 11, ink, "bold")

    panel(3, 9, "A", "Shared patch encoder")
    text(507, 9, "DINOv2 ViT-S/14   ·   frozen weights", 8.4, muted, align="right")
    path([(3,19),(507,19)], "#A6B8BA", .65)

    picture(4, 34, 44, rgb)
    mosaic(53, 34, 44, crops)
    text(51, 89, "Full view + 4 crops", 8.2, ink, "bold", "center")
    text(50, 101, "448 × 448 RGB per view", 7.6, muted, align="center")
    arrow(101,56,117,56)

    # The token glyph is a schematic sequence: one class token plus image patches.
    for i, color in enumerate(["#E2AD75", "#95C5BF", "#7DAFA9", "#629B96"]):
        x = 122 + 8*i
        ax.add_patch(Rectangle((x,43), 6, 25, fc=color, ec="white", lw=.3, zorder=3))
    text(161, 55, "···", 11, teal, "bold", "center")
    ax.add_patch(Rectangle((169,43), 6, 25, fc="#5B9393", ec="none"))
    text(148, 32, "14 × 14 patches", 7.8, muted, align="center")
    text(149, 89, "Patch projection", 8.2, ink, "bold", "center")
    text(149, 101, "1,024 tokens + CLS", 7.6, muted, align="center")
    arrow(181,56,198,56)

    # One transformer block is expanded. The two arcs show the two residual paths.
    for dx,dy,fill in [(6,-6,"#CFDDDD"),(3,-3,"#E1ECEB"),(0,0,"#F3F8F7")]:
        ax.add_patch(FancyBboxPatch((200+dx,34+dy), 159, 46, boxstyle="round,pad=0.2,rounding_size=3",
                                    facecolor=fill, edgecolor="#A7C0BF", linewidth=.65, zorder=2))
    def operator(left, span, name, detail):
        ax.add_patch(FancyBboxPatch((left,48), span, 16, boxstyle="round,pad=0.1,rounding_size=2",
                                    facecolor=deep, edgecolor="none", zorder=6))
        text(left+span/2, 56, name, 8, "white", "bold", "center")
        text(left+span/2, 73, detail, 6.9, muted, align="center")
        j=left+span+10
        path([(left-3,56),(left,56)],color=teal)
        path([(left-3,56),(left-3,41),(j,41),(j,48.5)], teal, .78)
        arrow(j,48.5,j,51.8,teal)
        path([(left+span,56),(j-3.5,56)])
        ax.add_patch(Circle((j,56),3.6,facecolor="white",edgecolor=teal,lw=.82,zorder=7))
        text(j,55.8,"+",7.4,teal,"bold","center")
        return j
    path([(200,56),(205,56)],teal)
    a=operator(208,48,"Attention","LN · 6 heads")
    b=operator(284,45,"MLP","LN · feed-forward")
    arrow(a+4,56,281,56)
    arrow(b+4,56,354,56)
    text(280, 89, "12 transformer blocks", 8.2, ink, "bold", "center")
    text(280, 101, "Same weights for all five views", 7.6, muted, align="center")
    arrow(368,56,395,56)

    picture(410, 28, 52, feature_rgb, True)
    text(436, 89, "32 × 32 × 384", 8.6, ink, "bold", "center")
    text(436, 101, "Last-block patch descriptors", 7.6, muted, align="center")

    panel(3, 120, "B", "Normal patch retrieval")
    panel(290, 120, "C", "Image and pixel readout")
    path([(3,130),(277,130)], "#A6B8BA", .65)
    path([(290,130),(507,130)], "#A6B8BA", .65)

    # Stylized rows of descriptors identify the two distinct reference memories.
    def memory(x, y, accent, fills):
        for offset, fill in [(6, fills[0]), (3, fills[1]), (0, fills[2])]:
            ax.add_patch(Polygon([(x,y+offset),(x+17,y-4+offset),(x+28,y+offset),
                                  (x+11,y+4+offset)], closed=True, facecolor=fill,
                                 edgecolor=accent, lw=.55, zorder=3+(6-offset)/10))
        for i in range(1,4):
            path([(x+4*i,y-i),(x+11+4*i,y+4-i)],accent,.35)
    heat=plt.get_cmap("inferno")
    pixel_tau=meta["pixel_threshold"]
    def heat_rgb(m):
        return heat(np.clip(m/(2*pixel_tau),0,1))[...,:3]

    for center, name, count, tokens, color, fills in [
        (160,"Global bank","65,536 descriptors","Whole-image tokens",blue,("#D5E1F1","#B9D0E5","#E6EFF6")),
        (218,"Expanded bank","327,680 descriptors","Four crop token grids",teal,("#C8E3DE","#9DCFC3","#DCF0EB"))]:
        memory(4,center-2,color,fills)
        text(38,center-4,name,8.6,ink,"bold")
        text(38,center+8,count,7.4,muted)
        arrow(117,center,141,center,color)
        text(151,center-19,tokens,7.4,color,align="center")
        arrow(151,center-13,151,center-8,color)
        ax.add_patch(Circle((151,center),7.4,fc="#F4F8F8",ec=color,lw=.9,zorder=6))
        text(151,center,"1-NN",5.6,color,"bold","center")
        arrow(159,center,192,center,color)
    picture(197,143,34,heat_rgb(raw[0]),True)
    mosaic(196,199,37,[heat_rgb(m) for m in raw[1:]],True)
    text(214,186,"1 patch grid",7.5,muted,align="center")
    text(214,246,"4 patch grids",7.5,muted,align="center")
    text(4,246,"Distance",7.4,muted)
    text(42,246,"0",7.2,muted)
    ax.imshow(heat(np.linspace(0,1,128))[None,:,:],extent=(49,90,248,244),
              aspect="auto",interpolation="nearest",zorder=3)
    text(94,246,r"$2\tau_p$",7.2,muted)
    path([(236,160),(252,160),(252,218),(237,218)],line,1)
    arrow(252,189,270,189)
    ax.add_patch(Circle((275,189),4,facecolor=ink,edgecolor="none",zorder=6))
    path([(277,189),(288,189),(288,160),(295,160)])
    arrow(295,160,306,160)
    path([(288,189),(288,218),(295,218)])
    arrow(295,218,306,218)

    text(312,148,"Image score",9.3,ink,"bold")
    text(312,161,"Mean of top 11 per view",7.55,muted)
    text(312,173,"Maximum of five scores",7.55,muted)
    text(462,146,"NG",14,orange,"bold","center")
    text(462,162,f"{score:.4f} > {meta['threshold']:.4f}",7.9,ink,"bold","center")
    text(462,174,"score > cutoff",7.1,muted,align="center")
    path([(312,189),(507,189)],"#D8E2E3",.65)
    text(312,205,"Pixel localization",9.3,ink,"bold")
    text(312,218,"Smooth and align each view",7.55,muted)
    text(312,230,"Take the pixelwise maximum",7.55,muted)
    picture(441,197,41,heat_rgb(merged),True)
    text(461.5,246,"Merged heatmap",7.5,muted,align="center")

    output.mkdir(parents=True, exist_ok=True)
    stem=output/"model_architecture"
    fig.savefig(stem.with_suffix(".pdf"), dpi=300, metadata={"Title":"Frozen patch detector architecture", "CreationDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    plt.close(fig)
    print(f"VisA pcb3/026, 8 references, selection 0: score {score:.6f}, cutoff {meta['threshold']:.6f}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir",type=Path,default=ROOT/"report"/"figures")
    draw(parser.parse_args().out_dir)
