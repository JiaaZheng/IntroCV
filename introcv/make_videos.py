"""Export the recorded inspection demo and its representative model outputs."""
import argparse
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "demo"


def read_examples():
    manifest = ASSETS / "demo_manifest.json"
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    stems = [row["stem"] for row in rows]
    if not stems or len(set(stems)) != len(stems):
        raise ValueError("Expected a nonempty manifest with a unique stem per example")

    files = [manifest]
    for row in rows:
        stem = row["stem"]
        if not stem or Path(stem).name != stem:
            raise ValueError(f"Expected a file stem, got {stem!r}")
        prediction_file = ASSETS / f"{stem}.json"
        prediction = json.loads(prediction_file.read_text(encoding="utf-8"))
        if dict(prediction, stem=stem) != row:
            raise ValueError(f"{prediction_file.name} and the manifest disagree")
        score, cutoff = row["score"], row["threshold"]
        if not (math.isfinite(score) and math.isfinite(cutoff)) or row["is_anomaly"] != (score > cutoff):
            raise ValueError(f"{stem} has an inconsistent score, cutoff or decision")
        files.append(prediction_file)
        for suffix in ("_input.png", "_heatmap.png"):
            image = ASSETS / f"{stem}{suffix}"
            with image.open("rb") as stream:
                if stream.read(8) != b"\x89PNG\r\n\x1a\n":
                    raise ValueError(f"{image.name} is not a PNG")
            files.append(image)
    return rows, files


def render_video(rows, working):
    """Render five seconds per recorded prediction, using existing project dependencies."""
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    def font(size):
        try:
            return ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            return ImageFont.load_default(size=size)

    title_font, label_font, detail_font = font(36), font(26), font(21)
    for i, row in enumerate(rows, 1):
        frame = Image.new("RGB", (1280, 720), "#f8f9fa")
        draw = ImageDraw.Draw(frame)
        decision = "NG" if row["is_anomaly"] else "OK"
        label = "anomaly" if row["ground_truth_label"] else "normal"
        draw.text((48, 24), f"Inspecting {row['source_id']}", font=title_font, fill="#172e38")
        draw.text((48, 79), f"Decision  {decision}     Score  {row['score']:.4f}     Normal cutoff  {row['threshold']:.4f}",
                  font=label_font, fill="#087680")
        for x, key, caption in [(48, "input", "Input image"), (682, "heatmap", "Anomaly heatmap")]:
            draw.text((x, 140), caption, font=label_font, fill="#172e38")
            with Image.open(ASSETS / f"{row['stem']}_{key}.png") as source:
                frame.paste(source.convert("RGB").resize((448, 448), Image.Resampling.LANCZOS), (x, 184))
        draw.text((48, 652), f"VisA label  {label}     |     Global DINOv2, 8 normal references per product category",
                  font=detail_font, fill="#52646c")
        frame.save(working / f"frame-{i:03d}.png")

    video = working / "anomaly_demo.mp4"
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-framerate", "1/5",
        "-i", str(working / "frame-%03d.png"), "-vf", "fps=30", "-t", str(5 * len(rows)),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-threads", "4", "-movflags", "+faststart", str(video),
    ], check=True)
    return video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("anomaly_demo.zip"),
                        help="Destination ZIP, relative to the working directory or absolute.")
    parser.add_argument("--render-video", action="store_true",
                        help="Encode the recorded PNG/JSON examples into a fresh MP4 inside the ZIP.")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".zip":
        parser.error("--output must name a .zip file")
    rows, files = read_examples()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        working = Path(tmp)
        video = render_video(rows, working) if args.render_video else ASSETS / "anomaly_demo.mp4"
        archive = working / "delivery.zip"
        members = [
            (video, "anomaly_demo.mp4"),
            (ASSETS / "README.md", "README.md"),
            (ROOT / "THIRD_PARTY_NOTICES.txt", "THIRD_PARTY_NOTICES.txt"),
        ] + [(path, f"representative_outputs/{path.name}") for path in files]
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as packed:
            for path, name in members:
                # ZIP stores local time and file modes by default. Use a fixed distribution format.
                info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3  # Unix permission convention on all platforms.
                info.external_attr = 0o100644 << 16
                content = path.read_bytes()
                if path.suffix in {".md", ".txt", ".json"}:
                    content = content.replace(b"\r\n", b"\n")
                packed.writestr(info, content, compress_type=ZIP_DEFLATED)
        with ZipFile(archive) as packed:
            bad_file = packed.testzip()
            if bad_file:
                raise ValueError(f"Failed the ZIP integrity check for {bad_file}")
        archive.replace(args.output)
    print(f"Exported {args.output} with {len(rows)} recorded predictions.")


if __name__ == "__main__":
    main()
