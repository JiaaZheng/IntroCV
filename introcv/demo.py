"""Local-only image upload demo and CLI. The API never uses ground-truth labels."""

import argparse
import base64
import io
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from .common import ROOT, SSD, CATEGORIES, read_rgb, to_map, tail_score, storage_path
from .extract_features import OfflineDINO
from .run_dino import Memory, foreground

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Few-shot visual inspection</title>
<style>body{font:17px system-ui;background:#f3f5f7;color:#152b35;max-width:1100px;margin:40px auto;padding:0 24px}h1{font-size:34px}section{background:white;padding:24px;border-radius:16px;margin:20px 0}.row{display:flex;gap:24px}img{width:100%;max-width:440px;border-radius:8px}button,select,input{font:inherit;padding:10px}button{background:#087f8c;color:white;border:0;border-radius:8px;cursor:pointer}small{color:#52636d}#status{font-size:24px}</style></head><body>
<h1>Few-shot industrial visual inspection</h1><p>AIAA 3201 · Jia Zheng & Hanting Wang</p>
<section><label>Product category <select id="category">CATEGORIES</select></label><p><input id="file" type="file" accept="image/*"></p><button onclick="inspect()">Inspect image</button><p><small>Frozen DINOv2 · 8 normal references · threshold calibrated on held-out normal images. Anomaly scores are distances, not probabilities.</small></p></section>
<section><p id="status">Choose an image to begin.</p><p id="scores"></p><div class="row"><div><h3>Input</h3><img id="input"></div><div><h3>Anomaly heatmap</h3><img id="heatmap"></div></div><p><small>Heat colors use a fixed normal-calibrated scale for each category. A red response indicates appearance differing from the normal reference bank.</small></p></section>
<script>async function inspect(){let f=document.getElementById('file').files[0];if(!f)return;document.getElementById('status').textContent='Inspecting…';let reader=new FileReader();reader.onload=async()=>{try{let response=await fetch('/infer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({category:document.getElementById('category').value,image:reader.result.split(',')[1]})});let r=await response.json();if(!response.ok)throw Error(r.error);document.getElementById('status').textContent=r.is_anomaly?'NG — appearance anomaly detected':'OK — within calibrated normal range';document.getElementById('scores').textContent=`Score: ${r.score.toFixed(4)}  ·  Normal threshold: ${r.threshold.toFixed(4)}`;document.getElementById('input').src=r.input;document.getElementById('heatmap').src=r.heatmap;}catch(e){document.getElementById('status').textContent=e.message;}};reader.readAsDataURL(f);}</script></body></html>"""


class InspectionInputError(ValueError):
    """An input error whose message can be shown in the demo."""


class Inspector:
    def __init__(self):
        torch.set_num_threads(4)
        self.model = OfflineDINO("dinov2_vits14", "cuda", 448)
        self.banks = {}

    def inspect(self, image, category):
        if category not in CATEGORIES:
            raise InspectionInputError("Unknown product category")
        if category not in self.banks:
            ref = np.load(
                SSD / "cache/dinov2/clean" / category / "reference_last.npy",
                mmap_mode="r",
            )
            self.banks[category] = Memory(ref[:64].reshape(-1, 384))
        metrics = json.loads(
            (
                SSD / "runs/dino_last/clean" / category / "8shot_seed0/metrics.json"
            ).read_text()
        )
        im = cv2.resize(
            np.array(image.convert("RGB")), (448, 448), interpolation=cv2.INTER_AREA
        )
        x, grid = self.model.prepare_image(im)
        f = self.model.extract_features(x)
        keep = foreground(f)
        distances = np.zeros(1024, np.float32)
        if keep.any():
            distances[keep] = self.banks[category].search(f[keep])
        score = tail_score(distances)
        am = to_map(distances.reshape(32, 32))
        from .analyze_results import overlay

        def data_uri(a):
            b = io.BytesIO()
            Image.fromarray(a).save(b, format="PNG")
            return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

        return {
            "category": category,
            "score": score,
            "threshold": metrics["threshold"],
            "is_anomaly": score > metrics["threshold"],
            "input": data_uri(im),
            "heatmap": data_uri(overlay(im, am, metrics["pixel_threshold"])),
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image")
    p.add_argument("--category", default="cashew")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--output", default=str(SSD / "demo_output"))
    args = p.parse_args()
    inspector = Inspector()
    if args.image:
        image_path = Path(args.image)
        if not image_path.exists():
            image_path = storage_path(image_path)
        r = inspector.inspect(Image.open(image_path), args.category)
        out = Path(args.output)
        out.mkdir(exist_ok=True, parents=True)
        for key in ["input", "heatmap"]:
            (out / f"{key}.png").write_bytes(base64.b64decode(r.pop(key).split(",")[1]))
        (out / "prediction.json").write_text(json.dumps(r, indent=2))
        print(json.dumps(r))
        return
    import threading

    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(
                PAGE.replace(
                    "CATEGORIES", "".join(f"<option>{x}</option>" for x in CATEGORIES)
                ).encode()
            )

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if n > 16 * 1024**2:
                    raise InspectionInputError("Please use an image smaller than 12 MB")
                data = json.loads(self.rfile.read(n))
                image = Image.open(io.BytesIO(base64.b64decode(data["image"])))
                with lock:
                    result = inspector.inspect(image, data["category"])
                self.send_response(200)
            except InspectionInputError as exc:
                self.send_response(400)
                result = {"error": str(exc)}
            except Exception:
                self.send_response(400)
                result = {"error": "Inspection failed. Check the image and the model setup for this category."}
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())

    print(
        f"Demo ready at http://127.0.0.1:{args.port}; forward this port over SSH.",
        flush=True,
    )
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
