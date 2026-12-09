# Industrial anomaly inspection demo

Play `anomaly_demo.mp4` to see six recorded predictions from the global DINOv2 detector. Each example shows the product image, its anomaly score, the category's normal-calibrated threshold, the OK/NG decision, and a heatmap of the model response. Playback takes 30 seconds and works offline.

The detector compares each query with eight normal reference images from the selected category. A separate set of 64 normal images sets the threshold. A score above that threshold gives **NG**. Each category contributes its first normal and first anomalous example in the project's fixed test order, with reference selection 0.

| Product | Normal test image | Anomalous test image |
|---|---|---|
| Cashew | OK | NG |
| Candle | OK | OK (missed anomaly) |
| PCB1 | OK | OK (missed anomaly) |

The two missed defects remain in the recording. The benchmark labels are shown so viewers can distinguish a detector decision from the known condition of the product. The paper also evaluates an extended detector with overlapping crops. This demo uses its whole-image baseline.

## Examine an example

In the submitted ZIP, open `representative_outputs/demo_manifest.json` for the VisA source IDs, labels, scores, thresholds and decisions. Files with the same stem belong together. For example, `cashew_anomaly_input.png`, `cashew_anomaly_heatmap.png`, and `cashew_anomaly.json` describe one inspection. In the repository, these files are beside this README in `assets/demo/`.

## Run the interactive detector

Install the repository dependencies and prepare the weights, reference cache, and calibrated metrics. Then start the detector from the repository root.

```bash
.venv/bin/python -m introcv.demo --port 7860
```

Open `http://127.0.0.1:7860` in a browser, select the product category, choose a product image and click **Inspect image**. Use a local port forward when the model runs on another machine. The repository README explains how to prepare the environment and data.

## Export the submission

The [ready-to-submit archive](../../anomaly_demo.zip) contains the recording, example outputs and attribution.

From the repository root, the following command packages the published video, all six outputs, this guide, and the third-party notices. It uses the Python standard library and works without model weights, a GPU or internet access.

```bash
python3 -m introcv.make_videos --output anomaly_demo.zip
```

With Pillow and imageio-ffmpeg installed, add `--render-video` to re-encode the scenes from the recorded output files. To regenerate those outputs from the model first, run `.venv/bin/python -m introcv.make_demo_assets` in the configured GPU environment.

The images are derived from VisA (Zou et al., ECCV 2022, CC BY 4.0). They were resized for inspection and overlaid with model-generated anomaly responses. See the included third-party notices for attribution and the dataset license.
