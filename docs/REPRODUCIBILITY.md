# Reproducing the inspection experiments

## Environment, data and weights

Use Linux, Python 3.12, `uv`, and a CUDA-enabled PyTorch installation compatible with the NVIDIA driver. The [runtime dependencies](../requirements.txt) are installation inputs. The [version record](../requirements.lock.txt) describes the environment used for the reported runs.

From the project root:

```bash
bash scripts/bootstrap.sh
.venv/bin/python -m pytest tests -q
```

The bootstrap script checks out the pinned upstream implementations, downloads VisA and the DINOv2 and CLIP base weights, installs dependencies, and prepares the category manifests. It takes the AnomalyCLIP prompt checkpoint from the pinned release. Source revisions and weight checksums are in [provenance](../configs/provenance.json). Set `CV_STORAGE` before setup and export the same value for subsequent commands to use an external disk. The default is `artifacts/` under the project root.

| Resource | Path relative to the storage directory |
| --- | --- |
| VisA archive and original images/masks | `datasets/VisA_20220922.tar`, `datasets/VisA_raw/` |
| Frozen DINOv2 ViT-S/14 | `weights/dinov2_vits14_pretrain.pth` |
| CLIP vision-language backbone | `weights/clip/ViT-L-14-336px.pt` |
| MVTec-trained prompt weights for VisA evaluation | `weights/AnomalyCLIP/9_12_4_multiscale_visa/epoch_15.pth` |
| Normal bank features and original model runs | `cache/dinov2/`, `runs/` |
| Crop caches, predictions and domain stress runs | `final_studies/crops_v1/`, `final_studies/domain_robustness/` |

## Execution order

1. Run `bash scripts/run_all.sh` to prepare the original 456 configurations. The scheduler assigns classes to four GPUs. A single-category DINO example is in the [project README](../README.md). The compact autoencoder is trained only on normal reference images.
2. Run `bash scripts/run_final_study.sh` to evaluate the crop extension, its controls and the all-category domain tests. The original suite contains 624 distinct configurations before the follow-up studies below. The 72 shifted configurations include 12 repeated evaluations from the original suite.
3. To reuse completed inference, run `bash scripts/run_final_study.sh --reuse-runs`. This requires the original image data, per-image predictions and feature caches. It regenerates analyses and both method diagrams. The architecture diagram recomputes the selected example's nearest-neighbor distances from cached features on CPU.

Individual verification commands in the configured environment:

```bash
.venv/bin/python -m introcv.audit_results
.venv/bin/python -m introcv.audit_final_study
```

Image and pixel metrics use FP32 predictions. Saved display maps use FP16. Each category has a separate set of 64 normal calibration images. The three reference selections quantify variation across the chosen reference sets. Full definitions are in the [protocol](PROTOCOL.md).

## Follow-up studies

After the original setup, run `python -m introcv.study_instance_pooling` to regenerate the spatial-pooling scores on one CUDA GPU. See the [protocol, baseline audit and result definitions](INSTANCE_POOLING.md). The [small published tables](../results/instance_pooling/) suffice to rebuild the report.

Run `python -m introcv.selective_inspection` to reproduce both detectors’ selective-review tables from the released image-level scores. The [protocol](SELECTIVE_INSPECTION_PROTOCOL.md) defines the frozen band factors, matched-workload control and paired image bootstrap. This analysis requires NumPy and pandas; it does not perform model inference.

The [paired blur study](FIVE_VIEW_BLUR.md) scores each test photograph with the global and five-view detectors. To repeat inference on one CUDA GPU, use a fresh output directory. An interrupted run can resume from completed categories in that directory. The second command scores the same held-out normal calibration images under blur. Both commands use the pinned weights and manifest splits from setup.

```bash
out="${CV_STORAGE:-artifacts}/crop_blur"
python -m introcv.study_crop_blur --output "$out"
python -m introcv.study_crop_blur --matched-calibration --output "$out"
python -m introcv.analyze_crop_blur_sizes --scores-dir "$out"
python -m introcv.plot_crop_blur --results "$out"
```

To check the [released scores and tables](../results/crop_blur/README.md) without GPU inference, run the following from the repository root in the configured environment. The first command checks the primary score files against their recorded checksums and reproduces the ranking, error-rate and archive-comparison tables. The second pairs each test ID to its size annotation and evaluates the two calibrations on identical blurred test scores.

```bash
python -m introcv.study_crop_blur --summarize-only --output results/crop_blur
python -m introcv.analyze_crop_blur_sizes
python -m introcv.plot_crop_blur
```

To repeat the paired runtime measurement after GPU setup, run `python -m introcv.benchmark_inspection --output artifacts/inspection_runtime` from the project root. The measured scope starts at the image file and ends at the final score and pixel map. The [benchmark record](../results/inspection_runtime/README.md) gives the exact sample, warm-ups, hardware, peak-memory definition and comparison against archived predictions.

## Report-only checkout

Open the [report](../report/main.pdf), [casebook](../results/final_visuals/Final_Visual_Casebook.pdf), and published tables directly. With pandas and matplotlib installed, the following commands rebuild the source from those tables and compile the PDF. Model weights, original VisA images, and the GPU runtime are unnecessary for this step.

```bash
python -m introcv.build_final_report
SOURCE_DATE_EPOCH=0 tectonic report/main.tex
```

For typesetting alone, the second command uses the committed LaTeX source and figures. The [demo instructions](../assets/demo/README.md) describe live inspection and reproducing the demonstration package.

Rebuild the English pipeline PDF and PNG with `python -m introcv.plot_inspection_pipeline`. The default uses the four published panels from VisA cashew 084 and normal reference 403. Pass `--from-cache` to re-read the original images and archived crop prediction, or `--output inspection.svg` to export editable SVG text.
