# Few-shot industrial anomaly detection on VisA

**AIAA 3201 · Project 2** — Jia Zheng and Hanting Wang

Given a few defect-free examples of a product, our system scores a test image, makes an **OK/NG** decision and localizes suspicious regions. We evaluate all 12 VisA categories, comparing classical and reconstruction baselines with frozen DINOv2 patch retrieval and AnomalyCLIP. Our extension matches four overlapping crops against an expanded bank of normal views.

[Final report](report/main.pdf) · [Inspection pipeline](report/figures/inspection_pipeline.png) · [Recorded demo and example outputs](assets/demo/README.md) · [Visual casebook](results/final_visuals/Final_Visual_Casebook.pdf) · [Reproduction instructions](docs/REPRODUCIBILITY.md)

[Project changes and course requirements](docs/PROJECT_AUDIT.md) · [Download the submission demo ZIP](anomaly_demo.zip)

![Frozen patch encoder, global and crop memory banks, and image and pixel readouts for a PCB test image](report/figures/model_architecture.png)

## Results

Eight normal references and 64 additional normal calibration images are used per category in the comparison below. Entries are percentages. We average categories within each of three reference selections, then average those three results.

| Method | Image AUROC | Pixel AP | False alarm rate | Miss rate |
| --- | ---: | ---: | ---: | ---: |
| Global DINO | 92.72 | 42.80 | 5.41 | 30.14 |
| Global DINO + four crops and expanded bank | 93.99 | 45.05 | 4.89 | 25.31 |

The crop detector recovered some small defects but also introduced new misses. The [paired examples](report/figures/report_crop_pair.png) show one case of each. The [paired decisions](results/final_visuals/image_diagnostics.csv), [crop and bank comparisons](results/final_visuals/method_summary.csv) and [runtime and peak-memory measurements](results/final_visuals/crop_runtime.csv) support a closer inspection. To browse the 48 reviewed successes and failures, open the [gallery](results/final_visuals/index.html) in a browser from a local checkout.

We also tested the global baseline on single objects, multiple-instance products and circuit boards, retaining each category's clean thresholds under darkening and blur. The [domain results](results/domain_robustness/summary.csv) report AUROC, false alarms and missed defects. See the [evaluation protocol](docs/PROTOCOL.md) for splits and metrics.

## Follow-up experiments

On 2,162 paired test images from reference selection 0, five views lead on clean-input AUROC (94.10% vs. 92.54% for the whole image). After blurring the photograph before extracting any views, the whole image leads (91.96% vs. 89.36%). Recalibrating the five-view detector on blurred normals reduced false alarms from 256 to 34 of 962 normal images, while missed defects rose from 198 to 452 of 1,200. [Paired blur experiment and category-level results](results/crop_blur/README.md)

The [spatial pooling study](docs/INSTANCE_POOLING.md) reruns the global detector on four multiple-instance categories and all three reference selections. The local 2 × 2 rule lowers the macro false-alarm rate from 4.50% to 2.86%, while the miss rate rises from 41.00% to 44.25%. [Scores and paired outcomes](results/instance_pooling/) are included.

The [selective-inspection study](results/selective_inspection/README.md) compares the whole-image and five-view detectors on the same 2,162 clean test images from reference selection 0. With a fixed 1.20× review band, the five-view detector deferred 577 images. Automatically accepted defects fell from 312 to 156 of 1,200. The study reports the trade-off at all five band widths and compares each with random review at equal workload. Reviewer outcomes were unobserved.

## Run the demo

The [30-second recording](assets/demo/anomaly_demo.mp4) and six saved examples can be viewed without a GPU. The interactive demo uses the global DINO model with eight references and reference selection 0.

On a Linux machine with a CUDA-capable NVIDIA GPU, Python 3.12 and `uv`, prepare the data, official code and weights. From the project root, run the following for the cashew category:

```bash
bash scripts/bootstrap.sh
.venv/bin/python -m introcv.extract_features --categories cashew
.venv/bin/python -m introcv.run_dino --categories cashew --shots 8 --seeds 0
bash demo.sh
```

Open `http://127.0.0.1:7860`, choose **cashew** and upload an image. For a single-image check with the bundled example:

```bash
bash demo.sh --category cashew --image assets/demo/cashew_normal_input.png
```

Use the same two preparation commands with another category to enable its live inspection. A completed full experiment run prepares all categories. Data, weights and cached predictions are stored under `artifacts/`, or in the directory specified by `CV_STORAGE`.

## Reproduce the experiments and report

```bash
bash scripts/run_all.sh
bash scripts/run_final_study.sh
```

The first script runs the original baselines and comparisons across four GPUs. The second runs the crop and domain studies. With the archived predictions and feature caches already present, `bash scripts/run_final_study.sh --reuse-runs` rebuilds the analysis, figures and report.

To typeset the submitted source, run `SOURCE_DATE_EPOCH=0 tectonic report/main.tex`. To regenerate the tables and LaTeX source from the published result files first, run `python -m introcv.build_final_report` in an environment with pandas and matplotlib. Both report paths work from the files in this repository.

| Directory | Contents |
| --- | --- |
| `introcv/`, `scripts/`, `tests/` | Models, evaluation, interactive demo, experiment entry points and protocol tests |
| `configs/`, `docs/` | Image splits, pinned versions, experiment protocol and reproduction instructions |
| `results/` | Baseline evaluations, crop ablations, domain tests, per-image cases and audits |
| `report/` | Final PDF, LaTeX templates, figures and references |
| `assets/demo/` | Recorded inference, six example outputs and the demo packaging instructions |

Images and annotations are derived from VisA (Zou et al., ECCV 2022), CC BY 4.0. Dataset, model and software credits are listed in [Third-party notices](THIRD_PARTY_NOTICES.txt).
