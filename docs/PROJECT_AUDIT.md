# Project changes and course requirements

This record compares the original GitHub project with the follow-up work and checks the Spring 2027 AIAA 3201 Project 2 brief, especially the submission requirements in §2 and the evaluation requirements in §6.2. External submission status was checked against the available evidence on December 9, 2026.

## What changed

| Version | Contribution | Evidence |
| --- | --- | --- |
| Original project | Twelve-category VisA benchmark, classical and reconstruction baselines, AnomalyDINO and AnomalyCLIP, a five-view detector with matching crop references, bank ablations, global brightness/blur tests, efficiency measurements, case gallery and image-inspection demo. The three-selection five-view AUROC of 93.99% and global AUROC of 92.72% were already reported here. | [Original README at f8e6a06](https://github.com/JiaaZheng/IntroCV/blob/f8e6a06/README.md) |
| PR #1 | Redrew the English pipeline around a scored cashew example, exposed the figure generator and revised the manuscript. Added spatial pooling on four multiple-instance products and selective review on the released clean scores, with scripts, protocols and results. | [Merged PR #1](https://github.com/JiaaZheng/IntroCV/pull/1) · [Pooling](INSTANCE_POOLING.md) · [Selective review](../results/selective_inspection/README.md) |
| PR #2 | Paired clean and blurred versions of the same 2,162 test images for both detectors. Added a blurred-normal calibration control, defect-size and category breakdowns, per-image scores, replay checks and the blur table (Table 6 in that revision). These follow-ups use reference selection 0. | [Merged PR #2](https://github.com/JiaaZheng/IntroCV/pull/2) · [Blur study](../results/crop_blur/README.md) |
| Requirements audit | Made timing boundaries, peak memory and method-specific preprocessing explicit. Ran both detectors on the same cashew images from decode to the final map. Packaged the demo and six examples for submission. | [Report](../report/main.pdf) · [Paired runtime measurements](../results/inspection_runtime/README.md) · [Demo ZIP](../anomaly_demo.zip) |

The [file-by-file diff from the original through PR #2](https://github.com/JiaaZheng/IntroCV/compare/f8e6a06...a6cac0f) includes the figure-generation code and experiment entry points. The follow-ups measure the original detectors and alternative operating rules. The interactive demo uses the original global detector.

## Evidence against the brief

| Requirement | What to inspect |
| --- | --- |
| CVPR paper, 6–8 pages excluding references, two authors, public-repository link at the end of the abstract | The seven-page [PDF](../report/main.pdf) includes main text through page 7, names both authors, uses camera-ready CVPR formatting, and prints the GitHub URL at the end of the abstract. Repository visibility is a separate submission item below. |
| Related work, method, experiments, limitations and future work | All ten recommended papers are cited. The manuscript includes the pipeline, ablations, quantitative comparisons, successes and failures, and discusses validation on independent batches, reviewer accuracy and latency. [Manuscript source](../report/main.tex) · [Bibliography](../report/references.bib) |
| Parts 1, 2 and 3 | ECC/template and normal-only autoencoder baselines; frozen DINOv2 patch retrieval and a released AnomalyCLIP checkpoint; matched local views and bank controls, compression, and robustness studies. The brief permits a choice of Part 3 directions. [Experiment protocol](PROTOCOL.md) · [Verified configurations](../results/final_visuals/final_study_audit.json) |
| Required six categories and three reference selections at each of 1, 2, 4 and 8 shots | The primary DINO study covers all 12 categories. Figure 2 and the `mandatory6` and `all12` rows report the two scopes. Each required shot count has a category-mean result and a standard deviation over three selections. [Aggregate metrics](../results/summary.csv) · [Per-category records](../results/per_category.csv) |
| Image and pixel metrics, normal-only calibration | Image AUROC, AP, FPR and FNR; pixel AUROC, AP and AUPRO with four-connected components integrated to 0.30 FPR. Sixty-four separate normal training images per class set the thresholds. [Protocol](PROTOCOL.md) · [Evaluator](../introcv/common.py) |
| Fair comparisons, runtime, peak GPU memory and bank size | The report identifies common splits, image geometry and evaluation, backbone-specific normalization, the additional four input views, and test-time scoring and map operations. The archived baseline, retrieval and crop measurements have different timer boundaries. [Per-run measurements](../results/all_runs.csv) · [Isolated retrieval](../results/isolated_efficiency.json) · [Incremental crop measurements](../results/final_visuals/crop_runtime.csv) |
| Input, ground truth, heatmap, thresholded mask and at least 20 categorized errors | The 48-case gallery includes 24 distinct errors (11 false alarms, 13 misses), with observations and plausible mechanisms. A separate 32-entry catalog groups errors by failure type. [Gallery](../results/final_visuals/index.html) · [Reviewed notes](../results/final_visuals/reviewed_notes.json) · [Failure categories](../results/failure_catalog.json) |
| Reproducible code, dependencies, data, model weights and commands | The README and reproduction guide cover environment setup, official data and weight retrieval, running the methods, recomputing summaries and rebuilding the report. [Reproduction guide](REPRODUCIBILITY.md) · [Pinned sources and checksums](../configs/provenance.json) · [Third-party notices](../THIRD_PARTY_NOTICES.txt) |
| Demo with score, OK/NG and heatmap | The ZIP contains the 30-second recording and six input/heatmap/prediction examples. The demo guide covers both offline playback and interactive inspection. [Submission ZIP](../anomaly_demo.zip) · [Demo guide](../assets/demo/README.md) |

The fairness controls apply to the source images, splits, 448 × 448 geometry per view and 256 × 256 pixel evaluation. The methods deliberately differ in reference count (zero for AnomalyCLIP), pretrained channel normalization, and number of query views. The four detector families use the common evaluator. The score-fusion runner calls the same scikit-learn image metrics on combined scores and inherits DINO's pixel results. Section 3 describes registration, masking, smoothing, pooling, crop-map projection and fusion. The [paired runtime test](../results/inspection_runtime/README.md) measures both full paths on the same eight images and GPU. Timing for the combined DINO–CLIP pipeline is unavailable.

## External submission status

| Course requirement | Status on December 9 |
| --- | --- |
| Public GitHub repository | **Open.** GitHub's authenticated repository metadata reported `visibility: private`. The account used for this audit has push access and lacks repository-admin access. An administrator must make the intended submission repository public, or the authors can supply a public repository and update the abstract URL. |
| arXiv submission and Canvas title page | **Unverified.** The project records contain no arXiv identifier for this manuscript. The authors need the assigned identifier on page 1 of the Canvas PDF. |
| Canvas delivery | **Unverified.** The deliverables are the report PDF with its arXiv identifier and the demo ZIP. An upload receipt or Canvas submission record establishes delivery. |
