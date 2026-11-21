# Preregistered experiment protocol

Authors: Jia Zheng, Hanting Wang.

- Official VisA 1-class train/test split, all twelve categories. The original test set is preserved.
- Shuffle normal training records with NumPy Generator seed 3407, independently per category.
- Reserve the last 64 normal training images exclusively for calibration. No test labels enter fitting, reference selection or threshold selection.
- For shot k and reference seed s in {0,1,2}, select normal reference pool indices [s*k:(s+1)*k]. This uses the upstream deterministic block selection after randomizing the training order, and records all source identities.
- Input geometry: RGB square 448 x 448 for every method. Each pretrained backbone retains its documented channel normalization. Pixel evaluation: 256 x 256; nearest-neighbor resizing for binary masks, bilinear for scores. This is a controlled course adaptation, not a paper-identical reproduction protocol.
- AnomalyDINO: frozen official DINOv2 ViT-S/14, last-block normalized tokens, eight reference rotations, official test-image PCA masking, cosine 1-nearest-neighbor, mean of the largest 1% patch distances for image detection.
- Aggregation rounds the 1% tail size up uniformly in this evaluator (11 of 1024 patches). Upstream `mean_top1p` rounds down (10 patches). Together with square geometry and the shared pixel resolution, this is a disclosed adaptation; do not claim paper-identical scores. The reference count excludes the separate, explicitly reported 64-image normal calibration budget.
- Primary reproduction: 1/2/4/8-shot, seeds 0/1/2, all twelve categories.
- Template and autoencoder: 8-shot, the same three seed reference selections, same calibration and test images. Autoencoder uses 300 Adam updates and only normal reference images. It is a deliberately small few-shot reconstruction baseline, not an architecture search.
- AnomalyCLIP: official released `9_12_4_multiscale_visa/epoch_15.pth` (the checkpoint designated to test on VisA, trained on MVTec AD), frozen inference, feature layer 24, prompt dimensions from official test.sh. Zero-shot means no target-category model training; use of normal target calibration is reported separately.
- Extensions are fixed before test evaluation: random 25% memory; projected greedy k-center with at most 2048 vectors; average L2-normalized layers 4/8/12; masking and rotation ablations. All 8-shot, three reference seeds, twelve categories. No claim of methodological novelty; these are controlled explorations.
- Robustness: the six mandatory categories, 8-shot seed 0, brightness x0.65 and Gaussian blur sigma 1.5. Test labels and masks remain unchanged. Thresholds use the clean normal calibration set, to reveal deployment shift.
- Additional exploratory image-score fusion: fix equal weights for normal-mean/std-normalized DINO and CLIP image scores before inspecting AnomalyCLIP test results. Use the same normal calibration identities. Retain DINO's pixel maps unchanged and report this explicitly. No weight search or test-label tuning. This combines two backbones and has an additional compute cost.
- Image threshold: finite-sample corrected normal 95th percentile, prediction `score > threshold`. Pixel threshold: 99.5th percentile of normal calibration pixels. Nominal 5% image false-positive rate is not a guarantee under distribution shift.
- Metrics: image AUROC/AP; pixel AUROC/AP; normalized AUPRO over FPR [0,0.30] with four-connected components and 4096 score bins; observed test FPR/FNR; mean/std over reference seeds. AUPRO binning is explicitly reported.
- Efficiency: feature extraction and cached scoring measured separately, including PCA masking, memory construction, bank size, and peak allocated CUDA memory. Parallel results are throughput measurements, not isolated hardware benchmarks.
- Main comparison uses paired category/seed results. A posteriori best test result will be labeled exploratory; it will not be represented as independently validated superiority.

## Final follow-up experiments

The six-category shift test above is the original protocol. The Final report extends it to 12 categories and three reference selections with the original clean thresholds, and studies fixed overlapping query crops with matched normal reference views. The category groups, perturbations and coverage are recorded in [the domain protocol](../results/domain_robustness/protocol.json). The [Final analysis protocol](../results/final_visuals/analysis_protocol.json) defines calibration-budget resampling, size bins and case selection.
