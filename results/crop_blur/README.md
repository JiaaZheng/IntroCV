# Five-view inspection under synthetic blur

We scored 2,162 VisA test photographs twice, first as released and then after Gaussian smoothing at native resolution. The global detector inspects the whole frame. The five-view detector adds four overlapping crops from the same frame. Both use the same eight clean reference images per category from selection 0.

## Image-level results

With clean calibration, the five-view detector's false-alarm rate changed from **4.02%** on clean inputs to **26.65%** under blur. Calibrating it on blurred versions of the same 64 held-out normals per category brought that rate to **3.47%**, with **452** missed defects compared with **198** before recalibration. The two blur rows for each detector apply different cutoffs to identical test scores, so AUROC and average precision (AP) stay fixed.

Rates and ranking metrics are percentages averaged equally over 12 categories. Counts pool all 962 normal and 1,200 defective test images.

| Detector | Test images | Calibration normals | AUROC | AP | False alarms (%) | Misses (%) | False alarms (n) | Misses (n) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Global | Clean | Clean | 92.54 | 93.46 | 4.13 | 31.67 | 40 | 380 |
| Global | Blurred | Clean | 91.96 | 92.81 | 9.27 | 25.58 | 82 | 307 |
| Global | Blurred | Blurred | 91.96 | 92.81 | 4.44 | 31.42 | 45 | 377 |
| Five-view | Clean | Clean | 94.10 | 94.53 | 4.02 | 26.08 | 40 | 313 |
| Five-view | Blurred | Clean | 89.36 | 90.15 | 26.65 | 16.50 | 256 | 198 |
| Five-view | Blurred | Blurred | 89.36 | 90.15 | 3.47 | 37.67 | 34 | 452 |

At the clean cutoffs, adding crops on blurred images recovered **152** defects missed by the global detector and introduced **43** new misses. It cleared **29** of the global detector's false alarms and introduced **203**. [Paired counts](paired_summary.csv) · [Four-category multiple-instance subgroup](summary.csv) · [All category-specific cutoffs and counts](matched_calibration_by_category.csv)

The largest rise in five-view false alarms occurred on **macaroni1**. Of its 100 normal images, the detector flagged 5 on clean input and 96 under blur at the same cutoff. With matched calibration it flagged 3, while missing 96 of 100 defects.

![False-alarm and miss rates by category for five-view inspection, comparing clean input with blur under clean or matched calibration](five_view_operating_points.png)

## Which defect sizes were detected?

Each cell counts detected defects at the clean cutoff. Area is the annotated fraction of the 256 × 256 evaluation mask. Each pair of columns compares the same test images.

| Defect area | Defects | Global, clean | Five-view, clean | Global, blur | Five-view, blur |
| --- | ---: | ---: | ---: | ---: | ---: |
| ≤0.1% | 372 | 185 | 198 | 244 | 277 |
| >0.1–0.5% | 550 | 375 | 428 | 391 | 466 |
| >0.5–2% | 186 | 172 | 176 | 171 | 173 |
| >2% | 92 | 88 | 85 | 87 | 86 |

The four multiple-instance categories contain no defects in the largest bin. Their recall for that bin is undefined. [Recall by size and subgroup](size_recall.csv) · [Defects gained and lost by adding crops](size_model_transitions.csv) · [Decisions changed by blur](blur_decision_changes.csv)

## Reproduction and scope

Each category's `*_scores.csv` contains clean calibration scores and three test conditions. The historical control blurs only the resized global image. Each `*_blur_calibration.csv` contains the 64 blurred normals used for the second cutoff. The adjacent run records identify the reference images, weights, upstream implementations, runtime and file checksums. The recorded `repo_commit` identifies the base checkout. The released [inference and replay script](../../introcv/study_crop_blur.py) has SHA-256 `712088fb1a5f7561d8dd0ae30491061dabe56d4b732779104e03073d6fcb1f74` with LF line endings.

Against the archived clean decisions, the paired rerun changes 1 of 2,162 decisions for the global detector and 1 of 2,162 for five views. For the historical global blur control, the largest absolute category AUROC difference is 0.04 percentage points. All clean-to-blur comparisons above use scores from the paired rerun. [Archive comparisons](parity.csv)

The study covers one synthetic blur strength and one reference selection. It evaluates image-level rejection on VisA. Optical defocus, performance on new production lots and localization under blur require separate measurements. [Protocol](../../docs/FIVE_VIEW_BLUR.md) · [GPU and score-only reproduction commands](../../docs/REPRODUCIBILITY.md#follow-up-studies)
