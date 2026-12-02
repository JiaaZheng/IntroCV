# Selective inspection on the unperturbed VisA test set

This study evaluates whether routing threshold-adjacent images for human review can reduce automatic errors. It uses released predictions for the same 2,162 VisA test images (1,200 anomalous and 962 normal) across 12 categories. Each model uses eight normal references, reference seed 0, and its own frozen, normal-calibrated threshold. The single-view model is the published AnomalyDINO baseline. The five-view model uses the full image and four overlapping crops with matching reference views.

For a factor *f*, automatically accept scores at or below the threshold divided by *f*, reject scores above the threshold multiplied by *f*, and route the middle interval to review. A factor of 1.00 reproduces each model's binary decisions. The five factors and the 1.20 example were fixed for the initial single-view study and carried forward to the five-view extension.

| Model | Band factor | Reviewed (%) | Auto-accepted defects (%) | Auto-rejected good items (%) | Expected auto-accepted defects with random review (%) |
|---|---:|---:|---:|---:|---:|
| Single-view | 1.00 | 0.00 | 31.58 | 4.13 | 31.58 |
| Single-view | 1.05 | 7.35 | 27.33 | 3.41 | 29.12 |
| Single-view | 1.10 | 16.07 | 20.50 | 2.13 | 25.95 |
| Single-view | 1.20 | 32.89 | 11.33 | 0.83 | 19.91 |
| Single-view | 1.50 | 69.05 | 1.00 | 0.33 | 7.13 |
| Five-view | 1.00 | 0.00 | 26.00 | 4.02 | 26.00 |
| Five-view | 1.05 | 6.62 | 22.33 | 2.94 | 24.47 |
| Five-view | 1.10 | 13.54 | 19.17 | 1.91 | 22.96 |
| Five-view | 1.20 | 26.56 | 13.00 | 0.67 | 19.68 |
| Five-view | 1.50 | 70.36 | 1.08 | 0.25 | 6.58 |

Percentages are unweighted category means. Miss rates use all anomalous images as the denominator. False-alarm rates use all normal images. The random-review comparator samples uniformly from each category at its model's observed workload. Its expected residual miss rate is calculated analytically.

At 1.20, the single-view model defers 721 images and automatically decides the remaining 67.11% on a category-macro basis. Of 379 original misses, 243 go to review and 136 are still accepted automatically. Of 40 original false alarms, 32 go to review and eight are still rejected automatically. The stratified image bootstrap gives a 95% interval of 31.12–34.77% for macro review and 9.75–13.00% for the residual automatic miss rate.

The five-view model defers 577 images at 1.20, with macro coverage of 73.44%. Of 312 original misses, 156 go to review and 156 are still accepted automatically. Again, 32 of 40 original false alarms go to review. The 95% intervals are 24.91–28.34% for macro review and 11.50–14.58% for the residual automatic miss rate. Relative to single-view at the same factor, five-view uses 6.33 percentage points less review (paired crop-minus-single difference −6.33, 95% interval −8.22 to −4.39). Its residual automatic miss rate is 1.67 points higher (paired interval −0.25 to +3.50). Because the two models place different numbers of images in the same band, these comparisons use different review workloads.

The released diagnostics cover one reference selection and unperturbed inputs. The intervals condition on the observed class balance and categories. These results quantify routing and automatic errors. Measuring errors after human review requires reviewer outcomes. A field trial could set a review budget on a held-out calibration batch and measure review accuracy, staffing load and performance under operating-condition shifts.

Reproduce from the repository root with `python -m introcv.selective_inspection`. The program writes ten operating points to `summary.csv`, 120 category-level rows to `per_category.csv`, paired rate differences to `paired_differences.csv`, and the line-ending-normalized source hash to `provenance.json`. The [study design](../../docs/SELECTIVE_INSPECTION_PROTOCOL.md) gives decision boundaries and bootstrap settings.
