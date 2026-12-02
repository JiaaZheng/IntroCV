# Spatial pooling on multiple-instance products

This follow-up evaluates how a global anomaly map becomes an image-level decision. It covers the four categories in the report's **Multiple instances** group: candle, capsules, macaroni1 and macaroni2. Each category uses all original clean test images, all three 8-reference selections and 64 independent normal calibration images. The category group was fixed by the existing report. Capsules seed 0 served as the exploratory pilot. It is included once in the group results.

## Scoring and calibration

All three scoring rules see the same 32 × 32 FP32 grid from frozen DINOv2 ViT-S/14, eight rotations per reference, cosine 1-nearest neighbor and the original upstream PCA foreground mask. Background patch scores are zero. Raw VisA images are decoded at native resolution before the common 448 × 448 resize. Code revisions and weight hashes are checked against the repository provenance file before inference.

- **Global top-11** averages the largest 11 of the 1,024 patch values.
- **Local 2 × 2** averages each four-patch square with unit stride, then uses the largest window mean.
- **Component tail** finds 4-connected components of the PCA foreground mask. Within each component of at least four patches it averages its largest 1% of scores, rounded up. It uses the highest retained component score and falls back to global top-11 if no component qualifies. These components act as proxies for object instances.

Each method uses its own 62nd-smallest score from the 64 original normal calibration images. Scores strictly above that threshold trigger a positive prediction. All pooling rules and component cutoffs were fixed before the capsules pilot. The expansion kept them fixed. Pixel scores are shared across methods. The experiment changes the image score and calibration threshold only.

## Observed results

The four categories contributed 760 unique test images and 256 held-out normal calibration images. Every test image was scored with three reference banks. The table reports equally weighted category and seed means in percent.

| Image pooling | Image AUROC | Image AP | False alarm rate | Miss rate |
| --- | ---: | ---: | ---: | ---: |
| Global top-11 | 89.799 | 90.290 | 4.500 | 41.000 |
| Local 2 × 2 | 90.465 | 91.411 | 2.861 | 44.250 |
| Component tail | 90.019 | 91.026 | 4.222 | 41.583 |

Local windows corrected 35 previous false alarms and introduced 16. They recovered 57 previous misses and introduced 96. Component pooling corrected 17 previous false alarms, introduced 11, recovered 57 previous misses and introduced 64. These counts span 2,280 paired image–seed decisions. At the calibrated operating point, both new rules yielded fewer false alarms and more misses.

Component masks yielded at least two retained regions in 200/200 candle images, 13/160 capsules images, 65/200 macaroni1 images and 39/200 macaroni2 images. Median counts were two for candle and one for each other category. The component miss rate averaged 46.67% for macaroni1 against the baseline's 57.33%. For macaroni2 it averaged 80.67% against 68.67%. Group means therefore hide opposing category-level effects.

The rerun matched 759 of the 760 individual seed-0 decisions available in the release. Across all 12 category/seed pairs, 10 matched both published error counts. For candle seed 2 the rerun had one extra false alarm and one fewer miss. For macaroni1 seed 0 it had one extra miss. The largest absolute difference in category/seed AUROC was 0.16 percentage points. All candidate comparisons use the same locally regenerated baseline. Inference and scoring took 162 seconds on a laptop RTX 4060, measured after module imports. This is descriptive batch runtime.

## Reproduce

From the IntroCV root after preparing dependencies, weights, pinned source and data as in [the original instructions](REPRODUCIBILITY.md):

```bash
.venv/bin/python -m introcv.study_instance_pooling
```

Defaults read input files from the original project layout, read published baseline scores and metrics from `results/final_visuals`, and write to `$CV_STORAGE/multi_instance_pooling` (or `artifacts/multi_instance_pooling` when unset). The command accepts `--visa`, `--dino-source`, `--weights`, `--published-dir`, and `--output` for alternative local locations. It processes one category at a time with four frames per encoder batch, computing query embeddings and PCA masks once per image and reusing them across three reference banks. The code recomputes the maps on a single local GPU.

To rebuild the paper from a fresh set of pooling measurements, pass `--output results/instance_pooling` and run `python -m introcv.build_final_report`. This replaces the published pooling tables in the current checkout.

## Reading the results

- `summary.csv` contains the mean of the four equally weighted categories within each reference seed, then the mean and sample standard deviation of the three seed-level values. Standard deviations describe sensitivity to reference choice on the same fixed test set.
- `category_seed_metrics.csv` provides all operating points and transitions versus the rerun baseline. Repaired/introduced totals count image–seed decisions. A given test image contributes once per seed.
- `component_coverage.csv` counts each unique test or calibration image once because masks do not depend on the reference seed. Instance-segmentation accuracy would require object-level annotations.
- `baseline_audit.csv` compares baseline counts and ranking metrics against the released aggregate table across all runs, and compares individual scores and decisions against the released seed-0 diagnostics. FP32 math and a different runtime may produce small numerical differences.
- `scores.csv` records all images, labels, splits, three independent readouts and component counts, enabling secondary checks of every threshold and metric. `provenance.json` records reference IDs, exact upstream commits, weight SHA-256 and environment.

All results are exploratory on the previously inspected VisA test set. Repeated reference seeds use the same images. Evidence about new capture conditions, learned instance masks and production latency requires separate experiments.
