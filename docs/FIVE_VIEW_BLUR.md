# Matched blur stress test for global and five-view inspection

## Question and scope

Does the benefit of matching crops against normal crop descriptors persist when blur affects the whole photograph? Both detectors use reference selection 0 on all 12 VisA categories, with the four multiple-instance categories as a prespecified subgroup. They share eight clean references and 64 separate normal calibration images per category. The paired test set contains 2,162 images, including 1,200 defects. The primary comparison keeps the banks and calibration fixed. A second pass tests whether recalibrating on blurred normals changes the operating point.

## Paired conditions

- **Clean.** Decode the original RGB photograph. Score its global view and four overlapping crops according to the published five-view protocol.
- **Native-image blur.** Apply one Gaussian blur to the decoded image before extracting any view. For an image of width *W* and height *H*, use horizontal and vertical standard deviations of 1.5 × *W*/448 and 1.5 × *H*/448 native pixels. After resizing, the standard deviation is approximately 1.5 pixels in the global view and 2.5 pixels in a crop. Both detectors see views of the same blurred photograph.
- **Historical global control.** Separately apply the original stress test's blur after resizing the global image to 448 pixels. Compare this arm against the archived global blur metrics to check reproduction. Keep it separate from the native-image comparison.

Recompute the global PCA foreground mask from each condition's global descriptors and project it into the four crops. Use the original normal banks and scoring rule for each branch. In the full detector the global branch searches the global bank, and the crop branches search the expanded bank. Each model and category has one image threshold: the 62nd smallest of its 64 regenerated clean-normal calibration scores. Freeze that threshold for all conditions. A strict exceedance gives an anomaly decision.

## Measurements fixed before analysis

Report paired clean and native-blur image AUROC, AP, false-positive rate and false-negative rate for both detectors. Macro averages weight categories equally. Retain per-category rates and the numbers of original misses and false alarms corrected or introduced. Compare both regenerated clean arms against the archived clean decisions, and use the same local rerun for comparisons between test conditions.

For defects, join the published 256-pixel mask-area annotations by test image ID. Pool defect recall in the four original area bins (up to 0.1%, over 0.1% through 0.5%, over 0.5% through 2%, and over 2%). Report all bins, sample counts and paired changes for the full set and multiple-instance subgroup. Ground truth is used only for evaluation.

The study evaluates image-level decisions at one perturbation severity and one reference selection. It does not estimate performance on real camera defocus, new production lots or the accuracy of pixel localization under blur.

## Condition-matched calibration control

Before inspecting the new test-condition results, we specified a second calibration pass. Blur the same 64 independent normal calibration images per category at the fixed native-image severity. Set each detector's cutoff to the 62nd ordered score from these transformed normals. Apply it to the **same blurred test scores** as the primary comparison. Only the threshold changes; image rankings are identical. Record FPR and FNR under both cutoffs. This control assumes the imaging condition is known and representative normal calibration images are available. The primary fixed-clean-threshold results remain the measure of unanticipated shift.
