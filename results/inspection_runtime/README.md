# Single-image inference cost

We timed the two detectors on the same eight clean-input cashew test photographs. The first four normal and first four defective images in the published manifest were interleaved. Both detectors used the same eight reference images from selection 0, FP32 DINOv2 ViT-S/14 and 448 × 448 inputs per view.

| Detector | Read and prepare views (ms) | Encoder (ms) | Mask, retrieval and image score (ms) | Pixel map (ms) | Total (ms) | Peak GPU allocation (MiB) | Resident banks (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global | 23.47 | 18.35 | 17.99 | 7.33 | 67.14 | 210.22 | 96 |
| Five views | 44.50 | 63.65 | 82.15 | 36.58 | 226.88 | 774.85 | 576 |

Each call opens one image file and returns an image score and a 256 × 256 FP32 anomaly map. The five-view call batches the five views of that image in the encoder. Its local maps are smoothed, projected and merged with the global map by a pixelwise maximum. The 576 MiB total comprises a 96 MiB global bank and a separately allocated 480 MiB expanded bank that includes global and crop descriptors.

Each detector received two warm-up calls, followed by three passes over the eight images. Times are means over 24 calls per detector, synchronized at stage boundaries. Peak GPU allocation is the maximum PyTorch CUDA allocation across those calls, including the resident encoder, banks and query tensors. The scope excludes reference construction, calibration, the CUDA context, allocator-reserved unused memory, thresholding, UI rendering and file output. The run used an RTX 4060 Laptop GPU with two CPU threads for PyTorch, OpenCV and numerical thread pools. The five-view measurements ran first. Timing includes ordinary OS file caching.

Across all calls, the maximum absolute difference from the released clean image scores was 1.2 × 10⁻⁷. The maximum global heatmap value differed by at most 0.00021 from the archived FP16 display-map maximum. Both methods produced finite 256 × 256 maps. On each image the five-view map retained at least the global response at every pixel within a tolerance of 0.0001.

After the standard project setup, run `python -m introcv.benchmark_inspection --output artifacts/inspection_runtime`. The script accepts explicit paths to the VisA root, pinned upstream repositories and weights. [Individual measurements](measurements.csv) · [Summary](summary.csv) · [Runtime and reference identities](run.json) · [Benchmark source](../../introcv/benchmark_inspection.py)
