# Evaluation protocol

For each 512 × 512 lung ultrasound test image in `test/images`, the evaluator generates a B-line segmentation mask and compares it with the physician-annotated binary mask of the same filename in `test/masks` to compute pixel-level and lesion-level metrics.

## Metrics

The 33-field summary comprises:

- Mean and population standard deviation for Dice, IoU, pixel recall, pixel precision, HD, HD95, connected-component count difference, absolute count difference and inference time.
- Empty-prediction count and rate.
- Thirteen lesion fields at strict component IoU > 0.2: GT count, prediction count, TP, FP, FN, precision, recall, F1, AP and four FROC operating points.

Components use 8-connectivity. Lesion TP uses maximum-cardinality one-to-one matching over pairs exceeding the specified IoU threshold. F1 is computed from pooled TP/FP/FN. HD and HD95 use symmetric boundary distances; an empty prediction receives a 512-pixel penalty. The B-line evaluation track requires nonempty ground truth.

## Timing

Per-case latency is measured with CUDA synchronization around a prepared-input forward pass and probability conversion. Image loading, host-to-device transfer and CPU metrics are outside this interval. CUDA Graph's static-input copy is inside it. Warmup precedes measurements. YOLO latency covers its native `predict` call.

The measured B-GeoNet deployment reference is **4.557 ± 0.016 ms/input** on an **NVIDIA GeForce RTX 4060 Ti 16 GB**, with PyTorch 2.5.1 / CUDA 12.4 (300 synchronized batch-1 runs, 512 × 512, BF16 network / FP32 raster).

Checkpoint selection and training hyperparameter selection use validation data.
