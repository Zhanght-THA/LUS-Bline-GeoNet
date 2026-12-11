# B-GeoNet

B-GeoNet segments B-lines in 512 × 512 lung ultrasound frames. A Rolling-UNet backbone supplies pixel features. Each of 16 queries predicts two endpoints, two widths and a presence score. A differentiable renderer turns these predictions into a spatial prior for residual refinement (2,599,897 parameters).

```mermaid
flowchart LR
    I[Ultrasound frame] --> R[Rolling-UNet]
    R --> P[Pixel prediction]
    R --> Q[16 geometry queries]
    Q --> G[Rendered spatial prior]
    R --> F[Residual refinement]
    P --> F
    G --> F
    F --> M[B-line mask]
```

## Dataset and weights

The clinical dataset contains 34,221 physician-annotated frames from 252 patients. The patient-disjoint training, validation and test sets contain 27,814, 3,691 and 2,716 frames from 202, 25 and 25 patients, respectively. [Dataset DOI](https://doi.org/10.5281/zenodo.24370395) (public record pending).

The [weight collection](https://huggingface.co/THA-zhang/LUSBench_Bline_Weights/tree/main) contains 36 baseline checkpoints, [B-GeoNet](https://huggingface.co/THA-zhang/LUSBench_Bline_Weights/blob/main/Proposed/B-GeoNet.pth) and three geometry-enhanced variants. Use the [checkpoint manifest](https://huggingface.co/THA-zhang/LUSBench_Bline_Weights/blob/main/manifest.json) and [model configurations](Model_Configuration.csv) to identify the corresponding files and training settings.

## Training and evaluation

Install the dependencies for your model using the [benchmark guide](docs/benchmark.md). Place paired images and binary masks with matching filenames under `data/Size_512/{train,val,test}/{images,masks}`. To train B-GeoNet:

```bash
python -m bgeonet.prepare data/Size_512 outputs/geometry.json
python -m bgeonet.train --root data/Size_512 --metadata outputs/geometry.json --output outputs/bgeonet
```

For a baseline, use its family training entry point. For example, to train and evaluate U-Net:

```bash
python -m experiments.monai.train_512 --april-root third_party/april_medseg --data-root data/Size_512 --output-dir outputs/monai --models monai_unet --run-mode formal
python -m benchmarks.evaluate --model monai_unet --checkpoint weights/CNN/monai_unet.pth --images data/Size_512/test/images --masks data/Size_512/test/masks --output outputs/unet_test
```

Set `--checkpoint` to the downloaded or validation-selected weights. For B-GeoNet, use `--model bgeonet`. New training runs draw a random seed by default. The configuration table lists archived seeds where available. [Architecture](docs/architecture.md) · [Evaluation protocol](docs/protocol.md) · [Geometry variants](experiments/cross_model_geometry/README.md)
