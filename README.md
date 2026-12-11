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

The clinical dataset contains 34,221 physician-annotated frames from 252 patients. The patient-disjoint training, validation and test sets contain 27,814, 3,691 and 2,716 frames from 202, 25 and 25 patients, respectively. [Dataset DOI](https://doi.org/10.5281/zenodo.24370395).

The [weight collection](https://huggingface.co/THA-zhang/LUSBench_Bline_Weights/tree/main) contains 40 models. Training settings are listed in [configs/Model_Configuration.csv](configs/Model_Configuration.csv).

## Training and evaluation

Run from the repository root using Python 3.11 and CUDA. Place the dataset under `data/Size_512/{train,val,test}/{images,masks}` with matching PNG filenames. Train B-GeoNet or evaluate its published weights:

```bash
python -m pip install -r requirements.txt
python tools/train.py bgeonet
python tools/evaluate.py bgeonet
```

For U-Net:

```bash
python -m pip install -r requirements-benchmark.txt
git clone https://github.com/juntaoJianggavin/APRIL-MedSeg.git third_party/april_medseg
python tools/train.py monai_unet
python tools/evaluate.py monai_unet
```

Evaluation downloads the selected published weights on first use and writes per-image and aggregate results under `outputs/`.
