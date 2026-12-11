# Geometry branches across segmentation backbones

One training implementation is provided for each of VM-UNet, S2DENet and
ResNet34-FPN. These RTX 4090 experiments train the backbone and the original
16-query, six-parameter geometry branch jointly from random initialization.
The geometry renderer and residual refinement are retained.

## Environment

The recorded environment used Python with PyTorch 2.6.0 / CUDA 11.8, NumPy 1.26.4
and SciPy 1.15.3. Install OpenCV for input and geometry targets. VM-UNet additionally
requires mamba-ssm 2.2.5 and its CUDA selective-scan implementation; S2DENet needs
einops 0.8.1; ResNet34-FPN needs segmentation-models-pytorch 0.5.0 and timm 1.0.15.
Choose the matching CUDA PyTorch build before installing these dependencies.

## Data and training

Run from the repository root. Use 512 × 512 grayscale PNGs and binary masks
encoded as 0/1, with matching filenames under `train/images`, `train/masks`,
`val/images`, and `val/masks`. Geometry metadata is generated from the
training and validation masks.

```bash
python tools/train.py proposed_vm_unet
python tools/train.py proposed_s2denet
python tools/train.py proposed_resnet34_fpn
```

Each folder includes a `prepare.py` for geometry metadata. Training uses
AdamW with a learning rate and weight decay of 1e-4, 10 warmup epochs, and up to
600 epochs. All three trainers validate every epoch with a batch size of 4 and
stop after 10 epochs without improvement in validation mean Dice. Model-specific geometry loss schedules
and residual coefficients are preserved in the respective code/configuration.
The `vm_unet_v2` model identifier is retained for compatibility with the
upstream architecture registry and existing checkpoint configurations.

## Loading for inference

Supply a grayscale float tensor of shape B × 1 × 512 × 512 with pixel values divided by 255. The adapter applies model-specific normalization.
Run Python with the selected model folder on `sys.path` (or from that folder):

```python
import torch
from models import build_model

checkpoint = torch.load("best.pth", map_location="cpu", weights_only=True)
config = checkpoint["config"]
model = build_model(config["model"])
model.load_state_dict(checkpoint["model"], strict=True)
model.alpha = config["C"]
model.eval()
with torch.inference_mode():
    prediction = model(image)["logits"].float().sigmoid() > 0.5
```

Move both model and input to CUDA for VM-UNet's selective scan. Evaluate the
validation-selected checkpoint using the chosen inference precision.

## Attribution

VM-UNet implementation is adapted from APRIL-MedSeg; its license is retained at
`vm_unet/vendor/LICENSE.april_medseg`. S2DENet retains its source headers and MIT
license at `s2denet/vendor/S2DENet_LICENSE`. ResNet34-FPN is instantiated through
segmentation-models-pytorch with `encoder_weights=None`.
