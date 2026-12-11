# B-GeoNet architecture and training objective

## Dense prediction and geometric queries

Rolling-UNet-S encodes a grayscale ultrasound frame into 256-channel features. Its decoder predicts pixel logits $Z_{\mathrm{pix}}$ and an eight-channel feature map, which an adapter projects to 32 channels for refinement. The backbone has 1.78 million parameters and B-GeoNet has 2.60 million.

Sixteen learnable queries attend to the encoder features. Each query predicts a B-line presence score $s_k$ and six geometric parameters:

$$
\mathbf z_k=(x_{k,0},y_{k,0},x_{k,1},y_{k,1},w_{k,0},w_{k,1}).
$$

The first two coordinate pairs locate the endpoints of the strip axis. The two widths are measured perpendicular to the axis at those endpoints. Linear interpolation between the widths lets each strip widen or narrow along its length.

## Differentiable rendering and refinement

Sigmoid functions soften the two ends and lateral edges of each strip, producing a mask $R_k$ with boundary softness controlled by a fixed parameter $\tau$. The presence scores weight the strips in the geometric prior:

$$
G(x)=1-\prod_{k=1}^{16}\bigl[1-s_k R_k(x)\bigr].
$$

After resizing $G$ to the output resolution, the refinement block concatenates the projected decoder features $F$, the pixel probabilities, and the prior. It predicts a correction to the pixel logits:

$$
Z=Z_{\mathrm{pix}}+r_\theta\bigl([F,\sigma(Z_{\mathrm{pix}}),G]\bigr).
$$

The final B-line probability map is $\sigma(Z)$.

## Training objective

$$
\mathcal L=\mathcal L_{\mathrm{Dice}}+\alpha\mathcal L_{\mathrm{BCE}}+\beta\mathcal L_{\mathrm{aux}},\qquad \alpha=0.5,\quad \beta=0.25.
$$

Dice loss and binary cross-entropy supervise the final mask. Auxiliary supervision covers the pixel branch, agreement between rendered strips and target masks, regression of geometric parameters, and B-line presence. Queries are matched to target regions, and target-reliability indicators determine which geometric targets contribute to supervision.

Training uses AdamW, learning rate and weight decay 1e-4, ten warmup epochs, cosine scheduling, batch 32, BF16, a randomly drawn training seed, and gradient clipping at norm 1. The highest image-mean validation Dice selects the checkpoint; patience is ten epochs, with a maximum of 600 epochs. During augmentation, the same horizontal flip is applied to the image, mask and geometric targets.

## Inference implementation

Channel-dependent circular shifts use gather operations. Coordinate grids are device-local FP32 buffers. The runtime compiles the rasterizer and fusion head, uses channels-last weights, and captures fixed-shape execution in a CUDA Graph. The returned probability map shares a reusable buffer; clone it when retaining results across calls.
