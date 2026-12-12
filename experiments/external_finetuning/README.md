# External fine-tuning of USFM

The binary USFM checkpoint is fine-tuned for three epochs on 300 source training images and 30 images from each external dataset. The fixed image and mask paths are in [split.csv](split.csv). Training uses AdamW with a learning rate of 0.000003 and weight decay of 0.0001. Source examples receive twice the segmentation loss weight of external examples. The source checkpoint supplies soft targets for the source examples. Batch normalization statistics are frozen.

Run from the repository root in the USFM environment. Create `roots.json` with the local directories against which the paths in `split.csv` resolve. For example:

```json
{
  "own_train": "data/bline/train",
  "v6_test": "data/bline/test",
  "Howell": "data/Howell",
  "POCUS": "data/POCUS",
  "lus_bald": "data/lus_bald",
  "lungus_ab": "data/lungus_ab"
}
```

```bash
hf download THA-zhang/LUSBench_Bline_Weights Foundation/usfm.pth --local-dir weights
python -m experiments.external_finetuning.usfm --roots roots.json --checkpoint weights/Foundation/usfm.pth --output outputs/usfm_epoch3
```

The output contains the epoch-three checkpoint, per-image results and a summary for each evaluation set. Dice and IoU are averaged per image with population standard deviations. Region-level precision, recall and F1 use pooled one-to-one matches at IoU > 0.2.
