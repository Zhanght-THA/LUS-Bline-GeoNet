"""Fine-tune binary USFM and evaluate the epoch-three model on five datasets."""
import argparse
import csv
import json
import random
import secrets
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from experiments.usfm.train import MEAN, STD, USFMModel, predict, seed_everything
from evaluation.metrics.lesion_metrics import _component_data, _maximum_matches


def sample(row, roots):
    base = Path(roots[row["dataset"]])
    gray = cv2.imread(str(base / row["image"]), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(base / row["image"])
    gray = cv2.resize(gray, (512, 512)).astype(np.float32) / 255
    image = torch.from_numpy((cv2.resize(gray, (224, 224))[None] - MEAN) / STD)
    with Image.open(base / row["mask"]) as im:
        mask = np.asarray(im)
    if mask.ndim == 3:
        mask = mask[..., 0]
    truth = np.isin(mask, (4, 5)) if row["dataset"] == "Howell" else mask > 0
    return image.unsqueeze(0), truth


def logits(model, image):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        scores = predict(model, image.cuda())
    return scores[:, 1:2] - scores[:, :1]


def adapt(model, rows, roots, seed):
    samples = []
    teachers = {}
    model.eval()
    for i, row in enumerate(rows):
        image, truth = sample(row, roots)
        mask = cv2.resize(truth.astype(np.float32), (512, 512), interpolation=cv2.INTER_NEAREST)
        samples.append((image, torch.from_numpy(mask)[None, None]))
        if row["dataset"] == "own_train":
            with torch.no_grad():
                teachers[i] = logits(model, image).sigmoid().cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-6, weight_decay=1e-4)
    model.train()
    for layer in model.modules():
        if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
            layer.eval()
    for epoch in range(1, 4):
        order = list(range(len(rows)))
        random.Random(seed + epoch).shuffle(order)
        for quarter in np.array_split(order, 4):
            for offset in range(0, len(quarter), 2):
                batch = quarter[offset:offset + 2]
                source = sum(i in teachers for i in batch)
                optimizer.zero_grad(set_to_none=True)
                for i in batch:
                    image, target = samples[i]
                    target = target.cuda()
                    z = logits(model, image)
                    p = z.sigmoid()
                    dice_loss = 1 - (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
                    loss = (F.binary_cross_entropy_with_logits(z, target) + dice_loss) * (1 + int(i in teachers)) / (len(batch) + source)
                    if i in teachers:
                        t = teachers[i].cuda()
                        kl = F.binary_cross_entropy_with_logits(z, t, reduction="none") + torch.special.xlogy(t, t) + torch.special.xlogy(1-t, 1-t)
                        regions = [target > .5, target <= .5]
                        loss += 5 * torch.stack([kl[r].mean() for r in regions if r.any()]).mean() / source
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
        print(f"Finished epoch {epoch}/3", flush=True)


@torch.no_grad()
def evaluate(model, rows, roots, output):
    model.eval()
    groups = defaultdict(list)
    for row in rows:
        image, gt = sample(row, roots)
        p = logits(model, image).sigmoid()[0, 0].cpu().numpy()
        size = (gt.shape[1], gt.shape[0])
        if row["dataset"] in ("Howell", "POCUS"):
            mask = cv2.resize(p, size) > .5
        else:
            mask = np.asarray(Image.fromarray(p > .5).resize(size, Image.Resampling.NEAREST))
        intersection = int((gt & mask).sum())
        union = int((gt | mask).sum())
        _, _, ng, npred, _, _, edges, _ = _component_data(gt, mask)
        tp = len(_maximum_matches(edges, ng, .2))
        groups[row["dataset"]].append(dict(image=row["image"], dice=2*intersection/(union+intersection) if union else 1.,
            iou=intersection/union if union else 1., tp=tp, fp=npred-tp, fn=ng-tp))
    summary = {}
    for name, cases in groups.items():
        with (output / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(cases[0]))
            writer.writeheader()
            writer.writerows(cases)
        stats = {"images": len(cases)}
        for key in ("dice", "iou"):
            values = [case[key] for case in cases]
            stats[key], stats[key+"_sd"] = float(np.mean(values)), float(np.std(values))
        tp, fp, fn = (sum(c[k] for c in cases) for k in ("tp", "fp", "fn"))
        stats.update(f1=2*tp/max(1,2*tp+fp+fn), precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn))
        summary[name] = stats
    (output / "metrics.json").write_text(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--roots", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    run(parser.parse_args())


def run(args):
    roots = json.loads(args.roots.read_text())
    with Path(__file__).with_name("split.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    seed = secrets.randbits(31) if args.seed is None else args.seed
    seed_everything(seed)
    model = USFMModel(num_classes=2)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model_state_dict"])
    model.cuda()
    args.output.mkdir(parents=True, exist_ok=False)
    print(f"Fine-tuning USFM with seed {seed}", flush=True)
    adapt(model, [r for r in rows if r["split"] == "train"], roots, seed)
    torch.save(dict(model_state_dict=model.state_dict(), epoch=3, seed=seed), args.output / "epoch3.pth")
    evaluate(model, [r for r in rows if r["split"] == "evaluation"], roots, args.output)


if __name__ == "__main__":
    main()
