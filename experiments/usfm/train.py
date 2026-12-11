"""Train USFM for binary B-line segmentation and evaluate the validation-selected model."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import random
import secrets
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from evaluation.metrics.lesion_metrics import _component_data, _maximum_matches
from lusbench.paths import EXTERNAL, ROOT

sys.path[:0] = [str(EXTERNAL / "USFM"), str(EXTERNAL / "USFM/useful_modules/mmsegmentation")]
from evaluation.usfm_native import USFMModel
from usdsgen.utils.modelutils import remap_pretrained_keys_vit


CFG = SimpleNamespace(decoder_lr=1e-4, encoder_lr=1e-5, weight_decay=1e-4,
                      ce_weight=.4, dice_weight=.6, epochs=600, warmup_epochs=10,
                      min_lr_ratio=.01, patience=10, batch_size=4, grad_clip=1.,
                      foreground_weight=5., threshold=.5, horizontal_flip=.5)
MEAN = np.array([.485, .456, .406], dtype=np.float32)[:, None, None]
STD = np.array([.229, .224, .225], dtype=np.float32)[:, None, None]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def build_optimizer(model: nn.Module, args: argparse.Namespace) -> torch.optim.Optimizer:
    decoder_params = [
        p for name, p in model.named_parameters()
        if p.requires_grad and "decode_head" in name
    ]
    encoder_params = [
        p for name, p in model.named_parameters()
        if p.requires_grad and "backbone" in name
    ]
    groups: List[Dict[str, Any]] = []
    if decoder_params:
        groups.append({"params": decoder_params, "lr": args.decoder_lr, "base_lr": args.decoder_lr})
    if encoder_params:
        groups.append({"params": encoder_params, "lr": args.encoder_lr, "base_lr": args.encoder_lr})
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay)


def lr_factor(epoch: int, args: argparse.Namespace) -> float:
    if args.warmup_epochs > 0 and epoch < args.warmup_epochs:
        return float(epoch + 1) / float(args.warmup_epochs)
    denominator = max(args.epochs - args.warmup_epochs - 1, 1)
    progress = min(max((epoch - args.warmup_epochs) / denominator, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine


def set_epoch_lrs(optimizer: torch.optim.Optimizer, epoch: int, args: argparse.Namespace) -> None:
    factor = lr_factor(epoch, args)
    for group in optimizer.param_groups:
        group["lr"] = float(group["base_lr"]) * factor


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    probability = torch.softmax(logits.float(), dim=1)[:, 1]
    foreground = target.float()
    axes = tuple(range(1, probability.ndim))
    intersection = (probability * foreground).sum(dim=axes)
    denominator = probability.sum(dim=axes) + foreground.sum(dim=axes)
    dice = (2.0 * intersection + epsilon) / (denominator + epsilon)
    return 1.0 - dice.mean()


def combined_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    class_weights: torch.Tensor,
    args: argparse.Namespace,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ce = F.cross_entropy(logits.float(), target.long(), weight=class_weights)
    dice = soft_dice_loss(logits, target)
    total_weight = args.ce_weight + args.dice_weight
    loss = (args.ce_weight * ce + args.dice_weight * dice) / total_weight
    return loss, ce.detach(), dice.detach()


def extract_state_dict(checkpoint: Any) -> Tuple[Dict[str, torch.Tensor], str]:
    if not isinstance(checkpoint, Mapping):
        raise TypeError(f"Checkpoint must be a mapping, got {type(checkpoint).__name__}")
    root_tensors = {str(k): v for k, v in checkpoint.items() if torch.is_tensor(v)}
    if root_tensors and len(root_tensors) / max(len(checkpoint), 1) > 0.8:
        return root_tensors, "root"
    for key in ("state_dict", "model_state_dict", "model", "net", "network", "weights"):
        value = checkpoint.get(key)
        if isinstance(value, Mapping):
            tensors = {str(k): v for k, v in value.items() if torch.is_tensor(v)}
            if tensors:
                return tensors, key
    raise KeyError(f"No state_dict found. Top-level keys: {list(checkpoint)[:30]}")


def strip_uniform_prefixes(state: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    result = dict(state)
    prefixes = ("module.", "model.", "net.", "network.")
    changed = True
    while changed and result:
        changed = False
        for prefix in prefixes:
            if all(key.startswith(prefix) for key in result):
                result = {key[len(prefix):]: value for key, value in result.items()}
                changed = True
                break
    return result


class ReleaseDataset(Dataset):
    def __init__(self, root, split):
        self.directory = root / split
        self.names = sorted(p.name for p in (self.directory / "images").iterdir() if p.is_file())
        if not self.names or set(self.names) != {p.name for p in (self.directory / "masks").iterdir() if p.is_file()}:
            raise ValueError(f"Expected paired images and masks in {self.directory}")
        self.training = split == "train"

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        with Image.open(self.directory / "images" / name) as im:
            gray = np.asarray(im.convert("L"), dtype=np.float32) / 255.
        with Image.open(self.directory / "masks" / name) as im:
            mask = (np.asarray(im) != 0).astype(np.uint8)
        if self.training and random.random() < CFG.horizontal_flip:
            gray, mask = np.fliplr(gray), np.fliplr(mask)
        gray = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_LINEAR)
        return torch.from_numpy((gray[None] - MEAN) / STD), torch.from_numpy(mask.copy()), name


def initialize(weights):
    model = USFMModel(num_classes=2)
    backbone = model.mmseg_model.backbone
    state, container = extract_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    source = strip_uniform_prefixes(state)
    source = remap_pretrained_keys_vit(backbone, dict(source), logging.getLogger("usfm"))
    target = backbone.state_dict()
    compatible = {k: v for k, v in source.items() if k in target and target[k].shape == v.shape}
    assert "patch_embed.proj.weight" in compatible
    assert all(f"blocks.{i}.attn.relative_position_bias_table" in compatible for i in range(12))
    missing, unexpected = backbone.load_state_dict(compatible, strict=False)
    assert not unexpected
    assert all(k.startswith(("fpn1.", "fpn2.")) or k.endswith("relative_position_index")
               for k in missing), missing
    assert torch.equal(backbone.patch_embed.proj.weight.detach(), compatible["patch_embed.proj.weight"])
    model.requires_grad_(True)
    assert all(p.requires_grad for p in model.parameters())
    assert model.mmseg_model.decode_head.conv_seg.out_channels == 2
    return model, dict(container=container, copied_encoder_tensors=len(compatible),
                       missing_encoder_keys=list(missing), copied_decoder_tensors=0)


def predict(model, images):
    logits = model(images)
    return F.interpolate(logits.float(), size=(512, 512), mode="bilinear", align_corners=False)


def update(model, batch, optimizer, device):
    images, target, _ = batch
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = predict(model, images.to(device))
        loss, _, _ = combined_loss(logits, target.to(device), torch.tensor([1., CFG.foreground_weight], device=device), CFG)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.grad_clip, error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach())


@torch.inference_mode()
def evaluate(model, loader, device, lesion=False):
    model.eval()
    rows = []
    for images, gt, names in loader:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = predict(model, images.to(device))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite evaluation logits")
        pred = (logits.softmax(1)[:, 1] >= CFG.threshold).cpu().numpy()
        for name, truth, mask in zip(names, gt.numpy().astype(bool), pred):
            denominator = int(truth.sum() + mask.sum())
            dice = 2 * int((truth & mask).sum()) / denominator if denominator else 1.
            row = dict(filename=name, dice=dice, gt_pixels=int(truth.sum()), pred_pixels=int(mask.sum()))
            if lesion:
                _, _, ng, npred, _, _, adjacency, _ = _component_data(truth, mask)
                tp = len(_maximum_matches(adjacency, ng, .2))
                row.update(lesion_tp=tp, lesion_fp=npred-tp, lesion_fn=ng-tp)
            rows.append(row)
    assert [r["filename"] for r in rows] == loader.dataset.names
    return rows


def save_torch(dest, payload):
    temp = dest.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/Size_512")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/usfm")
    parser.add_argument("--encoder-weights", type=Path, default=EXTERNAL / "USFM/USFM_latest.pth")
    args = parser.parse_args()
    result = args.output
    result.mkdir(parents=True, exist_ok=True)
    if any((result / name).exists() for name in ("best.pth", "last.pth")):
        raise FileExistsError(f"Training checkpoints already exist in {result}")
    seed = secrets.randbits(31)
    seed_everything(seed)
    torch.set_num_threads(2)
    cv2.setNumThreads(0)
    device = torch.device("cuda")
    train = ReleaseDataset(args.data_root, "train")
    model, init = initialize(args.encoder_weights)
    model.to(device)
    opt = build_optimizer(model, CFG)

    def write_json(name, value):
        temp = (result / name).with_suffix(".tmp")
        temp.write_text(json.dumps(value, indent=2, allow_nan=False))
        temp.replace(result / name)

    write_json("settings.json", dict(**vars(CFG), seed=seed, architecture="HVIT + UPerHead GN32",
              source_encoder=str(args.encoder_weights), initialization=init, amp="bf16", input=224,
              target=512, normalization={"mean": MEAN.flatten().tolist(), "std": STD.flatten().tolist()},
              data=str(args.data_root), empty_empty_dice=1., selection="highest validation per-image mean Dice"))
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train, batch_size=4, shuffle=True, generator=gen, num_workers=4,
                              worker_init_fn=seed_worker, pin_memory=True, drop_last=False)
    def eval_loader(split):
        return DataLoader(ReleaseDataset(args.data_root, split), batch_size=4, shuffle=False, num_workers=2)
    val_loader = eval_loader("val")
    history = []
    best, best_epoch = -1., 0
    for epoch in range(1, CFG.epochs + 1):
        start = time.monotonic()
        set_epoch_lrs(opt, epoch - 1, CFG)
        model.train()
        seen, total_loss = 0, 0.
        for step, batch in enumerate(train_loader, 1):
            loss = update(model, batch, opt, device)
            seen += len(batch[2])
            total_loss += loss * len(batch[2])
            if step == 1 or step % 100 == 0:
                print(f"epoch {epoch} batch {step}/{len(train_loader)} loss {loss:.5f}", flush=True)
        assert seen == len(train)
        val = evaluate(model, val_loader, device)
        score = float(np.mean([r["dice"] for r in val]))
        if score > best:
            best, best_epoch = score, epoch
            save_torch(result / "best.pth", dict(epoch=epoch, val_dice=score, model_state_dict=model.state_dict()))
        history.append(dict(epoch=epoch, train_loss=total_loss/seen, val_dice=score, best_dice=best,
                            best_epoch=best_epoch, train_val_seconds=time.monotonic()-start))
        save_torch(result / "last.pth", dict(model_state_dict=model.state_dict(), optimizer=opt.state_dict(),
                   epoch=epoch, scheduler_epoch=epoch, config=vars(CFG), seed=seed, history=history,
                   python_rng=random.getstate(), numpy_rng=np.random.get_state(), loader_rng=gen.get_state(),
                   torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()))
        write_json("history.json", history)
        print(history[-1], flush=True)
        if epoch - best_epoch >= CFG.patience:
            break
    ckpt = torch.load(result / "best.pth", map_location="cpu", weights_only=True)
    assert ckpt["epoch"] == best_epoch and ckpt["val_dice"] == best
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    del ckpt
    rows = evaluate(model, eval_loader("test"), device, lesion=True)
    temp = result / "test_cases.tmp"
    with temp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(result / "test_cases.csv")
    tp, fp, fn = [sum(r[k] for r in rows) for k in ["lesion_tp", "lesion_fp", "lesion_fn"]]
    values = [r["dice"] for r in rows]
    write_json("test_summary.json", dict(seed=seed, best_epoch=best_epoch, best_val_dice=best,
               n=len(rows), mean_dice=float(np.mean(values)), sample_sd=float(np.std(values, ddof=1)),
               lesion_tp=tp, lesion_fp=fp, lesion_fn=fn, lesion_f1_iou_gt_02=2*tp/(2*tp+fp+fn)))


if __name__ == "__main__":
    main()
