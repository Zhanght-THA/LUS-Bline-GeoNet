"""Fine-tune one benchmark model and evaluate its epoch-three checkpoint."""
import argparse
import csv
import json

from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GEOMETRY = {
    "fpn_geometry": ("resnet34_fpn", "fpn_resnet34"),
    "s2denet_geometry": ("s2denet", "s2denet"),
    "vm_unet_geometry": ("vm_unet", "vm_unet_v2"),
}


def model_settings():
    registry = json.loads((ROOT / "configs/models.json").read_text())
    for job in registry.values():
        job["kind"] = "benchmark"
    for name, (directory, backbone) in GEOMETRY.items():
        registry[name] = dict(kind="geometry", model=backbone, precision="fp32",
                              source=str(ROOT / "experiments/cross_model_geometry" / directory))
    registry["b_geonet"] = dict(kind="bgeonet", precision="bf16")
    return registry


def main():
    registry = model_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(registry), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--roots", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.model == "usfm":
        from .usfm import run
        run(args)
        return

    import cv2
    import torch
    from .benchmark import Engine, adapt, evaluate, seed_all
    seed = 20261124 if args.seed is None else args.seed
    seed_all(seed)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    roots = json.loads(args.roots.read_text())
    with (HERE / "split.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["name"] = row["image"]
        for key in ("image", "mask"):
            row[key] = str(Path(roots[row["dataset"]]) / row[key])
    engine = Engine(args.model, dict(registry[args.model], checkpoint=str(args.checkpoint)))
    args.output.mkdir(parents=True, exist_ok=False)
    print(f"Fine-tuning {args.model} with seed {seed}", flush=True)
    adapt(engine, [r for r in rows if r["split"] == "train"], seed)
    torch.save(dict(model_state_dict=engine.m.state_dict(), epoch=3, seed=seed),
               args.output / "epoch3.pth")
    evaluate(engine, [r for r in rows if r["split"] == "evaluation"], args.output)


if __name__ == "__main__":
    main()
