"""Train a model with its released B-line training configuration."""
import argparse
import csv
import importlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lusbench.paths import EXTERNAL

APRIL = EXTERNAL / "april_medseg"
DATA = "data/Size_512"
MONAI = ("monai_unet", "monai_vnet", "monai_attention_unet", "monai_unetplusplus")
GEOMETRY = {
    "proposed_vm_unet": ("vm_unet", "vm_unet_v2", 16),
    "proposed_s2denet": ("s2denet", "s2denet", 16),
    "proposed_resnet34_fpn": ("resnet34_fpn", "fpn_resnet34", 32),
}


def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def train_baseline(model, source, output):
    module = source[:-3].replace("/", ".")
    if "/april/" in source or "/mamba/" in source:
        os.chdir(ROOT)
        sys.path.insert(0, str(APRIL))
        trainer = importlib.import_module(module)
        trainer.MODELS_TO_RUN = [model]
        if source.endswith("train_general.py"):
            trainer.RUN_SIZES = [512]
            trainer.DATA_ROOTS = {512: ROOT / DATA}
            trainer.OUTPUT_BASE = ROOT / output
        else:
            trainer.DATA_ROOT = ROOT / DATA
            trainer.OUTPUT_ROOT = ROOT / output
        trainer.main()
        return
    if model in ("rwkv_unet", "u_rwkv"):
        run("-m", module, "--april-root", str(APRIL), "--models", model,
            "--data-root", DATA, "--output-dir", output)
    elif "/foundation/" in source:
        sources = {"sam3": "sam3", "medsam": "MedSAM", "samus": "SAMUS"}
        extra = (["--" + model + "-source-dir", str(EXTERNAL / sources[model])]
                 if model in sources else [])
        initial_weights = {"medsam": "medsam_vit_b.pth", "sam3": "sam3.pt"}
        if model in initial_weights:
            extra.extend(["--checkpoint", str(EXTERNAL / "weights" / initial_weights[model])])
        run("-m", module, "--data-root", DATA, "--output-dir", output, *extra)
    elif "/yolo/" in source:
        extra = (["--batch-size", "2", "--effective-batch-size", "8", "--patience", "10",
                  "--weights", "pretrained/yolo11l-seg-native.pt"] if model == "yolo11l-seg" else [])
        run("-m", module, "--size", "512", "--model", model, "--data-root", DATA, *extra)
    elif model == "s2denet":
        run("-m", module, "--size", "512", "--data-root", DATA, "--output-root", output,
            "--repo-root", str(EXTERNAL / "S2DENet"))
    else:
        run("-m", module)


def main():
    with (ROOT / "configs" / "Model_Configuration.csv").open(encoding="utf-8", newline="") as handle:
        sources = {r["Model"]: r["Training source"] for r in csv.DictReader(handle)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default="bgeonet",
                        choices=sources)
    model = parser.parse_args().model
    output = "outputs/" + model
    if model in MONAI:
        run("-m", "experiments.monai.train_512", "--april-root", str(APRIL),
            "--data-root", DATA, "--output-dir", output, "--models", model, "--run-mode", "formal")
        return
    if model != "bgeonet" and model not in GEOMETRY:
        train_baseline(model, sources[model], output)
        return
    (ROOT / output).mkdir(parents=True, exist_ok=True)
    metadata = output + "/geometry.json"
    if model == "bgeonet":
        run("-m", "bgeonet.prepare", DATA, metadata)
        run("-m", "bgeonet.train", "--root", DATA, "--metadata", metadata, "--output", output)
        return
    folder, backbone, batch = GEOMETRY[model]
    path = "experiments/cross_model_geometry/" + folder
    run(path + "/prepare.py", DATA, metadata)
    run(path + "/train.py", "--model", backbone, "--root", DATA, "--metadata", metadata,
        "--output", output, "--batch-size", str(batch))


if __name__ == "__main__":
    main()
