"""Evaluate a released B-GeoNet or baseline checkpoint on the internal test set."""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    with (ROOT / "configs" / "Model_Configuration.csv").open(encoding="utf-8", newline="") as handle:
        weights = {r["Model"]: r["Checkpoint"] for r in csv.DictReader(handle)
                   if not r["Model"].startswith("proposed_")}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default="bgeonet", choices=weights)
    name = parser.parse_args().model
    test = ROOT / "data/Size_512/test"
    if not any((test / "images").glob("*.png")) or not any((test / "masks").glob("*.png")):
        parser.error(f"Place the test images and masks under {test}")
    checkpoint = ROOT / "weights" / weights[name]
    if not checkpoint.is_file():
        from huggingface_hub import hf_hub_download
        checkpoint = hf_hub_download("THA-zhang/LUSBench_Bline_Weights", weights[name])
    subprocess.run([sys.executable, "-m", "evaluation.evaluate", "--model", name,
                    "--checkpoint", str(checkpoint), "--images", str(test / "images"),
                    "--masks", str(test / "masks"), "--output", f"outputs/{name}_test"],
                   cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
