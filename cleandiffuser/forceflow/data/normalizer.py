"""Create and load ForceFlow normalizers for xArm Zarr datasets."""

import argparse
import json
from pathlib import Path

import numpy as np
import zarr
from cleandiffuser.utils import MinMaxNormalizer


NORMALIZER_FIELDS = ("pos", "action", "coinft_left", "coinft_right")


def calculate_normalizer_params(dataset_path):
    """Calculate per-axis min and max for position, action and both sensors."""
    data = zarr.open(str(dataset_path), mode="r")["data"]
    result = {}
    for name in NORMALIZER_FIELDS:
        values = data[name][:]
        result[name] = {
            "max": np.max(values, axis=0).tolist(),
            "min": np.min(values, axis=0).tolist(),
        }
    return result


def load_normalizers(normalizer_path):
    """Load the four MinMaxNormalizer objects shared by training and inference."""
    with open(normalizer_path, "r", encoding="utf-8") as f:
        info = json.load(f)
    return {
        name: MinMaxNormalizer(
            X_max=np.asarray(info[name]["max"], dtype=np.float32),
            X_min=np.asarray(info[name]["min"], dtype=np.float32),
        )
        for name in NORMALIZER_FIELDS
    }


def main():
    parser = argparse.ArgumentParser(description="Generate ForceFlow normalizer statistics from an xArm Zarr dataset")
    parser.add_argument("--dataset", required=True, help="Path to the input Zarr dataset")
    parser.add_argument("--output", required=True, help="Path for the normalizer JSON")
    args = parser.parse_args()

    info = calculate_normalizer_params(args.dataset)
    output = Path(args.output)
    with output.open("w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"Normalizer saved: {output}")
    for name, values in info.items():
        print(f"{name}: min={values['min']} max={values['max']}")


if __name__ == "__main__":
    main()
