"""Open the exact CLIP operands as read-only views of a compiled weight image."""

# @locus component: cge.compiler_guided_extraction

import json

import numpy as np


def load_coefficients(manifest_path):
    """Map the typed operands and restore shared bindings without decoding weights."""
    manifest = json.loads(manifest_path.read_text())
    storage = np.memmap(manifest_path.with_suffix(".bin"), dtype=np.uint8, mode="r")
    values = [
        np.ndarray(shape, dtype=dtype, buffer=storage, offset=offset)
        for offset, dtype, shape in manifest["operands"]
    ]
    regions = {}
    for key, index in manifest["bindings"].items():
        region, slot = key.split("/", 1)
        regions.setdefault(region, {})[slot] = values[index]
    return regions
