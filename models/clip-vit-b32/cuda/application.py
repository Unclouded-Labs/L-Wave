"""Raw and typed entry points for the compiled CLIP CUDA bundle."""

# @locus component: cge.compiler_guided_extraction

import argparse
import ctypes
import json
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image

from clip_frontends import Tokenizer, preprocess


class Application:
    """Own one persistent device copy of the exact recovered coefficient image."""

    def __init__(self, path, *, prefix=True, tf32=False):
        self.handle = None
        self.lock = Lock()
        self.prefix = prefix
        self.tokenizer = Tokenizer(path / "bpe_simple_vocab_16e6.txt.gz")
        self.lib = ctypes.CDLL(str(path / "clip_cuda.so"))
        ptr = ctypes.c_void_p
        integer = ctypes.c_int
        self.lib.clip_cuda_open.argtypes = [ptr, ctypes.c_size_t, integer]
        self.lib.clip_cuda_open.restype = ptr
        self.lib.clip_cuda_run.argtypes = [ptr] * 4 + [integer] * 3 + [ptr]
        self.lib.clip_cuda_run.restype = integer
        self.lib.clip_cuda_close.argtypes = [ptr]
        self.lib.clip_cuda_close.restype = None
        self.lib.clip_cuda_error.argtypes = []
        self.lib.clip_cuda_error.restype = ctypes.c_char_p
        storage = np.memmap(path / "coefficients.bin", mode="r", dtype=np.uint8)
        self.handle = self.lib.clip_cuda_open(storage.ctypes.data, storage.nbytes, tf32)
        if not self.handle:
            raise RuntimeError(self.lib.clip_cuda_error().decode())

    def close(self):
        """Release model coefficients and workspace after any live call finishes."""
        with self.lock:
            if self.handle:
                self.lib.clip_cuda_close(self.handle)
                self.handle = None

    def __del__(self):
        if self.handle:
            self.close()

    def tensors(self, pixels, tokens):
        """Evaluate validated dense inputs and return the six CLIP endpoints."""
        if pixels.dtype != np.float32 or pixels.ndim != 4 or pixels.shape[1:] != (3, 224, 224):
            raise ValueError("expected FP32 NCHW pixels at 224 by 224")
        if tokens.dtype.kind not in "iu" or tokens.ndim != 2 or tokens.shape[1] != 77:
            raise ValueError("expected integer token rows of length 77")
        n, m = len(pixels), len(tokens)
        if not (1 <= n <= 4 and 1 <= m <= 4):
            raise ValueError("expected 1–4 images and 1–4 texts")
        if tokens.min() < 0 or tokens.max() >= 49408:
            raise ValueError("token identifier outside CLIP vocabulary")
        selected = tokens.argmax(axis=1).astype(np.int32)
        slots = int(selected.max()) + 1 if self.prefix else 77
        ids = np.ascontiguousarray(tokens[:, :slots], dtype=np.int32)
        pixels = np.ascontiguousarray(pixels)
        ni, nt = n * 512, m * 512
        outputs = np.empty(2 * (ni + nt) + n * m, dtype=np.float32)
        with self.lock:
            if self.handle is None:
                raise RuntimeError("CLIP application is closed")
            status = self.lib.clip_cuda_run(
                self.handle, pixels.ctypes.data, ids.ctypes.data, selected.ctypes.data,
                n, m, slots, outputs.ctypes.data,
            )
            if status:
                raise RuntimeError(self.lib.clip_cuda_error().decode())
        image, text, image_norm, text_norm, logits = np.split(
            outputs, (ni, ni + nt, 2 * ni + nt, 2 * (ni + nt)),
        )
        scores = logits.reshape(n, m)
        return (image.reshape(n, 512), text.reshape(m, 512), image_norm.reshape(n, 512),
                text_norm.reshape(m, 512), scores, scores.T)

    def raw(self, images, texts):
        """Convert raw PIL images and strings through the recovered adapters."""
        return self.tensors(np.stack([preprocess(image) for image in images]),
                            self.tokenizer.tokenize(texts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", action="append", required=True, type=Path)
    parser.add_argument("--text", action="append", required=True)
    parser.add_argument("--full-text", action="store_true")
    parser.add_argument("--tf32", action="store_true")
    args = parser.parse_args()
    images = []
    for path in args.image:
        with Image.open(path) as image:
            images.append(image.copy())
    app = Application(Path(__file__).resolve().parent, prefix=not args.full_text, tf32=args.tf32)
    try:
        print(json.dumps([tensor.tolist() for tensor in app.raw(images, args.text)]))
    finally:
        app.close()


if __name__ == "__main__":
    main()
