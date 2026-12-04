"""Recreate the recorded CLIP operand image or build a native runtime."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
ARTIFACTS = json.loads((ROOT / "artifacts.json").read_text())


def verify(path, artifact):
    """Check that the build input is the recorded artifact."""
    if path.stat().st_size != artifact["bytes"]:
        raise ValueError(f"{path}: expected {artifact['bytes']} bytes")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != artifact["sha256"]:
        raise ValueError(f"{path}: unexpected SHA-256 {actual}")


def extract(args):
    """Bind the upstream checkpoint's tensors to the recovered operand slots."""
    import numpy as np
    import torch

    verify(args.checkpoint, ARTIFACTS["checkpoint"])
    torch.set_num_threads(1)
    model = torch.jit.load(str(args.checkpoint), map_location="cpu")
    weights = model.state_dict()
    common = ROOT / "common"
    manifest = json.loads((common / "coefficients.json").read_text())
    sources = json.loads((common / "operand_sources.json").read_text())
    with TemporaryDirectory(dir=args.output.parent) as temp:
        image = Path(temp) / "coefficients.bin"
        with image.open("wb") as stream:
            for (offset, dtype, shape), source in zip(manifest["operands"], sources, strict=True):
                if isinstance(source, str):
                    tensor = weights[source].detach().float()
                    if source == "logit_scale":
                        tensor = tensor.exp()
                    array = tensor.contiguous().numpy().astype(dtype, copy=False)
                elif "causal_mask" in source:
                    array = np.triu(np.full(shape, -np.inf, dtype=dtype), k=1)
                else:
                    array = np.frombuffer(bytes.fromhex(source["hex"]), dtype=dtype).reshape(shape)
                if list(array.shape) != shape or offset < stream.tell():
                    raise ValueError(f"Incorrect operand layout for {source}")
                stream.write(bytes(offset - stream.tell()))
                array.tofile(stream)
        verify(image, ARTIFACTS["mapped_image"])
        image.replace(args.output)


def build(args):
    """Compile the selected backend and lay out its standalone application."""
    verify(args.weights, ARTIFACTS["mapped_image"])
    verify(args.vocab, ARTIFACTS["vocabulary"])
    source = ROOT / args.backend
    args.output.mkdir()
    for module in source.glob("*.py"):
        shutil.copyfile(module, args.output / module.name)
    shutil.copyfile(ROOT / "common/clip_frontends.py", args.output / "clip_frontends.py")
    shutil.copyfile(args.vocab, args.output / ARTIFACTS["vocabulary"]["file"])
    shutil.copyfile(args.weights, args.output / "coefficients.bin")
    if args.backend == "cpu":
        shutil.copyfile(ROOT / "common/coefficients.json", args.output / "coefficients.json")
        subprocess.run([
            args.cc, "-std=c17", "-O3", "-march=znver3", "-ffp-contract=off", "-fPIC",
            "-fopenmp", "-shared", source / "speed_leaves.c", "-o", args.output / "leaves.so",
            f"-L{args.mkl}", f"-Wl,--disable-new-dtags,-rpath,{args.mkl},--no-undefined,--no-as-needed",
            "-l:libmkl_intel_lp64.so.2", "-l:libmkl_sequential.so.2", "-l:libmkl_core.so.2", "-lm",
        ], check=True)
    else:
        host = ["-ccbin", args.host_compiler] if args.host_compiler else []
        subprocess.run([
            args.cuda / "bin/nvcc", *host, "-std=c++17", "-O3", "-arch=sm_86", "--shared",
            "-Xcompiler=-fPIC", "--cudart=shared", source / "clip_cuda.cu",
            "-lcublas", "-Xlinker", "-rpath", "-Xlinker", args.cuda / "targets/x86_64-linux/lib",
            "-o", args.output / "clip_cuda.so",
        ], check=True)


def path(value):
    """Resolve paths used by native build commands."""
    return Path(value).resolve()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="backend", required=True)
    extraction = commands.add_parser("extract")
    extraction.add_argument("checkpoint", type=path)
    extraction.add_argument("output", type=path)
    for name in ("cpu", "cuda"):
        backend = commands.add_parser(name)
        backend.add_argument("weights", type=path)
        backend.add_argument("vocab", type=path)
        backend.add_argument("output", type=path)
        if name == "cpu":
            backend.add_argument("--mkl", type=path, required=True)
            backend.add_argument("--cc", default="gcc")
        else:
            backend.add_argument("--cuda", type=path, required=True)
            backend.add_argument("--host-compiler")
    args = parser.parse_args()
    (extract if args.backend == "extract" else build)(args)
