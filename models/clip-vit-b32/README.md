# Recovered CLIP ViT-B/32

The recovered graph implements both CLIP encoders and joint scoring in FP32.
The CPU backend uses generated Python, native AVX2/FMA leaves, OpenMP and
sequential oneMKL. The CUDA backend uses native kernels and cuBLAS and keeps the
operand image resident on the device. Both use a NumPy, Pillow, ftfy and regex
frontend. PyTorch is needed to extract the upstream checkpoint and to run the
reference comparisons.

The research recovered executable computation with learned values still in
place. The benchmark image contains **151,277,313 learned or learned-derived
positions** and 71,196 fixed numerical entries across 362 bindings. Its aligned
FP32 storage occupies **605,156,992 bytes**. The binder reads the checkpoint,
widens floating-point tensors, computes the learned score scale exponential
and reconstructs fixed operands. It uses the exported binding manifest and
checks the entire result against the benchmark image. It does not rerun
the original graph recovery or reproduce the later compact representation.

## Build the image and runtime

Run from this directory. Use Linux x86-64, Python 3.12.11 and an external
scratch directory with at least 5 GB free for environments, build files and
the model. The recorded CPU toolchain was GCC 16.2.1 on Ryzen 9 5900X with
sequential LP64 oneMKL 2024.2.0. Use a Zen 3 CPU or compatible target for the
CPU build. The CUDA build targets NVIDIA SM 8.6. A build was verified with
CUDA Toolkit 13.5.37 and GCC 15 as the host compiler. Use a CUDA driver
compatible with the toolkit.

```sh
run=$(mktemp -d /tmp/lwave-clip.XXXXXX)
export TMPDIR="$run" PIP_CACHE_DIR="$run/pip-cache"
python3.12 -m venv "$run/extract"
python3.12 -m venv "$run/runtime"
"$run/extract/bin/pip" install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
"$run/extract/bin/pip" install numpy==2.5.4
"$run/runtime/bin/pip" install -r requirements.txt
for asset in checkpoint vocabulary; do
    url=$(python3.12 -c 'import json,sys; print(json.load(open("artifacts.json"))[sys.argv[1]]["url"])' "$asset")
    curl -fL "$url" -o "$run/${url##*/}"
done
"$run/extract/bin/python" -B build.py extract "$run/ViT-B-32.pt" "$run/coefficients.bin"
```

[Artifact manifest](artifacts.json) pins the upstream checkpoint, OpenAI BPE
vocabulary and rebuilt image by SHA-256. The OpenAI revision is
`d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`. The GitHub export contains source
and manifests. A separately distributed `coefficients.bin` with that hash
can be used directly for the next step. The pinned image, vocabulary and
source are available together in the [Hugging Face model bundle](https://huggingface.co/Unclouded-Labs/CLIP-ViT-B-32-recovered).

Build the CPU backend with the runtime environment:

```sh
"$run/runtime/bin/pip" install mkl==2024.2.0
"$run/runtime/bin/python" -B build.py cpu \
  "$run/coefficients.bin" "$run/bpe_simple_vocab_16e6.txt.gz" "$run/cpu" \
  --mkl "$run/runtime/lib"
export OMP_NUM_THREADS=6 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
"$run/runtime/bin/python" -B "$run/cpu/application.py" \
  --image qualification/timing-panel/image-130011-0.png --text "an ink drawing"
```

For NVIDIA SM 8.6, set the toolkit path with `--cuda`. If needed, add
`--host-compiler g++-15` or specify a supported host compiler for the toolkit.

```sh
"$run/runtime/bin/python" -B build.py cuda \
  "$run/coefficients.bin" "$run/bpe_simple_vocab_16e6.txt.gz" "$run/cuda" --cuda /opt/cuda
"$run/runtime/bin/python" -B "$run/cuda/application.py" \
  --image qualification/timing-panel/image-130011-0.png --text "an ink drawing"
```

## Input and output

Repeat `--image` and `--text` for batches. Raw inputs are PIL-decodable images
and Python strings fitting the 77-token context. The typed API also accepts
finite normalized FP32 pixels of shape `[N,3,224,224]` and integer token
rows of shape `[M,77]` with IDs 0–49407. Use int64 for the CPU typed API.
CUDA admits 1–4 items in each lane. The covered raw batch pairs are 1×2,
2×1 and 3×4. Both backends return six FP32 arrays in this order:

1. Image embeddings `[N,512]`
2. Text embeddings `[M,512]`
3. Unit-normalized image embeddings `[N,512]`
4. Unit-normalized text embeddings `[M,512]`
5. Image-to-text logits `[N,M]`
6. Text-to-image logits `[M,N]`

CPU ordinary calls use a causal prefix rounded up to eight rows and retain
the original 77-key attention geometry. CPU diagnostic text writes use the
full state. CUDA retains the causal prefix through the largest first argmax
row. The CUDA CLI supports `--full-text` and the experimental `--tf32` arm.

## Qualification

The [December receipts](../../evidence/2026-12-04/README.md) include CPU
bitwise comparisons and separate CUDA numerical comparisons. CPU bitwise
claims apply to the pinned runtime and registered panels. On RTX 3080,
CUDA FP32 prefix and full-text passed 18 cases against both reference devices.
TF32 failed the same gate. The four-path warm and first-result medians
are documented with the exact request shapes and boundaries. The four-path
CPU comparison also passed its numerical gates. For the public build, the
rebuilt CPU CLI matched all six archived endpoint digests on the first 1×2
[smoke request](../../evidence/2026-12-04/clip/public-cpu-smoke.json).
The public CUDA library compiled. Its device results above come from the
archived run.

[compare.py](qualification/compare.py) reruns the recorded CUDA numerical
panel and four-path comparison using the included synthetic timing inputs.
Arrange the pinned OpenAI checkout at `$subject/openai` and the verified
checkpoint at `$subject/ViT-B-32.pt`. Use separate Python 3.12 environments
with PyTorch 2.8.0 and TorchVision 0.23.0 from the CPU and cu128 wheel
indexes respectively, plus the frontend requirements, tqdm and packaging.
Set the CPU worker environment as in the build example. Pass absolute paths
to the two reference Python interpreters.

```sh
"$run/runtime/bin/python" -B qualification/compare.py \
  "$torch_cpu_python" "$torch_cuda_python" "$subject" "$run/cpu" "$run/cuda" \
  qualification/timing-panel/cases.json "$run/comparison" --reps 8 --cold-reps 3
```

## Attribution

The checkpoint, BPE vocabulary and frontend conventions come from
[OpenAI CLIP](https://github.com/openai/CLIP/tree/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6)
under the [OpenAI MIT notice](LICENSE-OpenAI.txt). The numerical CPU
recovery follows [PyTorch's AVX2 execution](https://github.com/pytorch/pytorch/tree/a1cb3cc05d46d198467bebbb6e8fba50a325d4e7)
and observed [oneDNN patch ordering](https://github.com/uxlfoundation/oneDNN/blob/8d263e693366ef8db40acc569cc7d8edf644556d/src/cpu/x64/jit_avx2_conv_kernel_f32.cpp).
The source includes notices for [PyTorch](LICENSE-PyTorch.txt) and
[SLEEF](LICENSE-SLEEF.txt) vector exponential arithmetic. Install oneMKL
and CUDA/cuBLAS separately under their vendor terms. See the repository's
[licensing status](../../LICENSING.md) for original L-Wave source.
