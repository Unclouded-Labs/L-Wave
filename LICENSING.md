# Licensing status

A project-wide license has not yet been selected. This repository does not grant a general open-source license for L-Wave-authored material.

Each release must identify the applicable license for its distributed components, including original research software, recovered implementations, learned coefficients and third-party material.

The original model's license and attribution requirements must be reviewed before publishing model-derived material. Do not assume that converting learned coefficients into source code removes upstream licensing obligations.

## December 2026 snapshot

The [CLIP package](models/clip-vit-b32/README.md) identifies the original OpenAI
checkpoint and preserves its upstream attribution. The original OpenAI CLIP
source is supplied under the [MIT license](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/LICENSE),
copyright 2021 OpenAI. That notice applies to the corresponding upstream
material; it does not select a project-wide license for L-Wave.

The CPU and CUDA programs depend on separately installed numerical libraries.
oneMKL, CUDA and cuBLAS retain their own licenses. They are identified in the
build instructions.

The [public heat program](models/heat/README.md) substitutes the system math
library's tanh for the vendor kernel recovered in the original experiment. The
original exact-lift receipts and the public export's replay results are
identified separately.

The public sources, results and model cards state which artifacts are included.
Documentation of an experiment does not imply distribution of its original
checkpoint, all intermediate files, or a new license for third-party material.

