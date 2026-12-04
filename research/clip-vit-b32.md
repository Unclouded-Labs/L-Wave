# CLIP ViT-B/32

Status: 4 December 2026.

**L-Wave has recovered a complete executable CLIP ViT-B/32 application, including both encoders, image preprocessing, tokenization and image–text scoring. It runs without PyTorch. Mathematical recovery of the retained learned coefficients remains open.**

[Source and running instructions](../models/clip-vit-b32/README.md) · [CPU and CUDA benchmarks](benchmarks/clip-vit-b32.md) · [Evidence and provenance](../evidence/2026-12-04/clip-provenance.md)

[Download the recovered program bundle on Hugging Face](https://huggingface.co/Unclouded-Labs/CLIP-ViT-B-32-recovered). It includes the benchmark coefficient image, vocabulary, source, and checksums; native backends are built using the included instructions.

## What has been recovered

The application returns six outputs: raw and normalized image and text embeddings, image-to-text scores and their transpose. It includes all 12 visual and all 12 text transformer blocks.

The CPU implementation preserves the recorded FP32 operation order using explicit kernels and sequential oneMKL. CUDA uses direct kernels and cuBLAS. The original OpenAI program supplies acquisition and comparison references.

In a separate pinned CPU qualification, the compiled build matched **26,688 output words bitwise**, plus **13,344 words** in a Torch-free process. A further **63 dense selector cases** checked the 77-token context. The matched four-way benchmark grades both CPU and CUDA numerically: all accepted paths pass its 18-case panel, with small nonzero CPU differences as well as CUDA differences. The bitwise result applies to the separate CPU qualification. [Qualification scope and recorded differences](benchmarks/clip-vit-b32.md#numerical-qualification)

An exact causal shortcut removes text work after the selected row. The learned coefficients behind the retained computation remain a research subject.

## Three different sizes

| Representation | Size | What the number measures |
| --- | ---: | --- |
| Original OpenAI checkpoint | 353,976,522 bytes | Downloaded checkpoint, with mixed stored dtypes and archive structure |
| Benchmarked mapped runtime | 605,156,992 bytes | Aligned operand payload containing all 151,277,313 learned or learned-derived positions, expanded for execution |
| Cold-qualified compact application, 3 December | 364,676,696 bytes | Complete 20-file application; includes 362,636,218 logical coefficient bytes and compiled producers |

The formats have different storage boundaries. The compact application's size does not inherit the mapped runtime's timing results or measure mathematically explained parameters.

The compact application uses tables, assignments, sign/fraction fields, exponents and corrections. Its patch producer reproduced every original patch word, passed native patch and joint text writes, and rebuilt all 20 files byte for byte from the original checkpoint. [Source record](../evidence/2026-12-04/clip-provenance.md#compact-application)

A later patch-only iteration reduced its stored nonzero magnitude corrections to **2,356,720 out of 2,359,296 patch magnitudes**. That is one tensor, `visual.conv1.weight`. Its last three-correction reduction made the packet 133 bytes smaller but the complete bundle 4,096 bytes larger. It supplies no new full-model size or speed claim.

## What remains open

- **Coefficient generation.** Extensive learned information remains encoded. Compact, transferable mathematical generators are the central research question.
- **Shared structure across filters.** Every original patch filter requires three RGB–spatial directions, even when its coefficients may vary throughout their binary16 rounding cells. This excludes two separable terms per filter followed by one rounding. Shared cross-filter and nonlinear generators remain possible.
- **Native numerical behavior.** Algebraically equivalent rewrites can change FP32 results. Folds must preserve their declared outputs and intervention scope.
- **Transfer and coverage.** Methods still need evidence across checkpoints, architectures and input families.

## Pinned subject and runtimes

| Item | Registered value |
| --- | --- |
| Subject | Original OpenAI CLIP ViT-B/32; 302 learned tensors |
| Checkpoint SHA-256 | `40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af` |
| OpenAI source revision | `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6` |
| BPE asset SHA-256 | `924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a` |
| Python | 3.12.11 |
| Reference PyTorch | 2.8.0+cpu and 2.8.0+cu128 |
| Reference TorchVision | 0.23.0, matching CPU/CUDA installation |
| CPU numerical library | oneMKL 2024.2.0, LP64 sequential |
| Raw adapters | NumPy 2.5.4, Pillow 11.3.0, ftfy 6.3.1, regex 2025.9.18 |
| CPU / GPU | AMD Ryzen 9 5900X / NVIDIA RTX 3080, SM 8.6 |

Upstream [source and checkpoint loader](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/clip/clip.py) and [MIT license](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/LICENSE) identify the original material. Upstream attribution remains applicable to derived material; see [licensing status](../LICENSING.md).
