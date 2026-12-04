# L-Wave

Neural decompilation research by Unclouded Labs.

L-Wave investigates whether trained neural networks can be recovered as independent, executable mathematical and algorithmic programs. The work follows the computation from model weights and native machine code through recovered source, numerical qualification, and the mathematical rules that remain to be understood.

## Status — 4 December 2026

**CLIP ViT-B/32 and trained heat models have working recovered programs. Full mathematical decompilation remains open.**

This snapshot publishes the recovered sources, benchmark records, numerical checks, and the limits of those results. The maintainer is stepping back for a while, so development and replies may be intermittent. There is no promised release date for the remaining research.

- **[Current status](STATUS.md)** — what works, what remains unexplained, and where the research stands.
- **[CLIP source and build instructions](models/clip-vit-b32/README.md)** — the CPU and CUDA implementations used for the published runtime comparison.
- **[Heat source and replay](models/heat/README.md)** — a portable adaptation of the program recovered from an independently trained, stripped native executable.
- **[Other model results](research/models-status.md)** — language models, classifier extraction, KV state, neural rewrites, and expert extraction.
- **[Recorded evidence](evidence/2026-12-04/README.md)** — measurements and qualification receipts accompanying the source.

## Model downloads

The model bundles are hosted by [Unclouded Labs on Hugging Face](https://huggingface.co/Unclouded-Labs). GitHub holds the source, research documentation, and evidence.

| Bundle | Contents |
| --- | --- |
| [CLIP ViT-B/32 recovered](https://huggingface.co/Unclouded-Labs/CLIP-ViT-B-32-recovered) | Recovered CPU/CUDA source, the exact benchmark coefficient image, vocabulary, build instructions, and checksums. |
| [Two-encoder heat recovered](https://huggingface.co/Unclouded-Labs/Heat-2Encoder-recovered) | Portable recovered C with this subject's coefficients, the ABI, held replay data, and qualification details. |

These are custom runtime bundles with their own build and run commands. Numerical libraries are installed separately as described in each model card. The CLIP download avoids the checkpoint-extraction step needed when building solely from this repository.

## CLIP ViT-B/32

The recovered application runs both encoders and the image–text scoring path independently of PyTorch. It includes image preprocessing and tokenization, produces image and text embeddings, and supports rectangular image–text comparisons.

The CPU implementation matched the original bitwise on its pinned qualification panels. The four-way CPU/CUDA comparison below has its own numerical contract; both recovered runtimes passed it. Native CUDA was compared against both original CPU and CUDA references and executes using cuBLAS and direct CUDA kernels.

### Measured runtime

Warm request medians on an **AMD Ryzen 9 5900X and NVIDIA RTX 3080**:

| Images × texts | Original PyTorch CPU | L-Wave CPU | Original PyTorch CUDA | L-Wave CUDA FP32 |
| --- | ---: | ---: | ---: | ---: |
| 1 × 2 | 89.81 ms | 51.20 ms | 8.16 ms | 4.34 ms |
| 2 × 1 | 94.93 ms | 73.04 ms | 9.17 ms | 5.81 ms |
| 3 × 4 | 159.40 ms | 102.27 ms | 11.68 ms | 7.95 ms |

On these workloads, the recovered CPU program was **1.30–1.75× faster** than the original CPU reference, and native CUDA was **1.47–1.88× faster** than the original CUDA reference.

These are eight warm rounds per shape with predecoded images. Timing includes preprocessing, transfers where applicable, computation, synchronization, and host output delivery. The original references use eager FP32 with TF32 disabled. These measurements describe this small batch panel and hardware.

The benchmarked runtime retains **151,277,313 learned positions** in a **605,156,992-byte mapped operand image**. Later compact representations are a separate research result. A smaller encoding does not establish that the rules behind all learned coefficients have been recovered.

[Benchmark methodology and numerical limits](research/benchmarks/clip-vit-b32.md) · [CLIP research status](research/clip-vit-b32.md)

## Heat models

A frozen recovery procedure reconstructed an independently trained two-encoder heat program from a stripped x86-64 executable. It recovered the native regions, call structure, input/output interface, and coefficients without post-seal hints or decoder repairs.

The emitted program passed the recorded native comparisons and a detached replay without a tensor runtime. Repeated compilation and recovery reached a stable emitted representation under the tested compiler and instruction grammar.

The public heat source uses the system math library's tanh in place of the vendor kernel recovered in the original experiment. A separate public-source replay with GCC 14.2 and glibc 2.41 matched **6,231 of 6,244 words exactly**; the other 13 had a maximum absolute difference of **1.19 × 10⁻⁷**. This export is not the original bitwise-qualified math-kernel build. [Export replay](evidence/2026-12-04/heat/public-gcc-replay.json)

The dense learned computation remains a research subject: the full recovered program still contains **67,617 learned positions**. Matching the trained model also does not mean matching the underlying physical equation.

[Recovered source and replay](models/heat/README.md) · [Scope and remaining work](research/models-status.md#heat-models-and-the-chebyshev-replica)

## What “recovered” means here

A standalone executable is an important result. It can still carry nearly all of a model's learned information.

L-Wave reports executable recovery, runtime independence, numerical agreement, coefficient representation, and mathematical understanding separately. Bitwise matches on finite test panels are evidence for the stated conditions. Broader equivalence and generalization require their own evidence.

[Research scope](RESEARCH.md) · [Methodology](research/methodology/README.md) · [Publication roadmap](ROADMAP.md) · [Licensing and attribution](LICENSING.md)

## Support the research

L-Wave is independently funded. Contributions help cover compute, hardware, and continued research.

[Buy me a coffee](https://buymeacoffee.com/ztripez)

## Maintainer

Unclouded Labs

