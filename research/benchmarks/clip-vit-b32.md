# CLIP ViT-B/32: CPU and CUDA benchmarks

Recorded on 2 December 2026; publication snapshot 4 December 2026.

**The recovered native CUDA implementation took 4.34–7.95 ms per warm request, 1.47–1.88× faster than original OpenAI CLIP on PyTorch CUDA on this panel.** Both used FP32. The CPU and GPU paths execute both encoders and return all six public outputs.

[Model status](../clip-vit-b32.md) · [Source and running instructions](../../models/clip-vit-b32/README.md) · [Evidence and provenance](../../evidence/2026-12-04/clip-provenance.md)

Recorded data: [warm request timings](../../evidence/2026-12-04/clip/four-way-warm.jsonl), [fresh-process timings](../../evidence/2026-12-04/clip/four-way-cold.jsonl), [summary](../../evidence/2026-12-04/clip/four-way-summary.json), and [numerical qualification](../../evidence/2026-12-04/clip/four-way-qualification.json).

## Matched warm comparison

Hardware: AMD Ryzen 9 5900X and NVIDIA RTX 3080, SM 8.6.

| Images × texts | Original PyTorch CPU | L-Wave CPU | CPU speedup | Original PyTorch CUDA | L-Wave CUDA FP32 | CUDA speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 2 | 89.81 ms | 51.20 ms | 1.75× | 8.16 ms | 4.34 ms | 1.88× |
| 2 × 1 | 94.93 ms | 73.04 ms | 1.30× | 9.17 ms | 5.81 ms | 1.58× |
| 3 × 4 | 159.40 ms | 102.27 ms | 1.56× | 11.68 ms | 7.95 ms | 1.47× |

Values are medians of eight rounds per shape, using the same raw requests. Speedup divides reference latency by L-Wave latency, rounded from the displayed medians.

The included timing inputs are synthetic images and text requests. This panel measures execution latency and numerical fidelity, rather than a downstream accuracy benchmark.

Warm timing includes preprocessing, tokenization, transfers, computation, synchronization and host output delivery. Models are loaded and images already decoded. File decoding and JSON serialization are outside this boundary.

One worker was resident at a time; two blocks reversed implementation order. An earlier concurrent attempt stalled under memory/I/O pressure and supplied no accepted measurements.

## Fresh process through first result

| Original PyTorch CPU | L-Wave CPU | Original PyTorch CUDA | L-Wave CUDA FP32 |
| ---: | ---: | ---: | ---: |
| 7.03 s | 0.84 s | 8.30 s | 1.88 s |

Medians cover **three fresh-process trials total**, one per batch shape: startup, file decoding, initialization, coefficient upload where applicable, inference and serialization. OS filesystem caches remained in their ordinary state.

## Runtime configuration

The original OpenAI reference uses eager FP32, PyTorch 2.8.0, TorchVision 0.23.0 and Python 3.12.11. CPU uses 12 intra-op threads; CUDA uses the cu128 build with TF32 disabled.

L-Wave CPU uses up to six workers per encoder, overlaps ordinary encoder requests and preserves the qualified numerical layout. CUDA uses direct kernels, cuBLAS and `CUBLAS_COMPUTE_32F` for FP32 storage and accumulation. Coefficients and workspace remain device-resident.

The CUDA full-text control took **5.15, 6.28 and 9.50 ms**. Causal-prefix elimination reduced latency by **7–16%**. The measured payload is **605,156,992 bytes**, retaining **151,277,313 learned or learned-derived positions**. The later compact coefficient bundle has separate accounting.

## Numerical qualification

The FP32 CUDA prefix and full-text variants each passed 18 cases: three archived timing requests, three fresh raw requests, and 12 dense text cases covering batches 1, 2 and 4 and selected rows 0, 1, 31 and 76. Dense suffixes vary and include duplicate end-of-text identifiers.

Each variant was compared separately against original CPU and CUDA references over six endpoints, **67,704 values per reference**. For the prefix variant the largest relative L2 error was **2.36 × 10⁻⁶**, the largest absolute logit difference was **4.39 × 10⁻⁵**, and there were no score-order violations at the registered gap.

| Endpoint | Relative L2 limit | Maximum absolute error |
| --- | ---: | ---: |
| Raw image/text embeddings | 0.001 | 0.008 |
| Normalized embeddings | 0.0005 | 0.0005 |
| Both logit orientations | 0.002 | 0.01 |

Qualification also requires finite values, exact shapes, and preservation of score pairs whose reference gap exceeds 0.02. **The four-way experiment grades both L-Wave CPU and CUDA numerically.** Its CPU result passes all limits but has nonzero differences from its PyTorch CPU reference: maximum text-embedding relative L2 error **8.84 × 10⁻⁷**, maximum absolute text-embedding difference **4.29 × 10⁻⁶**, and maximum absolute logit difference **9.54 × 10⁻⁶**. [Recorded summary](../../evidence/2026-12-04/clip/four-way-summary.json)

A separate pinned CPU qualification passed its bitwise contract on 26,688 ordinary/intervention output words, 13,344 detached output words, and 63 dense selector cases. That result applies to those recorded panels and runtime settings; the four-way benchmark above establishes numerical acceptance.

An optional TF32 control was faster but failed the same frozen limits: 32 endpoint failures against each reference and a maximum logit difference of 0.01623. Its timings are excluded from the accepted comparison.

## Earlier CPU speedup

The earlier **4.2–5.8×** warm speedup and **3.576 → 0.742 s** first-result result compare the sequential recovered coefficient-IR program with the compiled CPU program. They use a different baseline from the PyTorch comparison above. The evidence records both experiments separately.

The small panel measures latency and numerical fidelity on one host. Throughput and downstream task-accuracy improvements remain unmeasured.
