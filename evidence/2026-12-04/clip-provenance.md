# CLIP publication provenance

Prepared 4 December 2026 from research ledgers, protocols and qualification reports. These selected records identify their source revisions. This publication update did not repeat the original benchmarks.

Exported receipts: [four-way summary](clip/four-way-summary.json), [warm timings](clip/four-way-warm.jsonl), [fresh-process timings](clip/four-way-cold.jsonl), [CUDA qualification](clip/four-way-qualification.json), [CPU prefix qualification](clip/cpu-prefix-qualification.json), [compact cold confirmation](clip/compact-cold-confirmation.json), and [later PCMC qualification](clip-pcmc-qualification.json). The [evidence index](README.md) describes redactions and the public export's separate verification.

## Source revisions

| Record | Research revision | Source file and section |
| --- | --- | --- |
| Compiled CPU qualification and earlier IR comparison | `4dedb2441fcb1c61685d82620f53c19691725dd7` | `research/cge/evidence.md`, “CLIP compiled CPU inference”; `experiments/cge/clip_fp32/speed.md` |
| Matched CPU/CUDA comparison | `56d0c9bfd4b9c5d82b37c231b212cfd2eed4a712` | `research/cge/evidence.md`, “CLIP native CUDA compilation”; `experiments/cge/clip_cuda/protocol.md` and `compare.py` |
| Complete compact application cold recovery | `78165fd2b9891c943ed5913c5772da25d559e0f1` | `research/cge/evidence.md`, “Compile and qualify the joint CLIP patch word producer” and “Cold recover the joint CLIP patch word application” |
| Patch-filter bound | Same compact revision | `research/extraction/evidence.md`, “All original CLIP patch filters require three RGB directions” |
| Checkpoint and frontend identity | Same compact revision | `experiments/extraction/decompiler/clip_protocol.json` |

## Benchmarked application

The CUDA ledger records the following warm medians in milliseconds, ordered as original CPU, L-Wave CPU, original CUDA, native CUDA FP32:

| Images × texts | Recorded values |
| --- | --- |
| 1 × 2 | 89.81, 51.20, 8.16, 4.34 |
| 2 × 1 | 94.93, 73.04, 9.17, 5.81 |
| 3 × 4 | 159.40, 102.27, 11.68, 7.95 |

It records 18 accepted FP32 cases and 67,704 values per reference. The largest prefix-build relative L2 error is 2.36e-6 and absolute logit difference 4.39e-5. Fresh-process medians in the same implementation order are 7.03, 0.84, 8.30 and 1.88 seconds. The associated protocol specifies eight warm rounds per shape and three fresh-process trials total. [Full presentation and scope](../../research/benchmarks/clip-vit-b32.md)

## Compact application

The joint patch producer matched 151,288,406 values across 306 operands against its predecessor. Fresh ordinary, patch-write and joint patch-and-text cases matched 40,032 endpoint values against each reference and 1,382,400 values at frontend boundaries. The detached text-write evaluator matched 1,695,396 registered values, excluding its deliberately wrong-order control.

The subsequent cold record states that all 20 final files reproduce the native-qualified candidate byte for byte. It records **364,676,696 shipped bytes** and **362,636,218 logical coefficient bytes**, including learned sign choices and **2,358,423 nonzero patch-magnitude corrections**. Those quantities describe this specific revision.

## Subsequent patch result

The later platform research record dated 3 December 2026, 18:06 UTC, reports the PCMC producer at **2,356,720 nonzero corrections**, from 2,359,296 patch magnitudes, with a **3,638,428-byte magnitude packet**. Native and detached replay passed, and cold recovery reproduced all 20 files. Its final three-correction change reduces the packet by 133 bytes while growing the complete application by 4,096 bytes. This record supplies a patch-level result, not a replacement full-model byte count or benchmark.

## Scope of the patch-filter proof

An exact interval determinant certificate covers all 768 filters, checking 393,216 vertices of binary16 rounding-cell boxes. An independent Ghidra checker reproduces the bounds. The result excludes two separable RGB–spatial terms per filter followed by a single final binary16 rounding. It leaves intermediate-rounding formulations, shared cross-filter generators and nonlinear spatial rules open. The proof removes no coefficient data.
