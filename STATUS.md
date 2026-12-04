# Research status — 4 December 2026

L-Wave has recovered useful executable programs from trained neural models and compiled subjects. The strongest results in this public snapshot are the standalone CLIP ViT-B/32 application and the recovery of a complete trained heat program from stripped native code.

**The broader goal remains open: recover the mathematical and algorithmic structure behind the learned computation.** A runnable program with a large coefficient payload is a milestone toward that goal.

The maintainer is taking a break. This page records the available results and remaining work so the project can be followed without an immediate response or a fixed release schedule.

## Published in this snapshot

| Subject | Available material | Status |
| --- | --- | --- |
| OpenAI CLIP ViT-B/32 | [Recovered CPU/CUDA source and build instructions](models/clip-vit-b32/README.md), [benchmarks](research/benchmarks/clip-vit-b32.md), qualification evidence | Independent execution qualified on the recorded panels; mathematical decompilation open. |
| Trained two-encoder heat model | [Portable recovered C and replay](models/heat/README.md), original native recovery receipts | Original whole-executable recovery qualified within the registered topology and machine grammar; the public libm adaptation has separate export verification. Dense learned semantics remain open. |
| Other models and narrower tasks | [Results and limitations](research/models-status.md), [selected evidence excerpts](evidence/2026-12-04/other-models-provenance.md) | Different stages of recovery. The CLIP and heat runtime packages do not establish readiness of these other subjects. |

The source packages identify their dependencies and supported boundaries. The [evidence index](evidence/2026-12-04/README.md) distinguishes recorded research runs from checks performed when preparing the public export.

Complete program bundles are available on Hugging Face: [CLIP ViT-B/32](https://huggingface.co/Unclouded-Labs/CLIP-ViT-B-32-recovered) and [two-encoder heat](https://huggingface.co/Unclouded-Labs/Heat-2Encoder-recovered). The cards describe the source, coefficient data, build requirements, and numerical scope of each export.

## CLIP: executable recovery and mathematical frontier

Both encoders, image preprocessing, tokenization, selected text readout, and rectangular scoring have been recovered. CPU qualification includes ordinary inputs, controlled coefficient writes, dense token cases, and detached execution. Native CUDA has a numerical contract against both original CPU and CUDA programs.

The matched benchmark panel shows a CPU speedup of **1.30–1.75×** and a CUDA speedup of **1.47–1.88×** relative to the corresponding original PyTorch reference. A separate earlier result compared the compiled CPU program with the sequential recovered application; that is a different baseline.

The benchmarked application retains the full learned coefficient information. Separate work has qualified more compact exact representations and investigated positional structure, selected causal prefixes, token edits, and patch-filter generation. These results have different representation and edit contracts and must be read with their individual receipts.

What remains open:

- Recover useful generating rules for the retained learned coefficient information.
- Preserve the required behavior under coefficient edits, as well as ordinary input changes.
- Explain more of the patch, attention, and dense-layer computations.
- Establish transfer beyond the pinned hardware, arithmetic schedules, and tested contracts.

[CLIP research details](research/clip-vit-b32.md) · [Benchmark record](research/benchmarks/clip-vit-b32.md)

## Heat: autonomous recovery within a defined scope

The prospective heat result used an independently trained model and a frozen decoder. From its stripped ELF, the decoder recovered **50 native regions**, a **40-argument ABI**, and **22 wrapper calls**. It required **zero post-seal hints, repairs, or replacement subjects**.

The native and recompiled programs matched **1,577,091 whole-program values**. Separate tanh and FP64 contraction panels matched **1,722,912** and **506,250** words. A detached replay matched **6,244** additional field words. These panels have distinct purposes; their sizes are not a universal proof of equivalence.

The result qualifies the registered heat topology and x86-64 instruction grammar. An earlier sealed attempt was refused and remains part of the record. Recovery of a new architecture is a separate task.

The public source replaces the original recovered vendor tanh kernel with the system math library's tanh. On a separate GCC 14.2/glibc 2.41 build, **6,231 of 6,244 words matched exactly**, with **13 differences** and maximum absolute error **1.1920929 × 10⁻⁷** across 20 cases. This was a report of measured differences, with no registered approximate acceptance threshold. The [export receipt](evidence/2026-12-04/heat/public-gcc-replay.json) includes the command, hashes and per-case results; the original bitwise counts above describe the research artifact.

The recovered program still carries **67,617 learned coefficient positions**. Work on its dense encoders and readouts includes useful mathematical findings, failed rewrites, and bounded impossibility results. Regeneration from a known seed and training recipe must be distinguished from an explanation of the learned function.

[Heat source and replay](models/heat/README.md) · [Heat and related experiments](research/models-status.md#heat-models-and-the-chebyshev-replica)

## Other models

The project also studies language-model text boundaries, classifiers extracted under narrow request contracts, KV-cache representations, approximate neural rewrites, semantic repair, and routed experts.

These results have different completion criteria. Some retain their original tensor runtime; some cover a limited request family; some rejected a proposed replacement. The [model status page](research/models-status.md) states those boundaries and preserves negative results.

The earlier public roadmap named a small ESMFold variant as the first planned demonstration. That sequence has changed: this snapshot publishes CLIP and heat first. **An ESMFold recovered implementation is not included here.**

## How to read the claims

The shared [research workbench](research/workbench.md) also has qualified campaigns for replaying known methods and checking their applicability on new targets. Those automation results have their own scope; a general autonomous decompiler remains open.

| Claim | What it establishes |
| --- | --- |
| Executable recovery | Recovered source expresses the subject's computation within a stated boundary. |
| Runtime independence | The replacement runs without the particular original components named in the claim; remaining dependencies are disclosed. |
| Bitwise agreement | Exact agreement on the recorded inputs, interventions, arithmetic conditions, and endpoints. |
| Numerical qualification | Agreement within frozen error limits on a stated panel. |
| Compact representation | A representation stores the learned information in fewer bytes under its own accounting. |
| Mathematical recovery | Supported rules or structure explain specified computations or coefficients. |

A success at one level does not automatically settle the next. Failed candidates and restricted domains remain part of the published result.

[Research methodology](research/methodology/README.md) · [Remaining work](ROADMAP.md)
