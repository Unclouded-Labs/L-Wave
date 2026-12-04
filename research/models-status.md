# Model and research status

Updated 4 December 2026.

L-Wave has recovered complete executable paths for several bounded model
configurations, extracted smaller computational rules, and established useful
limits on proposed replacements. **Complete execution and complete mathematical
recovery are separate milestones.** A program can run independently while still
carrying most of its learned coefficients.

The [repository overview](../README.md) lists the available sources and the
separate CLIP results. The Qwen, TinyLlama, folding, classifier, YOLOX and MoE
runtimes described here are research results; their runtime bundles are not
included in this public snapshot. The
[evidence excerpts](../evidence/2026-12-04/other-models-provenance.md)
and [machine-readable status](../evidence/2026-12-04/other-models.json)
record the source revision and the limits of each claim.

## Heat models and the Chebyshev replica

The [public heat bundle](https://huggingface.co/Unclouded-Labs/Heat-2Encoder-recovered) is a portable adaptation using the system `tanhf`. Its separate GCC 14.2/glibc 2.41 replay matched 6,231/6,244 field words exactly, with 13 differences and maximum absolute error 1.1920929e-7 across 20 cases. [Public-export receipt](../evidence/2026-12-04/heat/public-gcc-replay.json). The original exact-lift results below apply to the original math-kernel build.

### A complete native executable

The independently trained two-encoder heat model was recovered from a stripped
x86-64 ELF without function symbols or unwind data. A frozen decoder recovered
50 native regions, the 40-argument interface, 22 wrapper calls and both terminal
bypass masks. The successful prospective run used a new training seed and needed
zero hints or decoder repairs after sealing.

The original stripped program and each recovered compilation matched
**1,577,091 whole-program values bitwise**, including 45 terminal intervention
cases. Separate activation and FP64 contraction panels matched 1,722,912 and
506,250 values. An isolated replay matched another 6,244 field values. The
resulting library needs no tensor runtime or numerical bridge.

This qualifies autonomous recovery within the registered heat topology and
instruction grammar. An earlier sealed run failed on a loop-latch variant; that
rejection remains part of the record. The full model still has **67,617 learned
positions in 283,240 decoded coefficient bytes**. Their broader mathematical
roles remain open. [Heat evidence](../evidence/2026-12-04/other-models-provenance.md#heat-native-recovery)

### Native arithmetic and cancellation

For the separate Chebyshev replica, recovery includes the actual CPU GELU
implementation, ordered affine arithmetic and spatial recurrence. Three
compile–decompile rounds reached identical emitted C in rounds two and three.

Each compilation matched **2,072,878 FP32 values**, including 1,009,792
intervention values. The final library matched 30,361 native values in isolation
without Torch, NumPy or the original ELF. It has zero numerical imports and
retains all **16,745 learned coefficient occurrences**. The previously measured
modal cancellation also survived. This is a result for the captured CPU
numerical contract; it does not establish identical dispatch on every host.
[Replica evidence](../evidence/2026-12-04/other-models-provenance.md#chebyshev-replica)

### What remains difficult

Exact execution makes proposed explanations testable. It has also exposed
changes that look harmless algebraically but alter the rounded computation.

Approximate 32-to-31 GELU folds passed on the initial actuator, with individual
accepted bundles 532 bytes smaller. Transfer remained difficult: **none of 5,952
tested pair merges across 12 fresh replicas qualified**. A broader joint
31-feature fit reached 0.205018% broad-box code error against a 0.20% gate, so it
stopped before held confirmation and earned **zero accepted savings**. Those
failures bound the tested constructions, not every possible compact program.
[Rewrite evidence](../evidence/2026-12-04/other-models-provenance.md#heat-rewrite-transfer)

## Other executable model paths

| Subject | Established result | Remaining boundary |
| --- | --- | --- |
| Weighted graph processor | Recovered message and write rules, dynamic graph continuation, and a source → weights → source round trip, including an intentional route-changing edit. | Graph reductions, storage and event scheduling were supplied by the target runtime. |
| Qwen2.5-0.5B-Instruct | Standalone single-user text path covering tokenization, all decoder blocks, cache updates and generation. | Uses PyTorch tensor primitives and retains 493,880,289 learned scalars. |
| TinyLlama 1.1B Chat | Standalone single-user text path matched the current stock implementation. | Uses PyTorch and retains 1,099,850,763 learned scalars; historical archive discrepancies remain unresolved. |
| ESMFold research configuration | Sequence-to-structure execution from emitted code, with encoder, refinement, recycling and readouts. | Scope is the pinned structure-module-only research checkpoint with zero outer trunk blocks; learned arrays and PyTorch operations remain. |

The graph round trip passed **128/128 dynamic histories and routes** in both
original and edited arms, plus matched state interventions. Native transient
mistakes were preserved where fidelity required them.
[Graph evidence](../evidence/2026-12-04/other-models-provenance.md#weighted-graph-processor)

The composed text programs matched **72,854 tensor comparisons across 80 Qwen
trajectories** and **60,903 across 36 TinyLlama trajectories**. Each matched
framed prompt IDs and decoded output on 18 ordinary cases, plus 12 tokenizer
controls. These are executable-fidelity results, not evidence that the models'
general language computation has been reduced to a small set of laws.
[Decoder evidence](../evidence/2026-12-04/other-models-provenance.md#qwen-and-tinyllama)

The folding program ran without importing ESM or OpenFold. Emitted Python
reproduced a qualified 21-request output archive byte for byte with TorchScript
loading disabled. A later selected readout bundle retains **11,558,365 learned
scalars plus 384 sign bits**. Its readout stages reproduced from a qualified
predecessor, but two fresh attempts from the original checkpoint stopped after
host memory kills. Full cold recovery of that later composition remains open.
[Folding evidence](../evidence/2026-12-04/other-models-provenance.md#folding-research-configuration)

## Task extraction and state elimination

### A classifier acquired from live fallback

CE V0.5 started with no classifier installed. The 36th eligible fallback
triggered acquisition of a paired current-locker classifier from Qwen2.5-3B
observations. The task family, operand projection and admission rule were
supplied.

The candidate passed **48/48 independent qualification cases**. After
installation it answered **48/48 fresh supported requests** without Qwen,
compared with 22/48 for native Qwen on those requests. All 12 unsupported
requests preserved native fallback.

On the measured 60-request mixture, model calls fell from **60 to 12** and summed
warm request time fell from **28.685 to 14.885 seconds**, a 48.1% reduction.
Charging the complete incremental acquisition once left **6.977 seconds saved**.
This is one bounded classifier family; automatic discovery of its admission
boundary and operand projection remains open.
[Classifier evidence](../evidence/2026-12-04/other-models-provenance.md#classifier-acquisition)

### Exact removal of persistent Layer-0 KV state

On Qwen2.5-0.5B, the first layer's historical keys and values were regenerated
from retained token IDs and original call widths. Persistent Layer-0 KV storage
was eliminated. Both replacement arms matched full logits on 1,003
teacher-forced and 1,062 free-running calls, and all 24 greedy trajectories
matched.

Total persistent cache storage fell about **4.10%**, while measured decoding
became **29–30% slower**. Peak live memory increased at the 1,024-token case.
The result establishes state elimination; it did not establish a faster
decoder. Later selective-access candidates failed the registered native
precision gate and remain parked.
[KV evidence](../evidence/2026-12-04/other-models-provenance.md#kv-state-elimination)

## Results that remain partial or rejected

- **YOLOX-S:** a shared ordered spatial basis replaced the three head towers
  approximately. On 1,024 locked COCO images, native AP was 41.94, the structured
  replacement 39.06, and matched conventional distillation 39.34. The structured
  arm used 20.35% fewer dense MACs and 10.85% less active model data, but missed
  the quality limits. Matched CPU forward-plus-NMS median was 86.00 ms versus
  91.98 ms native on a Ryzen 9 5900X with four pinned physical cores. The branch
  is frozen; competitive extraction remains open.
  [YOLOX evidence](../evidence/2026-12-04/other-models-provenance.md#yolox-s)
- **OLMoE expert extraction:** the tested rank-64 output family was excluded on
  the recorded panel: even its output oracle left 76.0% normalized error. A
  quadratic component was recovered on an eight-dimensional slice, but no
  natural-input expert replacement qualified. The branch is parked.
  [MoE evidence](../evidence/2026-12-04/other-models-provenance.md#olmoe-expert)
- **Semantic model repair:** classifier supervision improved response format
  but reduced fresh task accuracy from 25/48 to 17/48. Preservation and
  re-extraction gates failed. The extracted classifier remains qualified.
  [Repair evidence](../evidence/2026-12-04/other-models-provenance.md#semantic-model-repair)
- **Structural quantization:** three-bit state was the lowest tested precision
  preserving the complete finite contract across three frozen checkpoints.
  Two-bit and ternary variants failed the full contract. No end-to-end speedup
  was established.
  [Precision evidence](../evidence/2026-12-04/other-models-provenance.md#structural-quantization)
- **Semantic interface extraction:** a redundant copy of a procedure's operation
  declaration could be removed from its inventory entry while preserving all
  120 tested routes and returns. Charging the loader made the prototype
  644 bytes larger overall; no latency benefit was measured.
  [Interface evidence](../evidence/2026-12-04/other-models-provenance.md#semantic-interface-extraction)
