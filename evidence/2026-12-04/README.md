# December 4 publication evidence

This directory contains records from the December 2–3 CLIP and heat research runs, selected earlier research excerpts, and separate checks performed for the 4 December public export.
Local path prefixes in JSON fields and keys were replaced with placeholder
labels. Remaining absolute local paths were replaced with `<local-path>`.
The compact and PCMC receipts omit local compiler host, queue request
and proposal identifiers where present. Timing values, panel measurements,
hashes and numerical comparisons retain the recorded values. Paths in
hash dictionaries identify the original artifacts, some of which were
supplied only to the evaluator.

## CLIP

Warm medians in milliseconds for the matched four-path run on Ryzen 9
5900X and RTX 3080. The comparison used one resident worker at a time,
eight rounds per shape with reversed arm order, and FP32 on all four
arms. Warm requests include raw preprocessing, device transfers and
synchronization where applicable, and host delivery of all six outputs.

| Images × texts | PyTorch CPU | L-Wave CPU | PyTorch CUDA | L-Wave CUDA |
| --- | ---: | ---: | ---: | ---: |
| 1 × 2 | 89.81 | 51.20 | 8.16 | 4.34 |
| 2 × 1 | 94.93 | 73.04 | 9.17 | 5.81 |
| 3 × 4 | 159.40 | 102.27 | 11.68 | 7.95 |
| First result, seconds | 7.03 | 0.84 | 8.30 | 1.88 |

The first-result medians pool three fresh-process rounds with normal OS
caching. Timing includes startup, input decoding, initialization, inference,
device upload where applicable, and output serialization. See the
[summary](clip/four-way-summary.json), [warm rounds](clip/four-way-warm.jsonl),
[first-result rounds](clip/four-way-cold.jsonl) and
[device record](clip/cuda-device.csv).

- [CUDA qualification](clip/four-way-qualification.json) covers 18 cases
  and comparisons against both PyTorch backends for each CUDA variant.
  FP32 prefix and full text passed endpoint-specific relative-L2 and
  absolute-error limits. Scores with a reference gap over 0.02 kept
  their ordering. TF32 had 32 rejected endpoint checks per reference.
- [CPU prefix qualification](clip/cpu-prefix-qualification.json),
  [full-text qualification](clip/cpu-full-text-qualification.json) and
  [dense selector comparison](clip/cpu-prefix-selectors.json) preserve
  the CPU bitwise panels.
- [CPU prefix timings](clip/cpu-prefix-timings.jsonl) and
  [CPU full-text timings](clip/cpu-full-text-timings.jsonl) are a separate
  comparison using recovered sequential coefficient IR as the baseline.
  The prefix run's first-result median was 3.576 s for that baseline
  and 0.742 s for compiled CPU over six pairs.
- [Compact cold confirmation](clip/compact-cold-confirmation.json),
  [detached comparison](clip/compact-detached.json) and
  [delivery hashes](clip/compact-bundle.sha256) document the later
  20-file compact build. The
  [PCMC qualification](clip-pcmc-qualification.json) records 2,356,720
  residual magnitude corrections and a 3,638,428-byte patch magnitude
  packet. These builds are separate from the benchmark operand image.

The [public CPU smoke receipt](clip/public-cpu-smoke.json) verifies the
rebuilt image and one archived 1×2 request through the published CLI.

## Heat

The exact seed-612131 lift is documented in the
[training receipt](heat/training.json), [sealed hashes](heat/sealed.json),
[native baseline](heat/native-native-qualification.json),
[recursive lineage](heat/native-result.json),
[round-three qualification](heat/round-3-qualification.json) and
[isolated verdict](heat/isolated.json). The
[isolated held tape](heat/isolated-tape.json) makes those archived fields
available for comparison with the public libm adaptation. The
[public Clang replay](heat/public-clang-replay.json) gives the measured
word differences for that adaptation.

The [independent GCC replay](heat/public-gcc-replay.json) records the same
6,231/6,244 exact field-word matches and maximum absolute difference for a
GCC 14.2/glibc 2.41 build on separate compute. Both public-export checks report
measured differences and do not claim a bitwise pass.

## Further research records

- [CLIP provenance and compact representations](clip-provenance.md)
- [Other model evidence excerpts](other-models-provenance.md)
- [Machine-readable model status](other-models.json)
- [Research workbench status and report provenance](../../research/workbench.md)
