# Publication roadmap

Updated 4 December 2026.

The maintainer is stepping back for a while. This roadmap records the remaining work and does not promise a delivery schedule.

## Current public snapshot

- [CLIP ViT-B/32](models/clip-vit-b32/README.md): recovered CPU and CUDA sources, the pinned upstream subject, build instructions, numerical qualification, and the matched runtime comparison.
- [Heat](models/heat/README.md): a portable libm adaptation of the recovered program, its export replay, and the original prospective stripped-executable receipts.
- [Research status](STATUS.md): the distinction between executable recovery and unresolved mathematical structure.
- [Other models](research/models-status.md): supported results, rejected candidates, remaining runtime dependencies, and publication boundaries.
- [Evidence](evidence/2026-12-04/README.md): selected receipts and their provenance.

The original ESMFold-first publication plan is superseded by this snapshot. ESMFold remains a possible later demonstration; no recovered ESMFold implementation is distributed here.

## Remaining research

### Explain the retained learned computation

Continue mathematical extraction on CLIP and heat. A small or fast executable can still encode almost all the learned parameters. Record the retained information and distinguish a generating rule from a reversible encoding or reconstruction of a known training run.

### Preserve intervention behavior

Test recovered rules under the input and coefficient edits required by each contract. Ordinary output agreement alone does not establish that an edited recovered component has the same effect as the original.

### Transfer known methods

Apply qualified methods to new checkpoints and programs with explicit applicability checks. Preserve refusals and counterexamples. A method that succeeds on one seed, topology, or machine grammar needs new evidence before receiving a broader claim.

### Make repeatable work automatic

Continue the shared research-workbench approach: retain findings, applicability conditions, procedures, numerical contracts, and verification records so known work can be replayed and unresolved questions can be identified. General autonomous decompilation remains an open goal.

[Current workbench scope](research/workbench.md)

## Further public artifacts

Publish additional models when their boundaries and reproduction material are ready. Each release should identify:

- The exact model, checkpoint hash, and upstream attribution.
- Recovered source, build instructions, required data, and runtime dependencies.
- Qualification panels, numerical limits, interventions, and failures.
- Benchmarks with hardware, precision, workload, timing boundary, and comparison baseline.
- Retained learned information and unresolved structure.
- Applicable component licenses and any redistribution conditions.

The public repository contains selected publication material. It is not a mirror of every internal experiment.

