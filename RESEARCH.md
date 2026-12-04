# Research scope

L-Wave investigates the recovery of executable computation from trained neural networks. The research distinguishes between recovering the computation a model performs and reproducing its behaviour through a different computation.

## Research questions

- Which operations and dependencies can be recovered from a trained network?
- When can recovered computation be expressed as mathematical or algorithmic source code?
- Which learned coefficients and representations remain necessary for execution?
- Can recovered programs execute independently of the original model and its numerical runtime?
- Where does the recovered representation fail to preserve the original computation?

## Levels of recovery

Recovery can take place at different levels. These are not interchangeable claims.

| Level | What is recovered |
| --- | --- |
| Computational graph | Operations, parameters and their dependencies. |
| Executable program | Source code that implements the recovered computation. |
| Independent execution | Execution without the original model or specified runtime dependencies. |
| Mathematical structure | A supported mathematical representation of the recovered computation. |
| Algorithmic structure | A supported procedure or rule that explains the computation. |

A program may reproduce a model's arithmetic while retaining all of its learned coefficients. This is a valid executable recovery, but it does not establish that the higher-level algorithm has been recovered.

Compression, performance improvements and improved interpretability are separate research questions. They are not requirements for executable recovery.

## Current results

The [December 2026 status](STATUS.md) records qualified executable recovery for
CLIP and trained heat programs alongside the mathematical work that remains
open. [Other model results](research/models-status.md) have their own boundaries:
runtime independence, task scope, numerical precision and retained learned data
must be read separately for each subject.

An encoded parameter table, a generator that reconstructs a known training run,
and a mathematical explanation of the learned function are different results.
Report which one an experiment establishes. Completion of a lowering or
packaging step does not close the broader decompilation investigation.

