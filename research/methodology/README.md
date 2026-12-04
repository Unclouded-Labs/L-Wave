# Research methodology

Each published experiment should identify the subject, the computation being recovered and the conditions under which the result is considered valid.

## Subject and boundary

Record the original model, checkpoint identifier, revision, relevant software versions, hardware and precision. Define the inputs, outputs and computational boundary. State which parts remain native.

## Recovery

Describe which observations were available during extraction, how candidate representations were obtained and which learned coefficients were retained. Distinguish observed dependencies from inferred structure.

## Qualification

Evaluate the frozen recovered program against the original computation on inputs not used to construct it. Where relevant, use controlled interventions to test whether the recovered components preserve the claimed dependencies.

Record numerical error, tolerances, tested input domains and failures. Claims of bitwise equivalence require exact comparison. Approximate equivalence requires explicit error bounds or measured errors and a stated test domain.

Independent execution must be demonstrated without the original components that the experiment claims to replace. Disclose remaining runtime dependencies and hardware restrictions.

## Publication

A published result should include sufficient source, instructions and evidence to reproduce its stated qualification, subject to applicable redistribution rights. Record the version of the recovered implementation and the subject used for comparison.

Report unsupported cases and negative results when they affect the interpretation of a finding. Do not treat agreement on a finite test panel as proof of unrestricted equivalence.

## Benchmarks

Identify the baseline implementation, hardware, software versions, precision,
batch shape and thread settings. Define whether timing includes preprocessing,
file decoding, transfers, synchronization, loading and serialization. Report
warm requests separately from fresh-process startup, with the number of trials
and the aggregation used.

A representation that has not been timed under the same protocol does not
inherit another build's performance. A faster control that fails numerical
qualification is not an accepted replacement.

## Public exports

Distinguish the original research artifact from an adaptation prepared for
publication. If a dependency, math kernel, data layout or build target changes,
identify the change and report the export's own verification separately. Copying
a recorded result into the repository does not mean that the run was repeated
while preparing the update.

Use immutable source revisions and content hashes where available. Mark selected
ledger excerpts as excerpts; do not present them as complete raw experiment
data. Remove private host paths from public material and document redactions.

