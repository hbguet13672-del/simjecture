# Review failures without repeated rejection

Report acceptance uses `decision`, `summary` and `issues`. Optional goal coverage
and knowledge contribution annotations do not reject an otherwise valid report
assessment. Claim reviews likewise discard invalid optional planning annotations
while retaining their scientific judgment. Short explanations in the researcher's
language have no arbitrary minimum character count.

Original-goal completion scores remain available. A malformed score or a score
whose evidence no longer validates is skipped and recorded in the workflow
journal. It does not reject the scientific reflection, block experiment
settlement or trigger another model call solely to repair scoring. Core scientific
results and evidence integrity retain their normal validation.

A claim review that cannot produce a valid judgment is cancelled, with the
failure recorded. The supervisor continues to other requests and the Worker
instead of retrying a malformed response until the study pauses. Existing queued
requests with recorded transport errors receive the same cancellation on resume.
Cancellation issues no scientific verdict.

Malformed method reviews are also cancelled instead of automatically queued
again. Their optional pre-execution gate is removed for the unchanged method;
the result reviewer assesses the actual source and evidence. An explicit operator
requirement for independent method review still applies, and exploratory work
remains available. Progress reviews do not repeat a failed request against the
same scientific record; changed work can trigger a new assessment.

A report reviewer timeout leaves the report unreviewed. Explicitly calling
`lab.assess_report` again requeues the same immutable report packet, retaining the
failure history. It does not require changing report text to obtain a retry.
Actual scientific gaps remain report feedback; cancellation and transport errors
never become approval.
