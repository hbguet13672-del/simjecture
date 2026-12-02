# Simulation health and long-run decisions

The enhanced native workflow uses `simulation_policy.mode = health_review`.
New launches and resumes install this policy in `research.json`; recorded execution requests
copy it into the experiment receipt and remote worker specification. The pinned original
workflow retains its separate engine.

A `lab.run(timeout=...)` value is a planning estimate under this policy. The executor runs
within the campaign compute deadline and the existing resource reservation. It does not
terminate a healthy simulation when the estimate expires. The monitor samples process-tree
CPU activity, resident memory, output sizes and declared native progress. Missing output,
missing telemetry, slow progress or an uncertain ETA alone does not establish failure.

Automated cancellation is protected for the first **7200 seconds (two hours) of actual execution**
in new studies. Previously recorded one-hour policies remain readable and retain their recorded
threshold; a new continuation uses the two-hour default. An explicit operator update may
also select the new threshold for future experiments in an existing study, while previously
recorded experiment policies remain unchanged.
After that point the director must record a `simulation_assessments` entry for every job
whose `simulation_review.review_due` is true. Each entry identifies the experiment, chooses
`continue` or `stop`, and states health, scientific necessity, a rationale and observation
references. `stop_experiments` must agree with a matching stop assessment. A continuation
keeps the current process running and schedules another review (normally after 900 seconds).
Crossing two hours is a review trigger, never an automatic stop.
An overdue execution review takes priority over a pending early-delivery assessment;
the delivery request remains queued for the next director decision.

Managed Python drivers receive a read-only `sitecustomize.py` hook. It removes local timeout
arguments from `subprocess.run`, `call`, `check_call` and `check_output`, including child Python
processes that inherit the managed environment. The execution receipt records the hook hash.
The frozen simulation source remains unchanged. Ordinary `Popen.wait`/`communicate` polling
retains its normal semantics; drivers must not implement private kill timers using those,
shell `timeout`, alarms or native solver wall limits. Such embedded timers require a driver
repair because the host cannot override arbitrary native code.

Explicit operator cancellation, the campaign compute deadline, memory/storage enforcement,
and numerical errors retain their normal behavior. The policy never converts unfinished
execution into a completed numerical result or scientific support. Direct low-level API
users can opt in with `enable_health_review(service)`; enhanced CLI and UI launches do so
automatically.

An ended investigation can be reopened in its original directory with the host-only
`research_budget.reopen_budget(root, hours=6, key=..., reason=...)` operation, followed by
`resume_native(root)`. This requires explicit operator authorization and no live controller
or active experiment. It starts the additional clock at reopening, preserves the study ID,
research tree and scientific receipts, and archives the earlier controller, report closeout
and handoff before restoring research. A repeated request key grants time only once.
