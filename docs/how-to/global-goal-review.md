# Independent global goal review

The enhanced native workflow enables a fixed `global_goal_reviewer` role by default.
One root campaign reviewer covers its original investigation, parallel proof track and
all experimental branches. Each invocation uses a fresh read-only reviewer context and
the configured reviewer model. Its decisions and execution history persist across calls.

The default interval is **3600 seconds**. Slots are anchored to the campaign's start:
60, 120, 180 minutes, and so on. Worker turns, experiment counts and unchanged progress
do not alter this schedule. Reviews run alongside the worker and numerical processes.
Overrunning reviews are serialized; missed slots are counted and coalesced. Recovery
retries an interrupted slot once, without duplicating an already installed decision.
Reviews launch during the computation window. A study whose computation window is
shorter than one hour may finish without a periodic review; its existing independent
scientific and report reviews still apply.

## What it judges

Scientific correctness is a prerequisite. The reviewer identifies errors and material
uncertainties in equations, assumptions, units, model scope, numerical interpretation or
causal conclusions. It then compares how strongly the actual evidence addresses the
**original goal**, and what experiment would close the most important remaining gap.
Novelty, publication completeness and extra formal rigor are not scoring criteria.
Additional controls are requested when they can change the concrete goal judgment.
“No error identified” is an assessment, not a guarantee of error freedom.

The input contains both tracks' complete record indexes, frozen source references,
experiment evidence packets, current structure, resource inventories, prior global review
and remaining budgets. By default, the reviewer uses this evidence packet and retrieves
the exact sources needed for its assessment. It does not inventory or read every raw file
before deciding. Proxy behavior and execution success cannot substitute for support of
the target.

## Optional complete reading

`require_full_read=false` is the default. Set it to `true` explicitly to require the
following full-inventory reading gate. This can be costly for large numerical archives.
Numeric tables are then read through their complete values. Recognized
Athena cell-state files are decoded to complete value pages with the original field order,
float64 round-trip representation and lossless repetition counts for identical consecutive
cells. Numeric statistics and spatial bins assist navigation; they do not satisfy reading
coverage. Proxy behavior and execution success cannot substitute for support of the target.

With `require_full_read=true`, before any correction, reconstruction
or completion decision, the reviewer must read every inventoried source and record a
concrete finding and relevance note for each content identity. The host checks complete
byte coverage of original text or every decoded numerical value, binds the original source
and complete view by hash, and requires an independent finding for each content identity.
A filename, hash,
index, partial JSON selection or unverified summary does not satisfy this gate. Duplicate
bytes are read once with all aliases retained.

The inventory includes both research workspaces without a text-size cutoff, receipt-bound
inputs/outputs, scientific records, previous reports, operator guidance and journals.
Archives expand without filesystem extraction. PDF pages retain complete text plus visual
page images; animated images retain all frames. Images are delivered to the configured model.
PDF rendering uses Poppler when available or the bundled `pypdfium2` dependency. Credentials, installed
executables and caches are listed separately from scientific material. Unsupported or
unavailable material is an explicit blocker, never silently counted as read.

Use `read_required_material`, `read_review_asset`, `review_material_note` and
`review_reading_status`. Source pages count only after successful delivery to the model.
Reading progress and context persist in the invocation directory. A budget expiry with
unread sources remains incomplete and cannot install a plan. The currently supported
audited reader uses the built-in API backend. Delivery and interpretation records do not
prove comprehension or guarantee freedom from scientific error. Missing receipt-bound
inputs, changed artifact identities and scientific symlinks without a frozen local copy
also block completion.

Large inventories are read in byte-bounded fresh requests with up to 128 small source
segments per batch, then compact the reader's interpretations through bounded 256 KiB
summaries to a final memory no larger than 64 KiB, so prior pages are not replayed as an
ever-growing conversation.
Context-limit errors halve the next batch without recording undelivered content.
Completed source interpretations are resumable
and may be reused only for the same original goal, reviewer route and unchanged source
hash. The original request, response, coverage and per-source note remain auditable; a
reading cache never reuses a global verdict. A numerical scan or statistical summary alone
cannot complete the gate. Every complete decoded page still has to reach the reviewer;
unsupported formats and unread values remain explicit blockers.

With interventions enabled, this role has the highest experimental-design authority
over the main Worker, proof Worker and local Directors. It may discard every old approach
and install a complete replacement after assessing the evidence. The frozen research goal, authorized
total budget, scientific provenance and independent claim acceptance still apply.

Large campaign packets use a bounded index and immutable pages through `read_review_asset`.
The complete packet remains available with its original hash; it is not placed wholesale
into the model context.

For an observation run, set `interventions_enabled=false` in the study's
`global_goal_review` configuration while leaving `enabled=true`. Reviews retain the fixed
schedule and save full assessments and recommendations with `status="observed"` under
`global-goal-review/decisions/`. They do not replace research plans, stop experiments,
hold evidence, change resources, request completion or wake the Worker. Their recommendations
are not automatically included in Worker prompts. This setting is specific to that study;
new studies keep intervention authority enabled by default.

## What it can change

The role can replace the entire experimental plan and macro structure, abandon old branches,
files, methods and solvers, stop active experiments, and reallocate authorized storage and
parallel admissions between tracks. An explicit saved global decision can stop a numerical
job within its protected observation window; ordinary workers and local Directors retain their
simulation protections. This is a distinct host-validated permission, not `operator=True`.

Rebuilds preserve the original proposition, target observables, completion criteria,
hypothesis scope, tool permissions and actual resource ceilings. The native experiment
ledger is retained, so replacement does not reset consumed experimental budget. Old
structures are archived without requiring new branches to inherit their old lineage.
Abandonment removes resources from the active plan; provenance remains available.

The proof process itself may be retired using a proof TrackPlan with `action="retire"`
and no new experiments. Its jobs stop and its controller pauses. A later execution plan
can reopen a completed proof process within its original deadline; prior completion
records are archived. An old claim approval cannot skip new work assigned by a global
plan: the current plan must reach a new independent claim/report review.

A durable transaction blocks new admissions while structures are replaced and selected
stops are confirmed. Failed cancellation does not free a reservation. Transactions retry
after restart; another hourly review can still examine a blocked transaction. Stale worker
turns and Director decisions cannot reinstate a retired plan. A worker implements the new
design, records a fresh `next_test` note and calls:

```python
status = lab.global_review_status()
decision = status["active_plan"]["id"]
note = lab.note("Implementation and concrete next test for this global plan", kind="next_test")
lab.global_review_ack(decision, plan=note["id"])
```

If specific evidence has a scientific error or material uncertainty, its eligibility is
held in a separate ledger. The original receipt bytes are preserved. A fresh independent
claim review must address the recorded challenge before scientific credit is restored.
The global reviewer cannot self-approve a scientific claim or finish a study by assertion.

## Controls

The Workspace brief includes an enabled-by-default hourly-review checkbox. Workspace study
cards and the Monitor show the next slot, current review, goal gaps and applied controls.
The runtime switch persists across refresh and resume. Disabling revokes uncommitted
review results; committed experimental plans remain in force. Re-enabling schedules the
next future slot, without accumulating disabled-period catch-up calls.

Native launch JSON accepts:

```json
{
  "global_goal_review": {
    "enabled": true,
    "interval_seconds": 3600,
    "require_full_read": false
  }
}
```

Direct enhanced CLI studies accept `--global-goal-review`, `--no-global-goal-review` and
`--global-review-interval SECONDS`. Only an explicit operator change replaces a saved
switch or interval. A proof child is managed by the root reviewer and cannot recursively
dispatch another global role. The pinned original workflow retains its original engine.

Task state lives in `global-goal-review/`: configuration and time slots in `state.json`,
structured decisions in `decisions/`, local execution plans in `active-plan.json`, prior
agendas in `archives/`, and scientific eligibility holds in `evidence-holds.json`.
Reviewer prompts, frozen input indexes, responses and usage are retained in the supervisor's
`global-review-*` invocation directories. Usage is accounted under `global_reviewer`.

## Validation scope

Tests cover fixed slots, independent native CLI transport, disabling and recovery,
cross-track budget preservation, complete agenda replacement with real numerical receipts,
actual protected-process cancellation, failed controls, stale workers, scientific credit
hold/recovery, saved launch settings and desktop/mobile browser controls. Reviewer outputs
are explicit test doubles; these tests establish implementation behavior, not scientific
benefit or infallible scientific judgment.
