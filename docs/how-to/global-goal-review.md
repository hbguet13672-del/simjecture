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
selectively readable experiment evidence packets, current structure, resource inventories,
prior global review and remaining budgets. Large raw arrays remain explicitly uninspected
unless their contents have been examined or analyzed. Proxy behavior and execution success
cannot substitute for support of the original target.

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
    "interval_seconds": 3600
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
