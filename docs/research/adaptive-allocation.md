# Evidence-driven resource allocation

New enhanced exploration studies use `allocation_policy=discrimination_cycle` by
default. Existing studies retain their frozen policy. The original question,
acceptance criteria, operator budget and independent scientific reviewers retain
their authority. This mechanism schedules research; it never accepts a claim.

## Literature read and the resulting design

The implementation follows decision-theoretic experimental design, with explicit
limits on which parts are mathematical methods and which are engineering policy.

| Primary source | Pages actually used | Consequence in Simjecture |
|---|---|---|
| Rainforth et al., *Modern Bayesian Experimental Design* (2024), [DOI 10.1214/23-STS915](https://doi.org/10.1214/23-STS915) | PDF 2–3, equations 1–4 and Figure 1 | Value belongs to the quantity being learned, including downstream predictions. A local finding can be useful without solving the root. Update designs conditional on existing observations. |
| Hainy et al., *Optimal Bayesian design for model discrimination via classification* (2022), [DOI 10.1007/s11222-022-10078-2](https://doi.org/10.1007/s11222-022-10078-2) | PDF 3–6, equations 2.1–2.5 | Compare concrete rivals using an explicit decision loss. Model discrimination differs from estimating a single parameter or maximizing an arbitrary activity count. |
| Terry et al., *Validation in fusion research: Towards guidelines and best practices* (2008), [DOI 10.1063/1.2928909](https://doi.org/10.1063/1.2928909) | PDF 6 and 8, qualification and primacy hierarchy | Restrict conclusions and allocation exits to the tested regime and observable. Diagnostic sensitivity and model qualification are part of a valid discriminator. |
| Ricci et al., *Methodology for turbulence code validation* (2011), [DOI 10.1063/1.3559436](https://doi.org/10.1063/1.3559436) | PDF 2–3, equations 1–4 | Keep numerical, input and measurement uncertainties distinct. Preserve multiple observables and their confidence; a good scalar fit does not certify the physical explanation. |

The first two papers define information gain and expected decision losses. This
implementation uses **conditional decision utility**, not an estimated calibrated
Bayesian information gain: Simjecture generally lacks validated likelihoods and
posterior model probabilities for its candidate plasma mechanisms. The model's
forecast probabilities and progress fractions remain explicitly uncalibrated.
No entropy, classifier accuracy or Bayes factor is fabricated from an LLM score.

The complete-cycle reservation and exit protocol below are our engineering
adaptation of those principles, not a reproduction of a published optimal
stopping theorem. The source PDFs, exact hashes, read excerpts and rendered
formula pages are recorded in the task's `literature/read-manifest.json`.

## Concrete questions beneath an unchanged root

The host projects the latest macro decomposition into `planning_issue_catalog`.
Each subproblem retains its question, criteria, parent and a deterministic ID
`agenda_<subproblem>`. If a study has directions but no macro tree, their actual
registered questions form the initial planning catalog. A root-only issue ledger
therefore no longer forces every useful experiment to promise final resolution.

Priorities divide a fixed mass among sibling questions; descendants divide their
parent's mass. Creating many children cannot mint extra utility. Resolving a
parent and advancing its children in the same scenario earns no duplicate credit.
These are planning identities, not new accepted scientific propositions.
The latest valid scoped `complete`/`deprioritize` exit sets that contrast's
remaining decision loss to zero. It cannot repeatedly earn the same gain in a
new forecast. Withdrawal restores its unresolved status; a new scientific scope
or an evidence-linked discriminating reactivation can earn new value.

The existing Worker can autonomously `decompose`/`supplement`/`split` questions and
rivals inside the frozen hypothesis scope, tree-depth and resource budgets.
Original root wording and original completion criteria remain immutable. If a
question cannot yet predict distinct observations, refine it before allocating a
large calculation; do not demand all experimental raw data as a universal gate.

## Strategy utility and the old zero-gain failure

Each conditional scenario can supply:

```json
{
  "outcome": "A qualified small response rules out this repair within the tested scope",
  "probability": 0.6,
  "resolves": [],
  "progress": {"agenda_hall_repair": 0.5}
}
```

`resolves` retains its full-issue meaning. `progress` declares a fraction of the
remaining decision loss removed, such as distinguishing a rival or removing a
confounder required for a later choice. It is not a truth probability. References
must use actual catalog or ledger identities. The host computes scenario utility
from those fractions and the fixed issue mass, then the probability-weighted mean
and interval bounds. Switching cost and downside risk remain in the ranking.
Feasible strategies are ranked by risk-adjusted expected gain per second of the
complete cycle. The opportunity price is the runner-up feasible positive gain
rate, in the same utility units. Root unresolved value divided by all remaining
time is reported diagnostically and does not automatically overprice a useful
local experiment. A positive route may be recommended when it is the only
feasible positive route; `robust_preference` stays false when its uncertainty or
an unknown alternative prevents a robust comparison.
Risk bounds use the configured risk coefficient. Fixed probabilities give the
exact forecast utility; interval probabilities use a conservative bound over
the allowed mean and downside, rather than reusing the point forecast's risk.

An entirely unmapped route with empty `resolves` and `progress` has **unknown**
utility, not zero utility. The result is `needs_local_value_forecasts`, exposes
the concrete issue catalog, and cannot earn a robust preference. The existing
Worker makes at most one bounded repair of such a comparison per evidence state.
For a genuinely useless route, provide `no_gain_reason`; its zero utility is then
explicit. Unknown alternatives remain in robustness comparisons.

`cycle_budget` includes preparation, execution, required controls, analysis,
review, reserve and a cost basis. The feasibility calculation uses at least the
larger of that total and the scalar route forecast, plus switching cost. A cheap
solver with unaffordable required interpretation is not a feasible complete test.

## Frozen discrimination cycle

Every new substantive direction in the default policy declares
`discrimination_cycle` before selection:

- A concrete macro target and explicit physical/diagnostic `scope`.
- A small ordered dependency graph of necessary steps, with phase, upper planning
  cost and purpose. Phases are preparation, execution, control, analysis and
  review. An unnecessary phase is omitted with an explicit reason, not forced.
- Prospective numerical exit conditions tied to declared output metrics and
  direction outcomes, including the required completed steps and next action.
- An inconclusive action and cost basis.

The host reserves unfinished steps and contingency for selected cycles. Other
directions cannot spend that reservation. Selection and native experiment
admission check the remaining full cycle, not only the next job. The campaign's
existing report reserve and hard compute cutoff remain authoritative.

`update_cycle` completes steps using actual same-direction terminal receipts or
current independent reviews. Independent controls require evidence distinct from
their dependency's receipt. Step order and evidence identity are revalidated;
an idempotent retry may repeat an already completed step after analysis without
comparing the control receipt against itself. Artifact tampering or withdrawal
removes the planning exit. Repeated output
reads do not become independent experiments or new scientific support.

The existing outcome reflection carries `cycle_update`; no additional reviewer
role is introduced. Completion is also available through `lab.explore`:

```python
lab.explore("update_cycle", {
    "direction": "bounded_hall_test",
    "completed_steps": {
        "matched_run": ["exp_main"],
        "resolution_control": ["exp_control"],
        "interpret": ["exp_control"]
    },
    "reason": "Recorded measurements and the necessary resolving control are complete"
})
```

The IDs above illustrate the interface; they must identify actual records.

## Allocation exits

An exit is a resource decision with authority `receipt-bound planning decision`.
It applies only to the same target, hypothesis set and scientific scope:

| Observation and qualification | Scheduling consequence |
|---|---|
| Response satisfies a frozen small-effect bound and necessary controls finish | `deprioritize`/`complete`: leave this contrast; a repeated successor needs a new discriminating control and evidence-linked reactivation. |
| A discriminating response survives the required controls | `pursue`: prioritize a scoped successor over unrelated proxy refinement. |
| A bound matches but required controls remain | `awaiting_controls`: reserve and prioritize the required interpretation work; do not accept the physical claim. |
| Missing locator, failed recovery, overlapping predictions or conflicting results | No decisive exit. Preserve the unknown and redesign the discriminator or record an explicit inconclusive handoff. |

For example, a persistent position offset with unmatched local states does not
establish residual formation memory. A cycle can require both the position bound
and a recovery metric. A small centerline Hall response cannot suppress tests of
a new geometry, a different observable or a different two-fluid term.

An explicit inconclusive exit releases the reservation and records actual
receipts plus concrete restart conditions:

```python
lab.explore("update_cycle", {
    "direction": "history_pair",
    "inconclusive": True,
    "evidence_refs": ["exp_history_pair"],
    "restart_conditions": ["Obtain comparable local states or test a different discriminator"],
    "reason": "The recorded offset remains confounded with continued local forcing"
})
```

Allocation changes affect subsequent admission and selection. They do not kill
running healthy solvers, modify simulation health protections, silently extend
budgets, revise old verdicts, or convert exploratory observations into accepted
claim evidence. An independently accepted scoped report still cannot close the
root problem.

## Verification

`tests/test_scientific_allocation.py` checks scope-bound reallocation, required
controls, missing data, continuing local forcing, withdrawal, complete-cycle
reservation, local utility, double counting and real process receipts changing
the native host's next selection. Tests use labelled fixtures and synthetic
forecasts; they do not establish faster scientific discovery.
