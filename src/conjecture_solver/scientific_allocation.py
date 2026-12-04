"""Receipt-bound research allocation and budgets for complete discrimination cycles.

Planning decisions never approve a claim. See docs/research/adaptive-allocation.md
for the decision-theoretic basis, explicit approximations and scope boundaries.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import defaultdict
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .scientific_contracts import Identifier, TasteModel, Text

Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Phase = Literal["preparation", "execution", "control", "analysis", "review"]
Action = Literal["continue", "pursue", "deprioritize", "complete", "inconclusive"]
PHASES = {"preparation", "execution", "control", "analysis", "review"}


def identity(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


class CycleBudget(TasteModel):
    """Upper planning costs, including the work needed to interpret the result."""

    preparation: Seconds
    execution: Seconds
    control: Seconds
    analysis: Seconds
    review: Seconds
    reserve: Seconds = 0.0
    basis: Text

    @property
    def total(self):
        return math.fsum(getattr(self, field) for field in PHASES) + self.reserve


class CycleStep(TasteModel):
    id: Identifier
    phase: Phase
    seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    depends_on: list[Identifier] = Field(default_factory=list, max_length=12)
    purpose: Text
    independent: bool = False


class MetricCondition(TasteModel):
    metric: Identifier
    lower: float | None = Field(default=None, allow_inf_nan=False)
    upper: float | None = Field(default=None, allow_inf_nan=False)
    absolute: bool = False
    equals: float | str | bool | None = None

    @model_validator(mode="after")
    def interval(self):
        if self.equals is not None:
            if self.lower is not None or self.upper is not None or self.absolute:
                raise ValueError("Use an exact observation or an interval, not both")
            return self
        if self.lower is None and self.upper is None:
            raise ValueError("A discrimination condition needs a numerical bound")
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError("Invalid discrimination interval")
        return self


class ExitRule(TasteModel):
    outcome: Identifier
    conditions: list[MetricCondition] = Field(min_length=1, max_length=16)
    action: Action
    requires_steps: list[Identifier] = Field(default_factory=list, max_length=12)
    next_action: Text


class DiscriminationCycle(TasteModel):
    target: Identifier = Field(description="Current macro subproblem ID; not a claim verdict")
    scope: dict[Identifier, float | str | bool] = Field(min_length=1, max_length=24)
    steps: list[CycleStep] = Field(min_length=1, max_length=12)
    omitted_phases: dict[Phase, Text] = Field(default_factory=dict)
    reserve_seconds: Seconds = 0.0
    exits: list[ExitRule] = Field(min_length=2, max_length=8)
    inconclusive_action: Text
    cost_basis: Text

    @model_validator(mode="after")
    def closed_design(self):
        steps = {s.id: s for s in self.steps}
        if len(steps) != len(self.steps):
            raise ValueError("Cycle step IDs must be distinct")
        phases = {s.phase for s in self.steps}
        if phases | self.omitted_phases.keys() != PHASES:
            raise ValueError("Budget every phase or explain why that phase is unnecessary")
        if phases & self.omitted_phases.keys():
            raise ValueError("A budgeted phase cannot also be omitted")
        if "execution" not in phases or "analysis" not in phases:
            raise ValueError("A discrimination cycle includes execution and analysis")
        done = set()
        for step in self.steps:
            if set(step.depends_on) - done:
                raise ValueError("Cycle dependencies must refer to distinct earlier steps")
            done.add(step.id)
        if len({rule.outcome for rule in self.exits}) != len(self.exits):
            raise ValueError("Give one exit rule for each distinct outcome")
        if any(set(rule.requires_steps) - steps.keys() for rule in self.exits):
            raise ValueError("Exit rules must refer to declared cycle steps")
        return self


class CycleUpdate(TasteModel):
    direction: Identifier
    completed_steps: dict[Identifier, list[Identifier]] = Field(default_factory=dict, max_length=12)
    inconclusive: bool = False
    evidence_refs: list[Identifier] = Field(default_factory=list, max_length=16)
    restart_conditions: list[Text] = Field(default_factory=list, max_length=8)
    reason: Text

    @model_validator(mode="after")
    def justified_update(self):
        if not self.completed_steps and not self.inconclusive:
            raise ValueError("Complete a recorded step or retain an explicit inconclusive cycle")
        if self.inconclusive and (not self.evidence_refs or not self.restart_conditions):
            raise ValueError(
                "Inconclusive exits cite actual receipts and concrete restart conditions"
            )
        return self


class AllocationReactivation(TasteModel):
    evidence_refs: list[Identifier] = Field(min_length=1, max_length=16)
    changed_control: Text
    different_possible_decision: Text


def validate_cycle(row, state):
    cycle = row.get("discrimination_cycle")
    if not cycle:
        return
    cycle = DiscriminationCycle.model_validate(cycle)
    current = state.get("goal_search", {}).get("decompositions", [])
    problems = {p["id"]: p for p in current[-1]["subproblems"]} if current else {}
    if problems and cycle.target not in problems:
        raise ValueError("A cycle target must be a current subproblem; refine the agenda first")
    if row.get("subproblem") and cycle.target != row["subproblem"]:
        raise ValueError("The cycle must address the direction's actual subproblem")
    for rule in cycle.exits:
        if rule.outcome not in row["outcomes"]:
            raise ValueError("Cycle exit must name a prospective direction outcome")
        if any(c.metric not in row.get("metrics", {}) for c in rule.conditions):
            raise ValueError("Cycle exits use declared, receipt-backed metrics")


def _checked(state, ref):
    row = state.get("evidence", {}).get(ref)
    return row if row and row["status"] in {"checked_observation", "checked_diagnostic"} else None


def _basis_record(service, state, ref):
    value = state.get("evidence", {}).get(ref) or state.get("reviews", {}).get(ref)
    if value:
        return value
    return next(
        (
            row
            for kind in ("methods", "report_requests")
            for row in service._all(kind)
            if row["id"] == ref
        ),
        ref,
    )


def _scoped_report_valid(service, state, direction, ref):
    if not ref.startswith("report_") or not hasattr(service, "report_assessment_status"):
        return False
    try:
        record = service.report_assessment_status(ref)
        if (
            record.get("status") != "resolved"
            or record.get("assessment", {}).get("decision") != "accepted"
            or not record.get("current_report_unchanged")
        ):
            return False
        packet = json.loads((service.root / record["packet"]).read_text())
        cycle = state["directions"][direction]["discrimination_cycle"]
        target = packet.get("review_target", {}).get("node", {}).get("id")
        if target != cycle["target"]:
            return False
        included = dict(packet["record_identity"]["records"]["experiments"])
        actual = {
            e
            for e, row in state["evidence"].items()
            if row["direction"] == direction and _checked(state, e)
        }
        return bool(actual) and all(
            included.get(e)
            == hashlib.sha256(
                (service.root / "experiments" / (e + ".json")).read_bytes()
            ).hexdigest()
            for e in actual
        )
    except (OSError, ValueError, KeyError):
        return False


def _completion_valid(service, state, direction, step, refs):
    if not refs or len(set(refs)) != len(refs):
        return False
    for ref in refs:
        receipt = _checked(state, ref)
        if receipt and receipt["direction"] == direction and step["phase"] != "review":
            continue
        review = state.get("reviews", {}).get(ref)
        if review and review["direction"] == direction and step["phase"] == "review":
            continue
        # Existing method reviewers may complete a qualification/review phase.
        method = next((m for m in service._all("methods") if m["id"] == ref), None)
        if method and step["phase"] in {"control", "review"}:
            status = method.get("status") == "resolved"
            result = method.get("assessment") or method.get("verdict") or {}
            linked = set(method.get("validation_experiments", []))
            if method.get("retrospective_experiment"):
                linked.add(method["retrospective_experiment"])
            actual = {
                e
                for e, r in state.get("evidence", {}).items()
                if r["direction"] == direction and _checked(state, e)
            }
            if (
                status
                and result.get("decision") == "continue"
                and linked & actual
                and not result.get("prerequisites")
                and not result.get("evidence_requests")
            ):
                continue
        if step["phase"] == "review" and _scoped_report_valid(service, state, direction, ref):
            continue
        return False
    return True


def update_cycle(service, state, spec):
    row = state["directions"].get(spec.direction, {})
    cycle = row.get("discrimination_cycle")
    if not cycle or not row.get("plan"):
        raise ValueError("Update the selected direction's frozen discrimination cycle")
    if spec.inconclusive:
        if spec.direction in state.get("pending_directions", []):
            raise ValueError("Await the active job before closing its allocation cycle")
        receipts = [state.get("evidence", {}).get(ref) for ref in spec.evidence_refs]
        if any(not r or r["direction"] != spec.direction for r in receipts):
            raise ValueError(
                "Inconclusive cycle exits need actual same-direction terminal receipts"
            )
        state.setdefault("allocation_handoffs", {})[spec.direction] = dict(
            refs=spec.evidence_refs,
            basis=identity(receipts),
            reason=spec.reason,
            restart_conditions=spec.restart_conditions,
        )
    steps = {s["id"]: s for s in cycle["steps"]}
    if set(spec.completed_steps) - steps.keys():
        raise ValueError("Complete only declared discrimination-cycle steps")
    updates = state.get("allocation_completions", {}).get(spec.direction, {})
    proposed = dict(updates)
    for key in steps:
        if key not in spec.completed_steps:
            continue
        refs = sorted(spec.completed_steps[key])
        if not _completion_valid(service, state, spec.direction, steps[key], refs):
            raise ValueError("Cycle completion requires current same-direction receipts or reviews")
        if set(steps[key]["depends_on"]) - proposed.keys():
            raise ValueError("Complete required predecessor steps before this cycle step")
        ancestors = set(steps[key]["depends_on"])
        pending = list(ancestors)
        while pending:
            for parent in steps[pending.pop()]["depends_on"]:
                if parent not in ancestors:
                    ancestors.add(parent)
                    pending.append(parent)
        # Existing self and downstream records are legitimate on retries. Only
        # predecessor executions determine whether this control is independent.
        prior_refs = {ref for parent in ancestors for ref in proposed[parent]["refs"]}
        if not ancestors:
            # Legacy cycles may omit dependency edges. Compare independent
            # controls against ordinary execution, never against themselves or
            # analysis/review steps that legitimately consume their outputs.
            prior_refs = {
                ref for other, completed in proposed.items()
                if other != key and steps[other]["phase"] == "execution"
                and not steps[other].get("independent")
                for ref in completed["refs"]
            }
        if steps[key].get("independent") and not (set(refs) - prior_refs):
            raise ValueError("An independent control needs distinct receipt evidence")
        proposed[key] = dict(
            refs=refs,
            basis=identity([_basis_record(service, state, r) for r in refs]),
        )
    if proposed != updates:
        state.setdefault("allocation_completions", {})[spec.direction] = proposed
        state["events"].append(
            dict(
                kind="allocation_cycle_update",
                node_id=spec.direction,
                summary=spec.reason,
                record_id=row["plan"],
                source=None,
                target=None,
                at=time.time(),
            )
        )


def _matches(condition, metrics):
    value = metrics.get(condition["metric"])
    if condition.get("equals") is not None:
        expected = condition["equals"]
        return type(value) is type(expected) and value == expected
    if type(value) not in (int, float) or not math.isfinite(value):
        return False
    value = abs(value) if condition.get("absolute") else value
    return (condition.get("lower") is None or value >= condition["lower"]) and (
        condition.get("upper") is None or value <= condition["upper"]
    )


def cycle_status(service, state, direction):
    row = state["directions"][direction]
    cycle = row.get("discrimination_cycle")
    if not cycle:
        return None
    completions = state.get("allocation_completions", {}).get(direction, {})
    done = set()
    for step in cycle["steps"]:
        completion = completions.get(step["id"], {})
        basis = identity([_basis_record(service, state, r) for r in completion.get("refs", [])])
        if (
            completion
            and not (set(step["depends_on"]) - done)
            and completion["basis"] == basis
            and _completion_valid(service, state, direction, step, completion["refs"])
        ):
            done.add(step["id"])
    remaining = sum(s["seconds"] for s in cycle["steps"] if s["id"] not in done)
    execution = sum(
        s["seconds"] for s in cycle["steps"] if s["id"] not in done and s["phase"] == "execution"
    )
    if execution and row.get("cost_calibrations"):
        measured = (
            row["cost_calibrations"][-1].get("forecast", {}).get("estimated_total_seconds", 0)
        )
        remaining += max(0, measured - execution)
    observations = [
        r
        for r in state.get("evidence", {}).values()
        if r["direction"] == direction and _checked(state, r["experiment"])
    ]
    matches = []
    for receipt in observations:
        for rule in cycle["exits"]:
            if all(_matches(c, receipt["observed_metrics"]) for c in rule["conditions"]):
                matches.append((receipt, rule))
    actions = {rule["action"] for _, rule in matches if rule["action"] != "inconclusive"}
    ready = [(r, rule) for r, rule in matches if not (set(rule["requires_steps"]) - done)]
    # Every phase needed for interpretation must finish before a decisive allocation exit.
    ready = [
        (r, rule)
        for r, rule in ready
        if rule["action"] in {"continue", "inconclusive"} or len(done) == len(cycle["steps"])
    ]
    chosen = ready[-1] if ready and len(actions) <= 1 else None
    action = chosen[1]["action"] if chosen else None
    handoff = state.get("allocation_handoffs", {}).get(direction)
    closed_unknown = bool(
        handoff
        and handoff["basis"]
        == identity([state.get("evidence", {}).get(ref) for ref in handoff["refs"]])
    )
    if closed_unknown and not chosen:
        action, remaining = "inconclusive", 0
    family = identity([cycle["target"], cycle["scope"], sorted(row.get("hypothesis_ids", []))])
    if len(actions) > 1:
        status = "conflicting_results"
    elif chosen or closed_unknown:
        status = action
    elif matches:
        status = "awaiting_controls"
    else:
        status = "inconclusive" if observations else "planned"
    return dict(
        direction=direction,
        target=cycle["target"],
        family=family,
        scope=cycle["scope"],
        completed_steps=sorted(done),
        remaining_seconds=remaining + cycle["reserve_seconds"] if remaining else 0,
        matched_outcomes=sorted({rule["outcome"] for _, rule in matches}),
        status=status,
        at=row.get("selected_at", row.get("proposed_at", 0)),
        action=action,
        evidence_refs=[chosen[0]["experiment"]]
        if chosen
        else handoff["refs"]
        if closed_unknown
        else [],
        next_action=chosen[1]["next_action"]
        if chosen
        else "; ".join(handoff["restart_conditions"])
        if closed_unknown
        else cycle["inconclusive_action"],
        authority="receipt-bound planning decision; never scientific acceptance",
    )


def allocation_projection(service, state):
    return {
        name: result
        for name in state.get("directions", {})
        if (result := cycle_status(service, state, name)) is not None
    }


def allocation_rank(service, state, ranked, remaining):
    cycles = allocation_projection(service, state)
    policy = (service.manifest.get("free_exploration") or {}).get("allocation_policy", "legacy")
    decisions = defaultdict(list)
    for result in cycles.values():
        if result["action"]:
            decisions[result["family"]].append(result)
    for entry in ranked:
        row = state["directions"][entry["direction"]]
        result = cycles.get(row["id"])
        entry["allocation_priority"] = 1
        if result is None:
            if policy == "discrimination_cycle" and entry["eligible"]:
                entry.update(
                    eligible=False,
                    reason="Declare the minimal complete discrimination_cycle before selection",
                )
            continue
        entry["discrimination_cycle"] = result
        # Reservations belong to selected, unfinished cycles; no active job is killed.
        reserved = sum(
            c["remaining_seconds"]
            for key, c in cycles.items()
            if key != row["id"]
            and state["directions"][key].get("plan")
            and c["action"] not in {"complete", "deprioritize", "inconclusive"}
        )
        entry["cycle_reservation_seconds"] = reserved
        if result["remaining_seconds"] + reserved > remaining and entry["eligible"]:
            entry.update(
                eligible=False,
                fits=False,
                reason="Complete discrimination cycle and existing reservations exceed budget",
            )
        family = decisions.get(result["family"], [])
        latest = max(family, key=lambda c: c["at"]) if family else None
        actions = {latest["action"]} if latest else set()
        if actions & {"complete", "deprioritize"}:
            entry["allocation_priority"] = 2
            if not row.get("allocation_reactivation") and entry["eligible"]:
                entry.update(
                    eligible=False,
                    reason="This scoped contrast has reached its planning exit; "
                    "cite a new discriminating control to reactivate it",
                )
        elif "pursue" in actions or result["status"] == "awaiting_controls":
            entry["allocation_priority"] = 0
    return sorted(ranked, key=lambda r: (not r["eligible"], r["allocation_priority"]))


def cycle_admission(service, state, direction):
    from .research_finalization import execution_deadline

    result = cycle_status(service, state, direction)
    if result is None:
        return
    remaining = max(0, execution_deadline(service.manifest) - time.time())
    reserved = sum(
        c["remaining_seconds"]
        for key, c in allocation_projection(service, state).items()
        if key != direction
        and state["directions"][key].get("plan")
        and c["action"] not in {"complete", "deprioritize", "pursue", "inconclusive"}
    )
    if result["action"] in {"complete", "deprioritize", "pursue", "inconclusive"}:
        raise ValueError(
            "Cycle reached its planning exit; propose a scoped successor before running"
        )
    if result["remaining_seconds"] + reserved > remaining:
        raise ValueError(
            "Remaining discrimination controls/analysis cannot fit; replan or retain "
            "an explicit inconclusive result before admitting another experiment"
        )


def planning_targets(state):
    """Expand an unchanged root into bounded planning questions without new truth claims."""
    revisions = state.get("goal_search", {}).get("decompositions", [])
    nodes = {p["id"]: p for p in revisions[-1]["subproblems"]} if revisions else {}
    if not nodes:
        nodes = {
            name: dict(
                id=name,
                parent="root",
                question=row["question"],
                priority=1.0,
                success_criteria=[row["decision_target"]],
            )
            for name, row in state.get("directions", {}).items()
        }
    else:
        # Concrete experiment questions refine even a coarse macro leaf. Identical
        # scoped contrasts share a child; many renamed tests cannot create value.
        grouped = {}
        for row in state.get("directions", {}).values():
            cycle = row.get("discrimination_cycle")
            target = cycle["target"] if cycle else row.get("subproblem")
            if target not in nodes:
                continue
            scope = cycle["scope"] if cycle else row.get("observable")
            contrast = identity([target, scope, sorted(row.get("hypothesis_ids", []))])
            grouped.setdefault(contrast, (target, row))
        for contrast, (target, row) in grouped.items():
            name = "contrast_" + contrast[:24]
            nodes[name] = dict(
                id=name,
                parent=target,
                allocation_family=contrast,
                question=row["question"],
                priority=1.0,
                success_criteria=[row["decision_target"]],
            )
    children = defaultdict(list)
    for node in nodes.values():
        children[node.get("parent", "root")].append(node["id"])
    weights = {}

    def distribute(parent, mass):
        siblings = children[parent]
        total = sum(nodes[n].get("priority", 0.5) for n in siblings)
        for name in siblings:
            share = mass * (
                nodes[name].get("priority", 0.5) / total if total else 1 / len(siblings)
            )
            weights[name] = share
            if name in children:
                distribute(name, share)

    distribute("root", 1.0)
    targets = {}
    for name, node in nodes.items():
        identifier = "agenda_" + name if len(name) <= 89 else "agenda_" + identity(name)[:24]
        targets[identifier] = dict(
            id=identifier,
            source_id=name,
            parent=node.get("parent", "root"),
            question=node["question"][:600],
            weight=weights.get(name, 0),
            leaf=name not in children,
            criteria=[criterion[:300] for criterion in node.get("success_criteria", [])[:3]],
            details="Current exploration tree: " + name,
            allocation_family=node.get("allocation_family"),
            authority="planning only; original question and verdict unchanged",
        )
    return targets
