"""One evidence-linked agenda, experiment tree and selection authority for a study."""

from __future__ import annotations

import json
import math
import re
import time
import unicodedata
from collections import Counter, defaultdict
from contextlib import suppress
from itertools import combinations
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .research_continuation import steering
from .research_finalization import execution_deadline, report_status
from .research_notebook import ResearchNote
from .scientific_allocation import (
    AllocationReactivation,
    CycleUpdate,
    DiscriminationCycle,
    allocation_projection,
    allocation_rank,
    cycle_admission,
    update_cycle,
    validate_cycle,
)
from .scientific_cognition import _reviewed
from .scientific_contracts import (
    DEFAULT_TIE_TOLERANCE,
    EmpiricalCost,
    GoalObservable,
    GoalProgressAssessment,
    Identifier,
    JumpForecast,
    Prediction,
    ReductionSupport,
    TasteModel,
    Text,
    order_by_scientific_value,
)
from .scientific_contracts import (
    AgendaRefs as AgendaRefs,
)
from .scientific_contracts import (
    AgendaUnit as AgendaUnit,
)
from .scientific_contracts import (
    Decompose as Decompose,
)
from .scientific_contracts import (
    EvidenceTransfer as EvidenceTransfer,
)
from .scientific_contracts import (
    FreeExplorationConfig as FreeExplorationConfig,
)
from .scientific_contracts import (
    GoalSynthesis as GoalSynthesis,
)
from .scientific_contracts import (
    Hypothesis as Hypothesis,
)
from .scientific_contracts import (
    ScientificAssessment as ScientificAssessment,
)
from .scientific_contracts import (
    Subproblem as Subproblem,
)
from .scientific_state import Journal, digest

# Research agenda and scientific-value scheduling


AGENDA_MODELS = dict(
    decompose=Decompose,
    assess=ScientificAssessment,
    link_evidence=EvidenceTransfer,
    score_goal=GoalProgressAssessment,
)


def configuration(service):
    raw = service.manifest.get("free_exploration")
    return FreeExplorationConfig.model_validate(raw) if raw is not None else None


def initialize(service, state):
    config = configuration(service)
    if config is None:
        return
    frozen = config.model_dump(mode="json")
    if "goal_search" in state:
        if (
            FreeExplorationConfig.model_validate(state["goal_search"]["config"]).model_dump(
                mode="json"
            )
            != frozen
        ):
            raise ValueError("The goal exploration scope and search budgets are immutable")
        return
    state["goal_search"] = dict(
        config=frozen,
        decompositions=[],
        assignments={},
        transfers=[],
        assessments={},
        rollouts={},
        goal_reviews=[],
        selection_paths={},
    )


def _current(state):
    revisions = state["goal_search"]["decompositions"]
    return revisions[-1] if revisions else None


def _problems(state):
    current = _current(state)
    return {p["id"]: p for p in current["subproblems"]} if current else {}


def _leaves(state):
    problems = _problems(state)
    parents = {p["parent"] for p in problems.values()}
    return {key for key in problems if key not in parents}


def _refs(state):
    return {
        **{k: v for k, v in state["evidence"].items() if v["status"] == "checked_observation"},
        **state["reviews"],
        **state.get("review_feedback", {}),
    }


def _basis(state, refs):
    # Verified diagnostics can justify changing a plan without becoming accepted
    # scientific observations or claim evidence.
    known = _refs(state) | {
        key: value for key, value in state["evidence"].items()
        if value["status"] == "checked_diagnostic"
    }
    if not refs or len(set(refs)) != len(refs) or set(refs) - known.keys():
        raise ValueError("Cite distinct current scientific receipts or independent reviews")
    return digest({ref: known[ref] for ref in sorted(refs)})


def _notice(state, kind, summary, record):
    state["events"].append(
        dict(
            kind=kind,
            node_id="root",
            summary=summary,
            record_id=record,
            source=None,
            target=None,
            at=time.time(),
        )
    )


def widening_limit(config, visits):
    return max(
        config.initial_breadth,
        math.ceil(config.widening_constant * max(1, visits) ** config.widening_alpha),
    )


def _validate_problem_tree(spec, config):
    nodes = {p.id: p for p in spec.subproblems}
    if len(nodes) != len(spec.subproblems) or "root" in nodes:
        raise ValueError("Subproblem IDs must be unique and distinct from root")
    leaves = set(nodes) - {p.parent for p in nodes.values()}
    if len(leaves) < config.initial_breadth:
        raise ValueError("Decompose the goal into the configured breadth of subproblems")
    for node in nodes.values():
        if set(node.scope_refs) - config.hypothesis_scope.keys():
            raise ValueError("Subproblem scope must reference the frozen hypothesis range")
        if len({h.id for h in node.hypotheses}) != len(node.hypotheses):
            raise ValueError("Hypothesis IDs must be distinct within each subproblem")
        seen, parent = {node.id}, node.parent
        while parent != "root":
            if parent not in nodes or parent in seen:
                raise ValueError("Subproblem decomposition must be a rooted acyclic tree")
            seen.add(parent)
            parent = nodes[parent].parent
        if len(seen) > config.max_depth:
            raise ValueError("Subproblem tree exceeds the depth budget")
    return nodes


def decompose(service, state, spec):
    config = configuration(service)
    search = state["goal_search"]
    revisions = search["decompositions"]
    if state.get("pending"):
        raise ValueError("Await in-flight experiments before changing the macro decomposition")
    if len(revisions) >= config.max_decompositions:
        raise ValueError("Macro decomposition budget exhausted")
    if config.goal_execution_policy == "linked" and not revisions and not spec.target_observables:
        raise ValueError("Declare original-goal target_observables before experimental discovery")
    if not revisions:
        frozen_main = service.manifest.get("proof_parent", {}).get("main_proposition")
        if frozen_main:
            if spec.main_proposition and spec.main_proposition != frozen_main:
                raise ValueError(
                    "The parallel proof track must preserve the original main proposition"
                )
            spec.main_proposition = frozen_main
        if config.goal_scoring and not spec.main_proposition:
            raise ValueError("Define main_proposition before scoring support and refutation")
        if config.goal_scoring and not spec.goal_criteria:
            raise ValueError(
                "Define fixed goal_criteria for completion scoring of the original question"
            )
        if spec.goal_criteria and not math.isclose(
            sum(c.weight for c in spec.goal_criteria.values()), 1.0
        ):
            raise ValueError("Original-goal criterion weights must sum to one")
    else:
        original_proposition = revisions[0].get("main_proposition")
        if spec.main_proposition is None:
            spec.main_proposition = original_proposition
        elif original_proposition and spec.main_proposition != original_proposition:
            raise ValueError("Redecomposition cannot change the original main proposition")
        original = revisions[0].get("goal_criteria", {})
        if not spec.goal_criteria:
            from .scientific_contracts import GoalCriterion

            spec.goal_criteria = {k: GoalCriterion.model_validate(v) for k, v in original.items()}
        elif spec.model_dump(mode="json")["goal_criteria"] != original:
            raise ValueError(
                "Redecomposition cannot change the original completion criteria or weights"
            )
    nodes = _validate_problem_tree(spec, config)
    if nodes.keys() & state["directions"].keys():
        raise ValueError("Subproblem and experimental direction IDs must be distinct")
    if len(nodes) > config.max_directions:
        raise ValueError("Macro tree exceeds the branch budget")
    stats = statistics(service, state)
    children = defaultdict(int)
    for problem in nodes.values():
        children[problem.parent] += 1
    for parent, count in children.items():
        key = "root" if parent == "root" else "problem:" + parent
        if count > widening_limit(config, stats.get(key, {}).get("visits", 0)):
            raise ValueError("Macro expansion exceeds progressive widening")
    if not revisions:
        if spec.operation != "initial" or spec.evidence_refs or spec.lineage or spec.reassignments:
            raise ValueError("Start with an initial decomposition before experimental discovery")
    else:
        if spec.operation == "initial" or not config.dynamic_redecomposition:
            raise ValueError("Dynamic macro redecomposition is disabled or already initialized")
        _basis(state, spec.evidence_refs)
        prior_targets = {
            k: GoalObservable.model_validate(v).model_dump(mode="json")
            for k, v in revisions[-1].get("target_observables", {}).items()
        }
        if not spec.target_observables:
            # Reorganizing a research agenda cannot silently drop its target quantity.
            spec.target_observables = {
                key: GoalObservable.model_validate(value) for key, value in prior_targets.items()
            }
        elif prior_targets and spec.model_dump(mode="json")["target_observables"] != prior_targets:
            raise ValueError(
                "Macro redecomposition cannot redefine the original target observables"
            )
        old = _problems(state)
        if set(spec.lineage) - nodes.keys() or any(
            set(refs) - old.keys() for refs in spec.lineage.values()
        ):
            raise ValueError("Lineage must map current subproblems to their actual predecessors")
        predecessors = defaultdict(set)
        for key, refs in spec.lineage.items():
            for ref in refs:
                predecessors[ref].add(key)
        if spec.operation == "split" and not any(len(v) > 1 for v in predecessors.values()):
            raise ValueError("A split must identify multiple successors of an old subproblem")
        if spec.operation == "merge" and not any(len(set(v)) > 1 for v in spec.lineage.values()):
            raise ValueError("A merge must identify the multiple source subproblems")
        if spec.operation == "supplement" and not nodes.keys() - old.keys():
            raise ValueError("A supplement must add a new question decomposition direction")
        if spec.operation == "reprioritize":
            before = {k: {n: v for n, v in p.items() if n != "priority"} for k, p in old.items()}
            after = {k: p.model_dump(exclude={"priority"}) for k, p in nodes.items()}
            if before != after or all(old[k]["priority"] == p.priority for k, p in nodes.items()):
                raise ValueError("Reprioritization must change only subproblem priorities")
        if [p.model_dump() for p in spec.subproblems] == revisions[-1]["subproblems"]:
            raise ValueError("A macro revision must change the research structure or priorities")
        used = set(revisions[-1]["evidence_refs"])
        review = latest_goal_review(state)
        if not set(spec.evidence_refs) - used and not (
            review
            and not review["assessment"]["answered"]
            and review["decomposition_revision"] == revisions[-1]["revision"]
        ):
            raise ValueError("A macro revision needs new scientific evidence or synthesis feedback")
    assignments = dict(search["assignments"])
    if set(spec.reassignments) - state["directions"].keys():
        raise ValueError("Reassign only existing research directions")
    assignments.update(spec.reassignments)
    if any(problem not in nodes for problem in assignments.values()):
        raise ValueError("Explicitly reassign branches whose old subproblem is removed")
    for direction, target in assignments.items():
        row = state["directions"][direction]
        if set(row["scope_refs"]) - set(nodes[target].scope_refs):
            raise ValueError("Reassignment cannot silently broaden a branch's frozen scope")
        if direction not in spec.reassignments and not set(row["hypothesis_ids"]).issubset(
            h.id for h in nodes[target].hypotheses
        ):
            raise ValueError("Explicitly reassign branches when their candidate hypotheses change")
    row = dict(
        spec.model_dump(mode="json"),
        revision=len(revisions) + 1,
        evidence_sha256=_basis(state, spec.evidence_refs) if revisions else None,
        experiments_at_revision=sum(
            r["status"] == "checked_observation" for r in state["evidence"].values()
        ),
        diagnostics_at_revision=sum(
            r["status"] in {"checked_diagnostic", "inconclusive"}
            for r in state["evidence"].values()
        ),
        at=time.time(),
    )
    revisions.append(row)
    search["assignments"] = assignments
    _notice(state, "macro_decomposition", spec.rationale, "decomposition_" + str(row["revision"]))


def _direction_path(state, direction):
    row = state["directions"][direction]
    branch, seen = [], set()
    while row:
        if row["id"] in seen:
            raise ValueError("Cyclic direction ancestry")
        seen.add(row["id"])
        branch.append("direction:" + row["id"])
        row = state["directions"].get(row["parent"])
    problems = _problems(state)
    problem = state["goal_search"]["assignments"][direction]
    macro = []
    while problem != "root":
        macro.append("problem:" + problem)
        problem = problems[problem]["parent"]
    return ["root", *reversed(macro), *reversed(branch)]


def _goal_probe(state, row):
    return row.get("contribution_kind") == "direct" or bool(row.get("pilot_for"))


def _validate_goal_link(service, state, row, proposals):
    targets = _current(state).get("target_observables", {})
    matched = set(row.metrics) & targets.keys()
    if row.pilot_for and row.bridge_to not in {None, row.pilot_for}:
        raise ValueError("A pilot's bridge_to must name the same direct test as pilot_for")
    bridge = row.pilot_for or row.bridge_to
    if row.contribution_kind != "direct":
        target = proposals.get(bridge) or state["directions"].get(bridge)
        if target is None:
            raise ValueError(
                "Link every proxy/control/pilot via bridge_to to a concrete direct goal test"
            )
        target = target.model_dump(mode="json") if hasattr(target, "model_dump") else target
        if target["contribution_kind"] != "direct" or target.get("pilot_for"):
            raise ValueError("A bridge must terminate at a direct goal test, not another proxy")
        if not row.bridge_test:
            raise ValueError("Explain how the proxy or pilot changes the linked goal test")
        if row.pilot_for:
            matched = set(target["metrics"]) & targets.keys()
    elif row.pilot_for or row.bridge_to:
        raise ValueError("A direct goal test cannot also be a proxy or feasibility pilot")
    if row.contribution_kind == "direct" or row.pilot_for:
        required = {f for name in matched for f in targets[name].get("required_features", {})}
        missing = required - set(row.model_features)
        if missing:
            reduction = row.reduction
            if not reduction or missing - set(reduction.features):
                raise ValueError(
                    "Original-goal model features are missing: " + ", ".join(sorted(missing))
                )
            approved, _, _ = _reviewed(
                service,
                {r["id"]: r for r in service._all("reviews")},
                {r["id"]: r for r in service._all("experiments")},
            )
            review = approved.get(reduction.review, {})
            if (
                review.get("claim") != reduction.claim
                or review.get("verdict", {}).get("disposition") != "supported"
            ):
                raise ValueError(
                    "A reduction needs a current independent supported review of its named claim"
                )
    if row.pilot_for and row.estimated_seconds > configuration(service).pilot_max_seconds:
        raise ValueError(
            "A feasibility pilot must fit pilot_max_seconds; do not submit the full run as a pilot"
        )


def before_propose(service, state, spec):
    config = configuration(service)
    if config is None:
        return
    problems = _problems(state)
    if not problems:
        raise ValueError("First decompose the original scientific question at the macro level")
    if len(state["directions"]) + len(spec.directions) > config.max_directions:
        raise ValueError("Research direction budget exhausted")
    counts = defaultdict(int)
    for key, row in state["directions"].items():
        if (
            row.get("superseded_by")
            and row["status"] == "closed"
            and not row.get("plan")
            and row["superseded_by"]
            in ({r.id for r in spec.directions} | state["directions"].keys())
        ):
            # A literature revision replaces an unexecuted proposal in the widening slots.
            # Keep both IDs in the immutable history and the total direction budget.
            continue
        group = (state["goal_search"]["assignments"][key], row["parent"])
        counts[group] += 1
    stats = statistics(service, state)
    for row in spec.directions:
        if row.id in problems:
            raise ValueError("Subproblem and experimental direction IDs must be distinct")
        if row.subproblem not in problems or row.subproblem not in _leaves(state):
            raise ValueError("Bind each experimental branch to an active leaf subproblem")
        problem = problems[row.subproblem]
        if row.jump_forecast:
            criteria = state["goal_search"]["decompositions"][0].get("goal_criteria", {})
            if criteria and (
                not row.jump_forecast.criterion_refs
                or set(row.jump_forecast.criterion_refs) - criteria.keys()
            ):
                raise ValueError("A jump forecast must identify original-goal criterion_refs")
        if config.goal_execution_policy == "linked":
            _validate_goal_link(service, state, row, {r.id: r for r in spec.directions})
        targets = _current(state).get("target_observables", {})
        if targets:
            if row.contribution_kind == "direct":
                matched = set(row.metrics) & targets.keys()
                if not matched or any(
                    name not in row.measurement_definitions
                    or row.measurement_definitions[name].unit != targets[name]["unit"]
                    for name in matched
                ):
                    raise ValueError(
                        "A direct test must measure a declared target observable and unit"
                    )
            elif row.contribution_kind in {"prerequisite", "numerical_control"}:
                if not row.bridge_test:
                    raise ValueError(
                        "A prerequisite must name the subsequent test of the original goal"
                    )
            elif not row.discrimination_test:
                raise ValueError(
                    "A conditional constraint must state which competing decisions differ"
                )
        if not row.scope_refs or set(row.scope_refs) - set(problem["scope_refs"]):
            raise ValueError("Every branch must declare its frozen hypothesis scope")
        if not row.hypothesis_ids or set(row.hypothesis_ids) - {
            h["id"] for h in problem["hypotheses"]
        }:
            raise ValueError("Bind the experiment to actual candidate hypotheses of its subproblem")
        if any(p.mechanism not in {h["id"] for h in problem["hypotheses"]}
               for p in row.predictions):
            raise ValueError(
                "Each quantitative prediction must identify a frozen hypothesis of this subproblem"
            )
        if config.reward_policy == "bayesian_surprise" and len(row.belief_prior_samples) < 2:
            raise ValueError(
                "The surprise baseline requires prospective LLM boolean belief samples"
            )
        if row.scope_relation != "within_goal":
            raise ValueError("Goal-constrained exploration cannot authorize an out-of-scope pivot")
        parent_key = "problem:" + row.subproblem
        depth, parent = 1, row.parent
        while parent != "root":
            ancestor = state["directions"].get(parent)
            if ancestor is None:
                raise ValueError("A new experimental branch must have an existing parent")
            if state["goal_search"]["assignments"][parent] != row.subproblem:
                raise ValueError("A child direction must stay in its parent's current subproblem")
            parent_key = "direction:" + row.parent
            depth += 1
            parent = ancestor["parent"]
        macro_depth = 1
        parent = problem["parent"]
        while parent != "root":
            macro_depth += 1
            parent = problems[parent]["parent"]
        if depth + macro_depth > config.max_depth:
            raise ValueError("Research tree exceeds the depth budget")
        group = row.subproblem, row.parent
        counts[group] += 1
        if counts[group] > widening_limit(config, stats.get(parent_key, {}).get("visits", 0)):
            raise ValueError("Direction expansion exceeds progressive widening")


def after_propose(state, spec):
    if "goal_search" in state:
        state["goal_search"]["assignments"].update(
            {row.id: row.subproblem for row in spec.directions}
        )


def link_evidence(service, state, spec):
    if not configuration(service).cross_branch_evidence:
        raise ValueError("Cross-branch evidence is disabled for this ablation")
    source = state["directions"].get(spec.source)
    target = state["directions"].get(spec.target)
    if source is None or target is None or spec.source == spec.target:
        raise ValueError("An evidence link must connect two distinct existing branches")
    if not source["evidence_context"] or source["evidence_context"] != target["evidence_context"]:
        raise ValueError("Cross-branch transfer requires an identical declared physical context")
    if set(source["scope_refs"]) != set(target["scope_refs"]):
        raise ValueError("Cross-branch transfer cannot silently change the hypothesis scope")
    for left, right in spec.metric_map.items():
        definitions = source["measurement_definitions"], target["measurement_definitions"]
        if (
            left not in definitions[0]
            or right not in definitions[1]
            or definitions[0][left] != definitions[1][right]
        ):
            raise ValueError("Transferred observables must have identical definitions and units")
        predictions = [p for p in target["predictions"] if p["metric"] == right]
        if not predictions or any(
            not any(
                p["metric"] == left
                and p["conditions"] == q["conditions"]
                and p["numerical_controls"] == q["numerical_controls"]
                for p in source["predictions"]
            )
            for q in predictions
        ):
            raise ValueError("Cross-branch predictions must use matching conditions and controls")
    identity = digest(spec.model_dump())
    if any(row["sha256"] == identity for row in state["goal_search"]["transfers"]):
        return
    prospective = not any(
        row.get("research_direction") in {spec.source, spec.target}
        for row in service._all("experiments")
    )
    state["goal_search"]["transfers"].append(
        dict(spec.model_dump(), sha256=identity, prospective=prospective, at=time.time())
    )
    _notice(state, "cross_branch_link", spec.rationale, "transfer_" + identity[:24])


def _prediction_result(prediction, value):
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or prediction["lower"] is None
        and prediction["upper"] is None
    ):
        return None
    return (
        "contradicted"
        if (
            prediction["lower"] is not None
            and value < prediction["lower"]
            or prediction["upper"] is not None
            and value > prediction["upper"]
        )
        else "compatible"
    )


def _inferences(state):
    rows = []
    search = state["goal_search"]
    for receipt in state["evidence"].values():
        if receipt["status"] != "checked_observation":
            continue
        direction = receipt["direction"]
        paths = [(direction, None, True)]
        paths += [
            (r["target"], r, r["prospective"])
            for r in search["transfers"]
            if r["source"] == direction
        ]
        for target, transfer, prospective in paths:
            row = state["directions"][target]
            for prediction in row["predictions"]:
                metric = prediction["metric"]
                source_metric = (
                    metric
                    if transfer is None
                    else next((k for k, v in transfer["metric_map"].items() if v == metric), None)
                )
                value = receipt["observed_metrics"].get(source_metric)
                result = _prediction_result(prediction, value)
                if result is not None:
                    rows.append(
                        dict(
                            direction=target,
                            source_direction=direction,
                            experiment=receipt["experiment"],
                            receipt_sha256=receipt["sha256"],
                            hypothesis=prediction["mechanism"],
                            metric=metric,
                            value=value,
                            result=result,
                            prospective=prospective,
                            authority="provisional_prediction_check",
                            shared=transfer is not None,
                        )
                    )
    return rows


def related_evidence(state, direction):
    if "goal_search" not in state:
        return set()
    return {r["experiment"] for r in _inferences(state) if r["direction"] == direction}


def assess(service, state, spec):
    if spec.direction not in state["directions"]:
        raise ValueError("Assess an existing research direction")
    basis = _basis(state, spec.evidence_refs)
    accessible = {
        ref
        for ref, r in _refs(state).items()
        if (r.get("direction") == spec.direction or spec.direction in r.get("directions", []))
    }
    accessible.update(
        r["experiment"] for r in _inferences(state) if r["direction"] == spec.direction
    )
    if set(spec.evidence_refs) - accessible:
        raise ValueError(
            "A value assessment must cite this branch's actual or transferable evidence"
        )
    if spec.posterior_samples and len(spec.posterior_samples) != len(
        state["directions"][spec.direction]["belief_prior_samples"]
    ):
        raise ValueError("Prior and posterior belief elicitation must use the same sample count")
    state["goal_search"]["assessments"][spec.direction] = dict(
        spec.model_dump(), basis_sha256=basis, at=time.time(), authority="investigator_estimate"
    )
    _notice(state, "scientific_value_assessment", spec.rationale, spec.direction)


def _goal_score_basis(service, state, refs):
    known = {
        k: v
        for k, v in state["evidence"].items()
        if v["status"] in {"checked_observation", "checked_diagnostic"}
    }
    if any(r.startswith("proof_exp_") for r in refs):
        known.update(service.proof_observations())
    if set(refs) - known.keys():
        raise ValueError("Goal completion requires current receipt-backed observations")
    return digest(
        {
            r: dict(
                receipt_sha256=known[r]["sha256"],
                observed_metrics=known[r].get("observed_metrics", {}),
            )
            for r in sorted(set(refs))
        }
    )


def score_goal(service, state, spec):
    criteria = state["goal_search"]["decompositions"][0].get("goal_criteria", {})
    if set(spec.criterion_scores) - criteria.keys():
        raise ValueError("Score only fixed original-goal criteria")
    if spec.research_support:
        support = spec.research_support.model_dump(mode="json")
        refs = [
            r
            for item in [
                support["main_support"],
                support["main_refutation"],
                *support["comparable_goals"],
            ]
            for r in item["evidence_refs"]
        ]
        state["goal_search"]["research_support"] = dict(
            assessment=support,
            basis_sha256=_goal_score_basis(service, state, refs),
            evidence_refs=refs,
        )
    records = state["goal_search"].setdefault("criterion_assessments", {})
    for key, item in spec.criterion_scores.items():
        basis = _goal_score_basis(service, state, item.evidence_refs)
        records[key] = dict(item.model_dump(mode="json"), basis_sha256=basis, at=time.time())


def research_support(service, state, report=None):
    revisions = state["goal_search"]["decompositions"]
    original = revisions[0] if revisions else {}
    provisional = state["goal_search"].get("research_support")
    current = None
    if provisional:
        with suppress(ValueError):
            if (
                _goal_score_basis(service, state, provisional["evidence_refs"])
                == provisional["basis_sha256"]
            ):
                current = provisional["assessment"]
    independent = None
    for review in state["reviews"].values():
        if review.get("research_support"):
            independent = review["research_support"]
    if report and report.get("research_support"):
        support = report["research_support"]
        refs = [
            r
            for item in [
                support["main_support"],
                support["main_refutation"],
                *support["comparable_goals"],
            ]
            for r in item["evidence_refs"]
        ]
        with suppress(ValueError):
            _goal_score_basis(service, state, refs)
            independent = support
    return dict(
        main_proposition=original.get("main_proposition"),
        provisional=current,
        reviewed=independent,
        authority="Separate evidence-strength ratings for support of the main proposition, "
        "its refutation and established goals of comparable scientific value",
    )


def goal_completion(service, state, report=None):
    revisions = state["goal_search"]["decompositions"]
    criteria = revisions[0].get("goal_criteria", {}) if revisions else {}
    provisional = state["goal_search"].get("criterion_assessments", {})
    verified = {}
    for review in state["reviews"].values():
        for key, item in review.get("criterion_scores", {}).items():
            if key in criteria:
                verified[key] = item
    # A bounded report may independently credit useful partial knowledge even
    # when the root question is unresolved; it is the same existing review call.
    if report:
        for key, item in report.get("criterion_scores", {}).items():
            if key in criteria:
                with suppress(ValueError):
                    _goal_score_basis(service, state, item["evidence_refs"])
                    verified[key] = item
    rows = []
    for key, criterion in criteria.items():
        item = provisional.get(key)
        valid = False
        if item:
            with suppress(ValueError):
                valid = (
                    _goal_score_basis(service, state, item["evidence_refs"]) == item["basis_sha256"]
                )
        checked = verified.get(key, {})
        rows.append(
            dict(
                id=key,
                **criterion,
                provisional=item["completion"] if valid else 0.0,
                reviewed=checked.get("completion", 0.0),
                evidence_refs=item["evidence_refs"] if valid else [],
                finding=item["finding"] if valid else "No current assessed evidence",
                remaining=item.get("remaining", []) if valid else [criterion["complete_when"]],
            )
        )
    return dict(
        available=bool(criteria),
        provisional_score=round(100 * sum(r["weight"] * r["provisional"] for r in rows), 1),
        reviewed_score=round(100 * sum(r["weight"] * r["reviewed"] for r in rows), 1),
        criteria=rows,
        research_support=research_support(service, state, report),
        authority="Weighted coverage of fixed original-goal criteria; "
        "investigator estimates and independent review are separate; not a truth probability "
        "or an automatic stopping rule",
    )


def _assessment(state, direction):
    appraisal = state["goal_search"]["assessments"].get(direction)
    if appraisal:
        try:
            if _basis(state, appraisal["evidence_refs"]) == appraisal["basis_sha256"]:
                return appraisal
        except ValueError:
            pass
    return None


def _reward(service, state, receipt, inferences):
    if receipt is None or receipt["status"] != "checked_observation":
        return dict(
            reward=0.0,
            reliability=0.0,
            engineering_only=True,
            reason="No current checked scientific observation",
        )
    direction = receipt["direction"]
    reviews = [r for r in state["reviews"].values() if receipt["experiment"] in r["experiments"]]
    checks = [r for r in inferences if r["experiment"] == receipt["experiment"]]
    # A numerical value outside all predictions is a useful candidate counterexample;
    # one inside all predictions supplies no mechanism discrimination.
    discrimination = float(any(r["result"] == "contradicted" for r in checks))
    counterexample = float(any(r["status"] == "independently_falsified" for r in reviews))
    reliability = 1.0 if reviews else 0.5
    appraisal = _assessment(state, direction)
    if configuration(service).reward_policy == "bayesian_surprise":
        belief = surprisal(
            state["directions"][direction]["belief_prior_samples"],
            appraisal["posterior_samples"] if appraisal else [],
        )
        return dict(
            **belief,
            reliability=reliability,
            engineering_only=False,
            reason="AutoDiscovery equations (1)-(5), supplied prior/posterior LLM samples",
        )
    if not reviews and not discrimination:
        return dict(
            reward=0.0,
            reliability=reliability,
            engineering_only=False,
            reason="Observation does not discriminate the preregistered explanations",
        )
    explanation = appraisal["explanation_contribution"] if appraisal else 0.5
    mechanism = appraisal["mechanism_identification"] if appraisal else discrimination
    significance = appraisal["counterexample_significance"] if appraisal else 0.5
    future = appraisal["followup_potential"] if appraisal else 0.5
    unknowns = min(1.0, len(appraisal["unresolved_questions"]) / 4) if appraisal else 0.5
    # Reliability is host-derived. Appraisals cannot buy reward without an actual
    # distinguishing observation or an independently adjudicated scientific claim.
    reward = reliability * (
        0.30 * explanation
        + 0.30 * mechanism
        + 0.20 * counterexample * significance
        + 0.10 * future
        + 0.10 * unknowns
    )
    return dict(
        reward=reward,
        reliability=reliability,
        engineering_only=False,
        explanation_contribution=explanation,
        mechanism_identification=mechanism,
        counterexample_significance=counterexample * significance,
        unresolved_questions=appraisal["unresolved_questions"] if appraisal else [],
        followup_potential=future,
        reason="Evidence-gated scientific value heuristic",
    )


def surprisal(prior, posterior):
    """AutoDiscovery (NeurIPS 2025), equations (1)-(5), including the belief-shift gate.

    This reproduces its scoring rule on supplied samples, not its complete LLM
    sampling, data-driven discovery agent or published evaluation protocol.
    """
    if not prior or not posterior:
        return dict(reward=0.0, bayesian_surprise=None, belief_shift=False)
    if len(prior) != len(posterior):
        raise ValueError("Prior and posterior sample counts must match")
    from scipy.special import betaln, digamma

    n, k0, k1 = len(prior), sum(prior), sum(posterior)
    a0, b0 = 1 + k0, 1 + n - k0
    a1, b1 = a0 + k1, b0 + n - k1
    kl = float(
        betaln(a0, b0)
        - betaln(a1, b1)
        + (a1 - a0) * digamma(a1)
        + (b1 - b0) * digamma(b1)
        + (a0 + b0 - a1 - b1) * digamma(a1 + b1)
    )
    before, after = a0 / (a0 + b0), a1 / (a1 + b1)
    shift = (before - 0.5) * (after - 0.5) <= 0 and before != after
    return dict(
        reward=float(shift and kl > 1e-12),
        bayesian_surprise=max(0.0, kl),
        belief_shift=shift,
        prior_beta=[a0, b0],
        posterior_beta=[a1, b1],
        prior_mean=before,
        posterior_mean=after,
    )


def synchronize(service, state):
    if "goal_search" not in state:
        return
    search = state["goal_search"]
    for experiment, receipt in state["evidence"].items():
        if experiment not in search["rollouts"]:
            selection = search["selection_paths"][state["directions"][receipt["direction"]]["plan"]]
            search["rollouts"][experiment] = dict(
                direction=receipt["direction"],
                path=selection["path"],
                decomposition_revision=selection["decomposition_revision"],
                at=time.time(),
            )


def record_selection(state):
    if "goal_search" not in state:
        return
    row = state["directions"][state["active"]]
    state["goal_search"]["selection_paths"].setdefault(
        row["plan"],
        dict(
            path=_direction_path(state, row["id"]),
            decomposition_revision=_current(state)["revision"],
        ),
    )


def statistics(service, state):
    stats = defaultdict(lambda: dict(visits=0, value_sum=0.0, mean_value=0.0))
    inferences = _inferences(state)
    for experiment, rollout in state["goal_search"]["rollouts"].items():
        outcome = _reward(service, state, state["evidence"].get(experiment), inferences)
        for key in rollout["path"]:
            stats[key]["visits"] += 1
            stats[key]["value_sum"] += outcome["reward"]
    for row in stats.values():
        row["mean_value"] = row["value_sum"] / row["visits"]
    return dict(stats)


def latest_goal_review(state):
    search = state.get("goal_search")
    if not search:
        return None
    for review in reversed(search["goal_reviews"]):
        if review["evidence_sha256"] == digest([state["evidence"], state["reviews"]]):
            return review
    return None


def _reframe_reasons(service, state):
    config = configuration(service)
    if not config.dynamic_redecomposition or not _current(state):
        return []
    current = _current(state)
    reasons = []
    last = latest_goal_review(state)
    if (
        last
        and not last["assessment"]["answered"]
        and (last["decomposition_revision"] == current["revision"])
    ):
        reasons.append("Independent synthesis found gaps in the original question")
    scientific_count = sum(r["status"] == "checked_observation" for r in state["evidence"].values())
    if scientific_count - current["experiments_at_revision"] >= (config.reframe_interval):
        reasons.append("Scheduled macro reconsideration after new experiment outcomes")
    diagnostics = sum(
        row["status"] in {"checked_diagnostic", "inconclusive"}
        for row in state["evidence"].values()
    )
    review_interval = service.manifest.get("director_policy", {}).get(
        "unchanged_review_seconds", 900
    ) or 900
    if (
        diagnostics - current.get("diagnostics_at_revision", 0) >= config.reframe_interval
        and time.time() - current.get("at", time.time()) >= max(300, review_interval)
    ):
        reasons.append(
            "Repeated diagnostic or inconclusive outcomes require reassessing the goal bridge; "
            "reuse recorded results and compare the next discriminating test "
            "before extending controls"
        )
    if any(
        r["status"] == "independently_falsified" and rid not in current["evidence_refs"]
        for rid, r in state["reviews"].items()
    ):
        reasons.append("A new independently verified counterexample changes the research agenda")
    return reasons


def budget_status(service, state):
    from .research_finalization import execution_deadline

    config = configuration(service)
    experiments = service._all("experiments")
    reasons = []
    if len(experiments) >= config.max_experiments:
        reasons.append("experiment_count")
    if len(state["directions"]) >= config.max_directions and all(
        row["status"] in {"observed", "closed", "blocked"}
        or row["status"] == "paused"
        and not row.get("suspended_by_selection")
        for row in state["directions"].values()
    ):
        reasons.append("direction_count")
    if time.time() >= execution_deadline(service.manifest):
        reasons.append("experiment_time")
    if _reframe_reasons(service, state) and (
        len(state["goal_search"]["decompositions"]) >= config.max_decompositions
        and not _current(state).get("global_review")
    ):
        reasons.append("macro_revision_count")
    return dict(
        exhausted=bool(reasons),
        reasons=reasons,
        admitted_experiments=len(experiments),
        max_experiments=config.max_experiments,
        remaining_experiments=max(0, config.max_experiments - len(experiments)),
        directions=len(state["directions"]),
        max_directions=config.max_directions,
        decomposition_revisions=len(state["goal_search"]["decompositions"]),
        max_decompositions=config.max_decompositions,
    )


def rank(service, state, ranking):
    config = configuration(service)
    if config is None:
        return ranking
    stats = statistics(service, state)
    budget = budget_status(service, state)
    due = _reframe_reasons(service, state)
    problems = _problems(state)
    search = state["goal_search"]
    # Breadth schedules an initial look at each subproblem. A checked diagnostic
    # is such a look, while earning no scientific reward or hypothesis inference.
    # Requiring scientific acceptance here deadlocks exploratory commissioning:
    # its tested branch cannot be selected again and all successors stay blocked.
    visited = {
        search["assignments"][r["direction"]]
        for r in state["evidence"].values()
        if r["status"] in {"checked_observation", "checked_diagnostic"}
    }
    uncovered = _leaves(state) - visited
    inferences = _inferences(state)
    scores = {}
    for entry in ranking:
        direction = entry["direction"]
        path = _direction_path(state, direction)
        values = []
        for parent, key in zip(path, path[1:], strict=False):
            local = stats.get(key, {})
            visits = local.get("visits", 0)
            parent_visits = stats.get(parent, {}).get("visits", 0)
            prior = (
                problems[key[8:]]["priority"]
                if key.startswith("problem:")
                else (
                    entry["marginal_value"]
                    if entry["marginal_value"] is not None
                    else entry["potential_value"] * 0.5
                )
            )
            value = (
                (
                    local["mean_value"]
                    + config.exploration_constant
                    * math.sqrt(2 * math.log(max(1, parent_visits)) / visits)
                )
                if visits
                else 1_000_000.0 + prior
            )
            values.append(value)
        scores[direction] = tuple(values)
        entry.update(
            mcts_path=path,
            mcts_visits=stats.get(path[-1], {}).get("visits", 0),
            mcts_mean_value=stats.get(path[-1], {}).get("mean_value", 0.0),
            mcts_uct=values,
            reward_policy=config.reward_policy,
        )
        reason = None
        problem = search["assignments"][direction]
        shared = [
            r
            for r in inferences
            if r["direction"] == direction and r["shared"] and r["prospective"]
        ]
        if budget["exhausted"]:
            reason = "Goal exploration resource budget exhausted: " + ", ".join(budget["reasons"])
        elif due and not _jump_candidate(config, state["directions"][direction]):
            reason = "Scientific feedback requires macro redecomposition before more experiments"
        elif shared:
            reason = (
                "Shared evidence already tests this contrast; design a successor or replication"
            )
        entry["breadth_preferred"] = problem in uncovered
        if reason and entry["eligible"]:
            entry.update(eligible=False, reason=reason)
    return sorted(
        ranking,
        key=lambda r: (
            not r["eligible"],
            not r["breadth_preferred"],
            tuple(-v for v in scores[r["direction"]]),
            r["estimated_seconds"],
            r["direction"],
        ),
    )


def jump_authorization(service, plan, *, stage, identity):
    from .research_policy import science_first

    if science_first(service):
        return None
    config = configuration(service)
    if not config or not config.jump.enabled or stage != "evidence" or not plan:
        return None
    for record in service._all("experiments"):
        if record.get("jump_execution", {}).get("admission_identity") == identity:
            return record["jump_execution"]
    _, state = Journal(service, "active").snapshot(FAMILY)
    _initialize(service, state)
    _refresh(service, state)
    node = state["directions"].get(state.get("active"), {})
    if node.get("plan") != plan or not _jump_candidate(config, node):
        return None
    ranking, _ = _rank(service, state)
    eligible = [r for r in ranking if r.get("jump_eligible") and r["eligible"]]
    if not eligible or eligible[0]["direction"] != node["id"]:
        return None
    return dict(
        direction=node["id"],
        plan=plan,
        admission_identity=json.loads(json.dumps(identity)),
        original_goal_sha256=digest(service.manifest["hypothesis"]),
        direction_contract={k: node[k] for k in Direction.model_fields if k in node},
        thresholds=config.jump.model_dump(mode="json"),
        forecast=node["jump_forecast"],
        deferred=["candidate_argumentation", "novelty_review", "prospective_method_review"],
        authority="Strong Worker forecast; execution authorized before independent review",
    )


def admission_guard(
    service,
    *,
    state=None,
    plan=None,
    stage="evidence",
    purpose=None,
    timeout=None,
    binding=None,
    outputs=None,
    machine=None,
    resources=None,
    jump=False,
):
    config = configuration(service)
    if config is None:
        return
    if len(service._all("experiments")) >= config.max_experiments:
        raise ValueError("Goal exploration experiment budget exhausted")
    from .research_policy import science_first

    if science_first(service):
        return  # The actual source, outputs and resource bounds are checked by run().
    if state is None:
        from .scientific_state import Journal

        _, state = Journal(service, "active").snapshot(FAMILY)
    if not state.get("goal_search") or not _current(state):
        raise ValueError("Decompose the scientific goal before starting experiments")
    if stage == "exploration" and purpose == "diagnostic" and state.get("handoff"):
        return
    if budget_status(service, state)["exhausted"] or (
        _reframe_reasons(service, state) and not jump
    ):
        raise ValueError("Goal search requires budget closeout or macro redecomposition")
    active = state.get("active")
    node = state["directions"].get(active, {})
    if (
        not plan
        or plan != node.get("plan")
        or node.get("status") not in {"active", "observed", "blocked"}
    ):
        raise ValueError("Use the active MCTS direction's immutable plan for every experiment")
    cycle_admission(service, state, active)
    if config.goal_execution_policy == "linked":
        declared = Direction.model_validate(
            {k: node[k] for k in Direction.model_fields if k in node}
        )
        _validate_goal_link(service, state, declared, {})
    if node.get("cost_calibrations"):
        from .scientific_contracts import ExecutionPlan

        basis = node["cost_calibrations"][-1]["basis"]
        service.estimate_execution_cost(basis["progress"], basis["execution"], basis["context"])
        predicted = ExecutionPlan.model_validate(basis["execution"])
        expected = service._binding(
            predicted.source,
            predicted.args,
            predicted.inputs,
            predicted.capability,
            predicted.remote_inputs,
        )
        expected_resources = predicted.resources.model_dump() if predicted.resources else None
        if (
            binding != expected
            or list(outputs or []) != predicted.outputs
            or (machine or "local") != (predicted.machine or "local")
            or resources != expected_resources
        ):
            raise ValueError(
                "Execution differs from the receipt-calibrated plan; "
                "select with a compatible forecast before running"
            )
    if config.goal_execution_policy == "linked" and node.get("pilot_for"):
        if stage != "exploration":
            raise ValueError("Feasibility pilots are exploratory; they cannot be claim evidence")
        allowance = min(node["estimated_seconds"], config.pilot_max_seconds)
        if timeout is None or timeout > allowance:
            raise ValueError(f"Feasibility pilot timeout must be at most {allowance} seconds")


def validate_goal_assessment(service, state, assessment):
    goal = assessment.get("goal_assessment")
    if goal is None:
        raise ValueError("Independently assess whether the original scientific goal is answered")
    synthesis = GoalSynthesis.model_validate(goal)
    from .research_policy import science_first

    if science_first(service):
        if synthesis.answered:
            valid = {
                r["id"] for r in service._all("experiments") if r["status"] == "succeeded"
            } | {
                r["id"] for r in service._all("reviews")
                if r.get("verdict", {}).get("decision") == "approved"
                and not r.get("superseded_by")
            }
            if any(not refs or set(refs) - valid for refs in synthesis.coverage.values()):
                raise ValueError("Goal coverage must cite actual results or approved claim reviews")
            if assessment["decision"] != "accept":
                raise ValueError("An answered goal must have an accepted synthesis")
        return synthesis
    if synthesis.answered:
        if set(synthesis.coverage) != _leaves(state):
            raise ValueError("A goal answer must cover every current leaf subproblem")
        for problem, refs in synthesis.coverage.items():
            if not refs or set(refs) - state["reviews"].keys():
                raise ValueError(
                    "Goal coverage requires current independent scientific claim reviews"
                )
            if any(
                state["goal_search"]["assignments"][state["reviews"][ref]["direction"]] != problem
                for ref in refs
            ):
                raise ValueError("Each synthesis citation must adjudicate the stated subproblem")
        if assessment["decision"] != "accept":
            raise ValueError("An answered goal must have an accepted synthesis")
    elif not budget_status(service, state)["exhausted"]:
        if assessment["decision"] != "continue" or not synthesis.next_decomposition:
            raise ValueError(
                "An unanswered goal with resources left must return to macro decomposition"
            )
    return synthesis


def apply_goal_assessment(service, state, assessment, director_id):
    if configuration(service) is None:
        return
    synthesis = validate_goal_assessment(service, state, assessment)
    state["goal_search"]["goal_reviews"].append(
        dict(
            assessment=synthesis.model_dump(mode="json"),
            director_ref=director_id,
            evidence_sha256=digest([state["evidence"], state["reviews"]]),
            decomposition_revision=_current(state)["revision"] if _current(state) else 0,
            at=time.time(),
        )
    )


def view(service, state):
    config = configuration(service)
    if config is None:
        return None
    search = state["goal_search"]
    stats = statistics(service, state)
    inferences = _inferences(state)
    budget = budget_status(service, state)
    due = _reframe_reasons(service, state)
    review = latest_goal_review(state)
    from .research_policy import science_first

    if science_first(service):
        phase = "budget_closeout" if budget["exhausted"] else "deep_exploration"
    elif not _current(state):
        phase = "macro_decomposition"
    elif budget["exhausted"]:
        phase = "budget_closeout"
    elif review and review["assessment"]["answered"]:
        phase = "goal_answered"
    elif due:
        phase = "macro_redecomposition"
    elif state.get("pending"):
        phase = (
            "breadth_validation" if not stats.get("root", {}).get("visits") else "deep_exploration"
        )
    else:
        phase = "value_selection"
    return dict(
        mode="goal_constrained_free_exploration",
        config=search["config"],
        phase=phase,
        decomposition=_current(state),
        decomposition_history=search["decompositions"],
        assignments=search["assignments"],
        statistics=stats,
        budget=budget,
        redecomposition_reasons=due,
        evidence_transfers=search["transfers"],
        cross_branch_inferences=inferences,
        assessments={
            k: dict(v, current=_assessment(state, k) is not None)
            for k, v in search["assessments"].items()
        },
        rollouts={
            key: dict(row, outcome=_reward(service, state, state["evidence"].get(key), inferences))
            for key, row in search["rollouts"].items()
        },
        completion=goal_completion(service, state),
        goal_review=review,
        goal_review_history=search["goal_reviews"],
        goal_answered=bool(review and review["assessment"]["answered"]),
        authority=(
            "Search scores and transferred evidence are provisional; "
            "native claim reviews decide science"
        ),
    )


def agenda_command(service, state, action, spec):
    if configuration(service) is None:
        raise ValueError("This study has no frozen goal-constrained free exploration contract")
    {
        "decompose": decompose,
        "assess": assess,
        "link_evidence": link_evidence,
        "score_goal": score_goal,
    }[action](service, state, spec)


def worker_guidance(service):
    if configuration(service) is None:
        return ""
    linked = ""
    if configuration(service).goal_execution_policy == "linked":
        linked = """
Goal execution contract: define target_observables.required_features from the question
(necessary geometry/physics/inference), without prescribing a solver or literature list.
Direct tests declare model_features; a validated reduction cites its independently supported
claim/review and scope. Every proxy/control links bridge_to a concrete direct direction
(propose the direct test and its controls in one batch if useful). A pilot uses pilot_for
and bridge_test, retains necessary model_features, runs at stage=exploration within its
estimated_seconds and pilot_max_seconds, and records actual finite outputs/throughput.
A forecast-only expensive full route is not evidence of infeasibility: propose a bounded
pilot before dismissing it. Default scheduling prefers an untested original-goal prototype;
choose a different eligible test only for a concrete scientific reason. A pilot is not a
qualified full experiment or an answer. Refine proxies when their result changes the linked
original-goal test. Use progress(..., estimate_rate=True, cost_context=..., scaling_argument=...)
with actual receipt values; select(direction=ID, empirical_cost=...) attaches the forecast
to the existing full test without reproposing it. Forecasts require matching source/runtime,
inputs, hardware, numerical context and only the declared physical-extent argument may vary.
Declare storage_forecast raw_bytes/temporary_bytes/archive_bytes for material output volume;
include simultaneously existing copies. Failed receipts may retain hashed partial files,
which must never be described as complete or scientifically validated.
"""
    config = configuration(service)
    if config.allocation_policy == "discrimination_cycle":
        linked += """
Resource allocation contract: each substantive direction declares discrimination_cycle.
Budget the minimal complete comparison, including necessary controls, analysis and review;
explain unnecessary phases rather than requiring every possible verification. Define scoped
numerical exit rules before execution. Use update_cycle with actual receipt/review IDs to
complete steps. Independent controls need distinct receipts. For an unidentifiable result,
update_cycle(inconclusive=true, evidence_refs=[...], restart_conditions=[...], reason=...).
Missing peaks and unrecovered local state do not establish small effects or absence of memory.
A planning exit changes future allocation, never a scientific verdict or an active job's limit.
If the original question is too broad, refine its subproblems/rivals autonomously with decompose
inside the original scope and budget. Root wording and original acceptance criteria remain fixed.
Use planning_issue_catalog IDs and progress fractions for bounded decision-loss reduction in
strategy forecasts; an explicit no_gain_reason distinguishes zero value from unknown value.
"""
    if config.research_drive == "proof":
        linked += """
Runtime research drive: PROOF. This is the independent supportive track of the same
original scientific question; the parent continues its original falsification workflow.
Construct the strongest valid positive argument for the unchanged main proposition:
work through a formal derivation where possible, derive discriminating predictions,
and execute controlled experiments that could supply affirmative evidence. Success
means explaining observations and predicting a new/held-out contrast better than rivals,
not collecting confirmations or assuming the proposition. Preserve counterexamples,
necessary numerical controls and independent review. If the proposition fails, retain
that result and derive an attainable equally valuable theoretical/empirical constraint.
Use your own native recorded experiments and sources. Do not edit or stop the parent,
write its notebook, change its verdicts, wait for its permission, or create another track.
"""
    if config.goal_scoring:
        linked += """
Define main_proposition as the explicit testable proposition about the original question,
then 2-6 fixed goal_criteria in initial decompose: description, weights summing to 1,
and complete_when. Keep them tied to the ORIGINAL proposition across pivots. After real
outcomes use score_goal criterion_scores (completion 0..1, evidence_refs, finding, remaining)
or include goal_progress in the existing settle reflection. Engineering work earns zero.
The host displays provisional and independently reviewed scores separately; a score never
substitutes for a conclusion or automatically ends research.
Keep three evidence lines in research_support: main_support, main_refutation, and
comparable_goals (established results with comparable scientific value, not possible ideas).
Main support and refutation are COMPLEMENTARY: S and 1-S. The host couples their
ratings; strengthening one lowers the other. Separately give evidence_adequacy 0..1;
without actual evidence use neutral 0.5/0.5 and adequacy 0, not false certainty.
Each supplies statement, support 0..1, argument, actual evidence_refs, scope and limitations;
comparable goals also explain comparable_value_reason. Lead with strongest_conclusion.
A low root support/refutation rating is not a reason to repeat inconclusive boilerplate:
pursue an attainable equally valuable scientific result within the research scope.
"""
    if config.jump.enabled:
        linked += """
Jump execution is enabled. Supply jump_forecast on promising concrete experiments:
goal_contribution, success_probability (chance of an interpretable result within resources,
not chance that a hypothesis is true), and criterion_refs from the original goal. These
are strong-Worker estimates, not calibrated probabilities. When thresholds are met, the
host recommends the highest contribution*success candidate among feasible experiments.
Select that direction, implement its best test and call run_direction_probe at stage=evidence
or lab.run immediately. Skip prepare/novelty argumentation/prospective method reviews;
those are deferred, not prerequisites. The host automatically marks jump_execution,
freezes actual sources/results, and queues retrospective method review AFTER completion.
While awaiting that review, measurements are provisional; rejection withdraws eligibility,
approval permits ordinary independent scientific claim review. Do not run a repeat solely
for retrospective paperwork. Preserve original scope, actual numerical controls, execution
identity, user tool permissions and resource limits. Continue research after the test.
"""
    return (
        linked
        + """
This study uses Goal-Constrained Free Exploration, the enhanced exploration workflow.
Run the complete loop autonomously: macro decomposition -> breadth validation ->
scientific-value selection -> deeper experiments -> evidence-driven macro redecomposition.
Before proposing experiments call explore('decompose', ...): partition the ORIGINAL
question into subproblems with goal_contribution, frozen scope_refs, success_criteria,
candidate hypotheses (statement, assumptions, falsifier) and priorities. Declare
`target_observables` with physical units and operational definitions of the original goal
(e.g. standoff distance relative to the obstacle, not magnetic pressure as a substitute).
For each experiment declare contribution_kind: direct, constraint, prerequisite or
numerical_control. A direct test measures the target; a constraint must distinguish
opposite scientific decisions; prerequisites name bridge_test explaining the next actual
test of the original quantity. A useful conditional result need not settle the root.
Inspect the action schema first. Design distinct initial low-cost tests across the leaf
subproblems, rather than immediately optimizing one hypothesis. Bind each Direction to subproblem,
hypothesis_ids and scope_refs. Supply evidence_context and exact measurement_definitions
when observations could transfer. Prediction.mechanism identifies a declared hypothesis.
Use MCTS as scheduling advice. The strong Worker may choose another eligible in-scope
experiment with a stated reason. For a major mechanism/method decision compare 2-4
alternatives with research_direction('prepare', {'direction': ID, 'novelty': false});
use novelty=true for a new scientific idea requiring SciMON iteration. A ready first
discriminating test can select and run immediately. Continue numerical controls under
the same immutable plan. Use actual experimental
tools, counterexample search, minimal hypothesis repair, numerical controls and independent
claim review. Experiment receipts are real rollouts; engineering success is not discovery.
After a meaningful completed measurement/control batch, call scientific_record('settle', {})
to reflect once and update ACE/ExpeL. Do not repeat this for every grid point. When new
evidence changes strategy or progress stalls, use scientific_record('strategy', {}) before
replanning. These are event-driven decisions, not prerequisites to every select/run.
After checked measurements, assess each branch with actual evidence_refs, explanation
contribution, mechanism identification, counterexample significance, unresolved questions,
followup_potential and rationale. Reliability is computed by the host. Assessments are
judgments for scheduling, not scientific certification. If reward_policy=bayesian_surprise,
elicit independent boolean belief_prior_samples before experimentation and posterior_samples
after reading results. Keep the sample count equal; do not invent or summarize sampling runs.
Use link_evidence(source, target, metric_map, rationale) for matching physical contexts,
units, conditions and controls; preregister links when possible. Shared evidence changes
other branches' provisional prediction status without fabricating a new experiment or
granting independent claim approval. Inspect current inferences before duplicating a test.
With new evidence, revise the MACRO structure using decompose operation split, merge,
reorganize, supplement or reprioritize. Send the COMPLETE new subproblem tree, predecessor
lineage, explicit reassignments of existing branches, evidence_refs and scientific rationale.
Keep every old branch and receipt traceable. Periodic or counterexample-triggered reframe
requests must be handled before more experiments. A split/merge is more than a new
experiment below an unchanged hypothesis. Scope exclusions and resource ceilings stay fixed.
At synthesis use the existing deliver action and independent Director, then independent
report review. The Director must supply goal_assessment on the original question. When
unanswered and resources remain, use its next_decomposition suggestions to reframe and
continue autonomously. At a resource ceiling, report the strongest supported conclusion,
counterexamples, coverage and unresolved gaps. A bounded accepted report can remain
scientifically unanswered. Never ask the researcher to choose a branch mid-investigation.
"""
    )


# Immutable experiment tree and native operations

FAMILY = "autonomous_exploration"
Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Refs = Annotated[list[Identifier], Field(max_length=24)]


class UnknownEvidenceReferences(ValueError):
    def __init__(self, missing):
        super().__init__("A proposal must cite evidence already observed in this study")
        self.missing = missing


class Outcome(TasteModel):
    probability: Unit
    knowledge_value: Unit
    prediction: Text
    decision: Text


class Resolution(TasteModel):
    metric: str | None = Field(
        default=None, description="Name the metric when several observables share a unit."
    )
    predicted_difference: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    measurement_resolution: Positive
    unit: Text


class DiscriminationTest(TasteModel):
    parameter: Text
    threshold: Text
    opposite_decisions: Text


class MeasurementDefinition(TasteModel):
    unit: Text
    definition: Text
    uncertainty: Text | None = None
    conditions: dict[str, float | str | bool] = Field(default_factory=dict, max_length=32)


class Direction(TasteModel):
    id: Identifier
    parent: Identifier = "root"
    kind: Literal["direction"] = "direction"
    title: Text
    question: Text
    mechanism: Text
    observable: Text
    test: Text
    controls: Annotated[list[Text], Field(min_length=1, max_length=16)]
    estimated_seconds: Positive
    metrics: Annotated[
        dict[str, Annotated[list[str], Field(min_length=2, max_length=2)]],
        Field(
            description="Optional prospective metric names to [output, literal field selector]"
        ),
    ] = Field(default_factory=dict)
    measurement_definitions: dict[str, MeasurementDefinition] = Field(
        default_factory=dict
    )
    predictions: list[Prediction] = Field(
        default_factory=list,
        max_length=16,
        description=(
            "Quantitative rival predictions in the named metric's declared unit. Link a "
            "prediction to its downstream decision by using the mechanism as the outcome ID "
            "or by using its expected text as the outcome prediction."
        ),
    )
    issue_id: Identifier | None = None
    outcomes: Annotated[dict[Identifier, Outcome], Field(min_length=2, max_length=8)]
    distinctness: Text
    goal_link: Text
    contribution_kind: Literal["direct", "constraint", "prerequisite", "numerical_control"] = (
        "constraint"
    )
    bridge_test: Text | None = None
    bridge_to: Identifier | None = Field(
        default=None, description="Concrete direct goal-test direction served by this proxy/control"
    )
    pilot_for: Identifier | None = Field(
        default=None,
        description="Bounded exploratory prototype of a direct goal test; "
        "measures feasibility, not adequacy",
    )
    model_features: Refs = Field(
        default_factory=list,
        description="Original-goal required_features implemented by this test; "
        "declared, not host-certified",
    )
    reduction: ReductionSupport | None = None
    jump_forecast: JumpForecast | None = None
    decision_target: Text
    scope_relation: Literal["within_goal", "contested_pivot"] = "within_goal"
    guidance_refs: Refs = Field(default_factory=list)
    discrimination_test: DiscriminationTest | None = None
    replication_of: Identifier | None = None
    replication_rationale: Text | None = None
    repair_case: Identifier | None = None
    repair_candidate: Text | None = None
    decision_relevance: Unit = 1.0
    resolution: Resolution | None = None
    evidence_refs: Refs = Field(default_factory=list)
    subproblem: Identifier | None = None
    hypothesis_ids: Refs = Field(
        default_factory=list,
        description="Directly targeted hypotheses; predictions may also name frozen rivals "
                    "in the same subproblem",
    )
    scope_refs: Refs = Field(default_factory=list)
    evidence_context: Text | None = None
    belief_prior_samples: list[bool] = Field(default_factory=list, max_length=256)
    discrimination_cycle: DiscriminationCycle | None = Field(
        default=None,
        description="Budget the minimal complete mechanism comparison, its required controls, "
        "analysis and review, and receipt-tested allocation exits within an explicit scope.",
    )
    allocation_reactivation: AllocationReactivation | None = None

    @model_validator(mode="after")
    def meaningful_branches(self):
        if bool(self.repair_case) != bool(self.repair_candidate):
            raise ValueError("An execution repair names both its case and searched candidate")
        if (
            self.resolution
            and self.resolution.metric
            and self.resolution.metric not in self.metrics
        ):
            raise ValueError("Resolve a named prospective metric")
        if set(self.measurement_definitions) - self.metrics.keys():
            raise ValueError("Define units and uncertainty for a declared metric")
        if any(p.metric is not None and p.metric not in self.metrics for p in self.predictions):
            raise ValueError("Rival prediction bounds must use named prospective metrics")
        groups = [(p.mechanism, p.metric, p.conditions) for p in self.predictions]
        if len(set(groups)) != len(groups):
            raise ValueError("Duplicate prediction for the same mechanism, metric and conditions")
        if self.id == "root" or self.id == self.parent:
            raise ValueError("A direction needs a fresh ID distinct from its parent")
        if not math.isclose(
            math.fsum(o.probability for o in self.outcomes.values()), 1, rel_tol=0, abs_tol=1e-8
        ):
            raise ValueError("Forecast outcome probabilities must sum to one")
        outcomes = [o for o in self.outcomes.values() if o.probability > 0]
        if (
            len({_norm(o.prediction) for o in outcomes}) < 2
            or len({_norm(o.decision) for o in outcomes}) < 2
        ):
            raise ValueError(
                "Include differing possible observations and their downstream decisions"
            )
        return self


class Propose(TasteModel):
    directions: Annotated[list[Direction], Field(min_length=1, max_length=8)]


class Select(TasteModel):
    direction: Identifier | None = None
    empirical_cost: EmpiricalCost | None = Field(
        default=None,
        description="Attach a verified pilot forecast while selecting its existing full test; "
        "does not change the scientific plan or require another planning call",
    )
    reason: Text
    claim_id: Identifier = "root"
    plan: Identifier | None = Field(
        default=None,
        description=(
            "Optional existing next_test notebook note ID (note_...), never a candidate "
            "search ID (choice_...). Omit to let the host create or bind the exact plan."
        ),
    )
    director_ref: Identifier | None = None
    memory_refs: list[Identifier] = Field(default_factory=list, max_length=8,
        description="Reviewed memories actually adopted for this choice; declare before execution")


class Reflect(TasteModel):
    direction: Identifier
    finding: Text
    next_question: Text
    decision: Literal["deepen", "pivot", "pause", "close"] = "deepen"
    evidence_refs: Refs = Field(default_factory=list)


class Observe(TasteModel):
    direction: Identifier
    experiment: Identifier
    review: Identifier | None = None


class InterventionResponse(TasteModel):
    intervention: Identifier
    decision: Literal["adopt", "clarify", "defer"]
    reason: Text
    next_action: Text = Field(
        description="A concrete change, question for the operator, or condition for reconsideration"
    )


class TheoryCandidate(TasteModel):
    title: Text
    mechanism: Text
    domain: Text
    explained_observations: Annotated[dict[Identifier, Text], Field(min_length=1, max_length=16)]
    rival_explanation: Text
    discriminating_prediction: Text
    rival_prediction: Text
    falsifier: Text
    validation_conditions: Annotated[list[Text], Field(min_length=1, max_length=12)]

    @model_validator(mode="after")
    def distinct_predictions(self):
        if _norm(self.discriminating_prediction) == _norm(self.rival_prediction):
            raise ValueError("The theory and its rival must predict differing observations")
        return self


class DeferredTest(TasteModel):
    test: Text
    blocker: Text = Field(
        description="Specific missing input, resource, or scientific decision value"
    )
    reconsider_when: Text
    direction: Identifier | None = None
    review_refs: Refs = Field(default_factory=list)


class ContinuationAssessment(TasteModel):
    tests: Annotated[list[DeferredTest], Field(min_length=1)]


class Deliver(TasteModel):
    source_files: Annotated[list[Text], Field(max_length=24)] = Field(
        default_factory=list,
        description="Additional study-relative input or feasibility-check files for the Director",
    )
    continuation_assessment: ContinuationAssessment | None = None
    theory_candidate: TheoryCandidate | None = None
    summary: Text = Field(
        description="Investigator interpretation; the host independently computes evidence status"
    )
    limitations: Annotated[list[Text], Field(max_length=32)]
    open_questions: Annotated[list[Text], Field(max_length=32)]


class Empty(TasteModel):
    pass


MODELS = dict(
    propose=Propose,
    select=Select,
    reflect=Reflect,
    observe=Observe,
    deliver=Deliver,
    respond_intervention=InterventionResponse,
    update_cycle=CycleUpdate,
    **AGENDA_MODELS,
)


def _norm(text):
    return " ".join(
        "".join(
            ch if ch.isalnum() else " " for ch in unicodedata.normalize("NFKC", text).casefold()
        ).split()
    )


def _parameter_template(value):
    return re.sub(r"\d+(?:[.,]\d+)?", "#", unicodedata.normalize("NFKC", value).casefold())


def _ngrams(text):
    compact = _norm(text).replace(" ", "")
    return {compact[i : i + 3] for i in range(max(1, len(compact) - 2))}


def _similarity(first, second):
    a, b = _ngrams(first), _ngrams(second)
    return len(a & b) / max(1, len(a | b))


def _scope(service):
    m = service.manifest
    if m.get("completion_policy") != "explore":
        raise ValueError("Autonomous exploration requires completion_policy=explore")
    return dict(
        goal=m["hypothesis"],
        constraints={
            "operator_protocol": m.get("operator_protocol"),
            "requirements": m.get("requirements", {}),
        },
    )


def _initialize(service, state):
    contract = _scope(service)
    initialize(service, state)
    if "scope" in state:
        if state["scope"] != contract:
            raise ValueError("Frozen operator objective or protocol changed")
        if state["handoff"]:
            return
        # Old journals used the same paused state for a voluntary pause and a switch.
        # Recover only unambiguous switches; a recorded pause or closure takes priority.
        switched = {r["previous"] for r in state["selections"] if r["previous"]}
        explicitly_paused = {
            r["direction"]
            for r in state["reflections"]
            if r["decision"] in {"pause", "pivot", "close"}
        }
        for key in switched - explicitly_paused:
            node = state["directions"][key]
            if node["status"] == "paused":
                node.setdefault("suspended_by_selection", True)
        return
    state.update(
        scope=contract,
        directions={},
        selections=[],
        reflections=[],
        events=[],
        evidence={},
        reviews={},
        active=None,
        handoff=None,
    )


def _event(state, kind, node, summary, *, record=None, source=None, target=None, at=None):
    event = dict(
        kind=kind,
        node_id=node,
        summary=summary,
        source=source,
        target=target,
        record_id=record,
        at=time.time() if at is None else at,
    )
    state["events"].append(event)


def _direction(state, key):
    if key not in state["directions"]:
        raise ValueError(f"Unknown exploration direction {key!r}")
    return state["directions"][key]


def _interventions(service, state):
    responses = state.get("intervention_responses", {})
    rows = []
    for message in steering(service.root):
        if message.get("author") != "operator" or message.get("kind") != "intervention":
            continue
        direction = message.get("direction")
        if direction != "root" and direction not in state.get("directions", {}):
            continue
        response = responses.get(message["id"])
        rows.append(
            dict(
                id=message["id"],
                direction=direction,
                summary=message["message"],
                at=message["created_at"],
                delivered_at=message.get("delivered_at"),
                status=response["decision"] if response else "pending",
                response=response,
            )
        )
    return rows


def pending_exploration_interventions(service):
    """Read outstanding operator directions, including arrivals since the last checkpoint."""
    _, state = Journal(service, "active").snapshot(FAMILY)
    return [r["id"] for r in _interventions(service, state) if r["response"] is None]


def _respond_intervention(service, state, spec):
    row = next((r for r in _interventions(service, state) if r["id"] == spec.intervention), None)
    if row is None:
        raise ValueError("Respond to an existing directed operator intervention")
    response = spec.model_dump(exclude={"intervention"})
    previous = row["response"]
    if previous:
        if any(previous[k] != v for k, v in response.items()):
            raise ValueError("The recorded intervention response is immutable")
        return
    now = time.time()
    state.setdefault("intervention_responses", {})[row["id"]] = dict(response, at=now)
    _event(
        state,
        "intervention_response",
        row["direction"],
        f"{spec.decision}: {spec.reason} — {spec.next_action}",
        record=row["id"],
        at=now,
    )


def _design_text(row):
    parts = [row[key] for key in ("question", "mechanism", "observable", "test")]
    parts.extend(row["controls"])
    if contrast := row.get("discrimination_test"):
        parts.extend(contrast[key] for key in ("parameter", "threshold", "opposite_decisions"))
    if row.get("replication_rationale"):
        parts.append(row["replication_rationale"])
    return " ".join(parts)


def _jump_candidate(config, row):
    forecast = row.get("jump_forecast") or {}
    return bool(
        config
        and config.jump.enabled
        and not row.get("pilot_for")
        and forecast.get("goal_contribution", 0) >= config.jump.contribution_threshold
        and forecast.get("success_probability", 0) >= config.jump.success_probability_threshold
    )


def _rank(service, state):
    config = configuration(service)
    remaining = max(0.0, execution_deadline(service.manifest) - time.time())
    spent = Counter()
    for item in state["evidence"].values():
        spent[item["direction"]] += 1
    previous = [state["directions"][i] for i in spent]
    ranking = []
    for row in state["directions"].values():
        costs = [
            x["wall_seconds"]
            for x in state["evidence"].values()
            if x["direction"] == row["id"] and x["wall_seconds"] is not None
        ]
        cost = max(row["estimated_seconds"], (sum(costs) / len(costs)) if costs else 0)
        empirical, cost_error = None, None
        if row.get("cost_calibrations"):
            basis = row["cost_calibrations"][-1]["basis"]
            try:
                empirical = service.estimate_execution_cost(
                    basis["progress"], basis["execution"], basis["context"]
                )
                cost = empirical["estimated_total_seconds"]
            except (ValueError, OSError, KeyError) as error:
                cost_error = str(error)
        gain = math.fsum(o["probability"] * o["knowledge_value"] for o in row["outcomes"].values())
        overlap = max(
            (
                _similarity(_design_text(row), _design_text(old))
                for old in previous
                if old["id"] != row["id"]
            ),
            default=0,
        )
        resolution = row.get("resolution")
        ratio = (
            resolution["predicted_difference"] / resolution["measurement_resolution"]
            if resolution
            else None
        )
        # Similar descriptions are common for controlled contrasts and replications.
        # A lexical overlap is useful to the investigator but cannot quantify information loss.
        potential = gain * row["decision_relevance"]
        adjusted = potential * min(1.0, ratio) if ratio is not None else None
        contract_error = None
        if config and config.goal_execution_policy == "linked" and row.get("reduction"):
            try:
                declared = Direction.model_validate(
                    {k: row[k] for k in Direction.model_fields if k in row}
                )
                _validate_goal_link(service, state, declared, {})
            except ValueError as error:
                contract_error = str(error)
        reason = None
        if contract_error:
            reason = "goal execution contract: " + contract_error
        elif row["status"] in {"closed", "blocked"} or (
            row["status"] == "paused" and not row.get("suspended_by_selection")
        ):
            reason = "requires a new rationale or an evidence-linked successor"
        elif row["scope_relation"] == "contested_pivot" and not row.get("director_ref"):
            reason = "requires a Director replan that explicitly addresses this direction"
        elif row["id"] in state.get("pending_directions", []):
            reason = "experiment already in flight for this plan"
        elif spent[row["id"]]:
            reason = "terminal receipt available; reflect before designing a new test"
        elif cost > remaining:
            reason = "estimated cost exceeds remaining experiment time"
        elif potential <= 1e-12 or (adjusted is not None and adjusted <= 1e-12):
            reason = "no forecast marginal scientific information"
        ranking.append(
            dict(
                direction=row["id"],
                expected_value=gain,
                marginal_value=adjusted,
                potential_value=potential,
                detectability_status="forecast" if ratio is not None else "unknown",
                marginal_value_bounds=[0.0, potential]
                if adjusted is None
                else [adjusted, adjusted],
                overlap_with_tested=overlap,
                decision_relevance=row["decision_relevance"],
                detectability_ratio=ratio,
                estimated_seconds=cost,
                jump_eligible=reason is None and _jump_candidate(config, row),
                jump_value=(row.get("jump_forecast") or {}).get("goal_contribution", 0)
                * (row.get("jump_forecast") or {}).get("success_probability", 0),
                cost_basis="receipt_extrapolation"
                if empirical
                else "direction_receipts"
                if costs
                else "unmeasured_forecast",
                empirical_cost=empirical,
                cost_basis_error=cost_error,
                pilot_needed=not costs
                and not empirical
                and cost > remaining
                and row.get("contribution_kind") == "direct",
                fits=cost <= remaining,
                value_per_second=adjusted / cost if adjusted is not None else None,
                eligible=reason is None,
                reason=reason,
            )
        )
    tolerance = service.manifest.get("scientific_taste", {}).get(
        "tie_tolerance", DEFAULT_TIE_TOLERANCE
    )
    # Keep the qualification queue selectable when resolving power is unknown. Such a
    # test cannot outrank a measured alternative merely by leaving resolution blank.
    order = []
    for eligible in (True, False):
        for known in (True, False):
            group = [
                r
                for r in ranking
                if r["eligible"] == eligible and (r["marginal_value"] is not None) == known
            ]
            field = "marginal_value" if known else "potential_value"
            order.extend(
                order_by_scientific_value(
                    group,
                    tolerance,
                    score=lambda r, field=field: r[field],
                    cost=lambda r: (r["estimated_seconds"], r["direction"]),
                )
            )
    ranked = rank(service, state, order)
    config = configuration(service)
    if config and config.goal_execution_policy == "linked":
        completed = {
            r["direction"]
            for r in state["evidence"].values()
            if r["status"] in {"checked_observation", "checked_diagnostic"}
        }
        for entry in ranked:
            row = state["directions"][entry["direction"]]
            target = row.get("pilot_for") or row["id"]
            probed = any(
                d in completed and (n.get("pilot_for") or n["id"]) == target
                for d, n in state["directions"].items()
                if _goal_probe(state, n)
            )
            # A successful pilot ends feasibility, not the original-goal experiment.
            # Keep the full direct test ahead of proxy refinements when it fits.
            entry["goal_probe_preferred"] = (
                row.get("contribution_kind") == "direct"
                and row["id"] not in completed
                or bool(row.get("pilot_for"))
                and not probed
            )
            entry["goal_execution_stage"] = (
                (
                    "goal_test_executed"
                    if target in completed
                    else "prototype_measured"
                    if probed
                    else "needs_prototype"
                )
                if _goal_probe(state, row)
                else "proxy"
            )
        ranked.sort(key=lambda r: (not r["eligible"], not r["goal_probe_preferred"]))
    if config and config.jump.enabled:
        ranked.sort(
            key=lambda r: (
                not r["eligible"],
                not r["jump_eligible"],
                -r["jump_value"] if r["jump_eligible"] else 0,
            )
        )
    ranked = allocation_rank(service, state, ranked, remaining)
    return ranked, remaining


def _propose(service, state, spec):
    before_propose(service, state, spec)
    history = list(state["directions"].values())
    steer = {r["id"]: r for r in steering(service.root)}
    director = {r["id"]: r for r in service._all("director") if r.get("decision") == "replan"}
    for proposal in spec.directions:
        row = proposal.model_dump(mode="json")
        execution_repair = False
        if proposal.repair_case:
            if service.taste_config().extensions.get("repair") != "active":
                raise ValueError("Execution repair requires the active repair module")
            case = (
                Journal(service, "active")
                .snapshot("ideas")[1]
                .get("repair_cases", {})
                .get(proposal.repair_case)
            )
            if not case or case["status"] != "open":
                raise ValueError("Unknown or suspended execution repair case")
            repair = next(
                (
                    p
                    for p in case["rounds"][-1]["proposals"]
                    if p["candidate"] == proposal.repair_candidate
                ),
                None,
            )
            core = case["spec"]["core"]
            if (
                not repair
                or any(
                    row[field] != core[name]
                    for field, name in (
                        ("question", "proposition"),
                        ("mechanism", "mechanism"),
                        ("observable", "observable"),
                    )
                )
                or not set(core["invariant_controls"]) <= set(proposal.controls)
            ):
                raise ValueError(
                    "Execution repair must retain the searched scientific core and controls"
                )
            execution_repair = True
        if row["id"] in state["directions"]:
            raise ValueError("Direction IDs are immutable; use a new ID for a changed test")
        if any(ref not in steer and ref not in director for ref in proposal.guidance_refs):
            raise ValueError(
                "Guidance must reference an actual operator message or Director replan"
            )
        prior_bases = {
            ref
            for n in history
            if n["parent"] == proposal.parent
            for ref in [*n["evidence_refs"], *n["guidance_refs"]]
        }
        new_basis = (set(proposal.evidence_refs) | set(proposal.guidance_refs)) - prior_bases
        if (
            state["selections"]
            and proposal.parent == "root"
            and not new_basis
            and "goal_search" not in state
        ):
            raise ValueError(
                "Additional root directions need new evidence or operator/Director guidance"
            )
        if proposal.parent != "root":
            parent = _direction(state, proposal.parent)
            inherited = {
                ref
                for rows in (state["evidence"], state["reviews"])
                for ref, v in rows.items()
                if v["direction"] == parent["id"]
            }
            inherited.update(
                ref
                for ref, row in state.get("review_feedback", {}).items()
                if parent["id"] in row["directions"]
            )
            inherited.update(related_evidence(state, parent["id"]))
            if not (inherited.intersection(proposal.evidence_refs) or proposal.guidance_refs):
                raise ValueError(
                    "A child direction must address its parent's recorded evidence or reflection"
                )
        missing = [
            (index, ref)
            for index, ref in enumerate(proposal.evidence_refs)
            if ref not in state["evidence"]
            and ref not in state["reviews"]
            and ref not in state.get("review_feedback", {})
        ]
        if missing:
            raise UnknownEvidenceReferences(missing)
        validate_cycle(row, state)
        if proposal.allocation_reactivation and (
            not proposal.discrimination_test
            or set(proposal.allocation_reactivation.evidence_refs) - set(proposal.evidence_refs)
        ):
            raise ValueError("Reactivation needs an evidence-linked, discriminating new control")
        if bool(proposal.replication_of) != bool(proposal.replication_rationale):
            raise ValueError("Replication requires a specific receipt and a scientific rationale")
        if proposal.replication_of and (
            proposal.replication_of not in proposal.evidence_refs
            or state["evidence"].get(proposal.replication_of, {}).get("direction")
            != proposal.parent
            or state["directions"].get(proposal.parent, {}).get("replication_of")
            or any(
                n["replication_of"] == proposal.replication_of for n in state["directions"].values()
            )
        ):
            raise ValueError(
                "A bounded replication must cite an original parent receipt "
                "without an existing replicate"
            )
        for previous in state["directions"].values():
            pilot_pair = (
                proposal.pilot_for == previous["id"] or previous.get("pilot_for") == proposal.id
            )
            comparisons = [
                _similarity(row[k], previous[k])
                for k in ("question", "mechanism", "observable", "test")
            ]
            same_design = all(
                _similarity(_parameter_template(row[k]), _parameter_template(previous[k])) >= 0.76
                for k in ("mechanism", "observable", "test")
            )
            if same_design and not (
                proposal.replication_of
                or proposal.discrimination_test
                or execution_repair
                or pilot_pair
            ):
                raise ValueError(
                    "Parameter variants need a preregistered threshold and opposite decisions"
                )
            if (
                same_design
                and proposal.discrimination_test
                and previous["discrimination_test"]
                and _parameter_template(row["discrimination_test"]["opposite_decisions"])
                == _parameter_template(previous["discrimination_test"]["opposite_decisions"])
                and _parameter_template(row["discrimination_test"]["threshold"])
                == _parameter_template(previous["discrimination_test"]["threshold"])
                and not new_basis
                and not execution_repair
                and not pilot_pair
            ):
                raise ValueError("Repeated thresholds require new evidence changing the decision")
            identical_action = all(
                _norm(row[k]) == _norm(previous[k]) for k in ("mechanism", "observable", "test")
            )
            predeclared_contrast = proposal.discrimination_test and not identical_action
            if (
                not proposal.replication_of
                and not execution_repair
                and not pilot_pair
                and (
                    identical_action
                    or (all(s >= 0.9 for s in comparisons) and not predeclared_contrast)
                )
            ):
                raise ValueError(
                    "Existing direction already uses this test for this mechanism and observable"
                )
        state["directions"][proposal.id] = dict(
            row, status="open", claim_id=None, plan=None, proposed_at=time.time()
        )
        _event(
            state,
            "proposed",
            proposal.id,
            proposal.distinctness,
            source=proposal.parent,
            target=proposal.id,
        )
    after_propose(state, spec)


def _select(service, state, spec):
    if spec.empirical_cost:
        if not spec.direction:
            raise ValueError("An empirical cost forecast must identify its existing direction")
        node = _direction(state, spec.direction)
        basis = spec.empirical_cost.model_dump(mode="json")
        forecast = service.estimate_execution_cost(
            basis["progress"], basis["execution"], basis["context"]
        )
        calibrations = node.setdefault("cost_calibrations", [])
        if not calibrations or calibrations[-1]["basis"] != basis:
            calibrations.append(
                dict(basis=basis, forecast=forecast, rationale=spec.reason, at=time.time())
            )
            _event(
                state,
                "cost_calibration",
                node["id"],
                "Receipt-based linear forecast attached to the existing goal test",
            )
    ranking, _ = _rank(service, state)
    chosen = spec.direction or next((r["direction"] for r in ranking if r["eligible"]), None)
    entry = next((r for r in ranking if r["direction"] == chosen), None)
    authorizing = bool(
        entry
        and spec.director_ref
        and entry["reason"]
        and entry["reason"].startswith("requires a Director")
    )
    if entry is None or not (
        entry["eligible"]
        or authorizing
        and entry["fits"]
        and entry["potential_value"] > 1e-12
        and entry["marginal_value"] != 0
    ):
        raise ValueError("No eligible direction for this selection")
    node = _direction(state, chosen)
    node["jump_selected"] = entry.get("jump_eligible", False)
    if node.get("plan"):
        if spec.claim_id != node["claim_id"] or spec.plan not in {None, node["plan"]}:
            raise ValueError(
                "A selected direction already has an immutable plan; propose a successor"
            )
        if state["active"] == chosen:
            return
        if not node.get("suspended_by_selection"):
            raise ValueError("Only an unexecuted plan suspended by another selection can resume")
    if spec.claim_id != "root":
        commitment = service._read("commitments", spec.claim_id)
        if commitment.get("direction") != chosen:
            raise ValueError("The frozen commitment must belong to the selected direction")
    if node["scope_relation"] == "contested_pivot" and not node.get("director_ref"):
        if not spec.director_ref:
            raise ValueError(
                "A contested pivot requires an independent Director replan naming this direction"
            )
        record = service._read("director", spec.director_ref)
        if (
            record.get("decision") != "replan"
            or record.get("created_at", 0) < node["proposed_at"]
            or node["id"] not in re.findall(r"[a-z][a-z0-9_-]*", record.get("rationale", ""))
        ):
            raise ValueError("Director replan must identify this direction after its proposal")
        node["director_ref"] = spec.director_ref
    taste = service._taste_load() if service.taste_config().mode == "active" else None
    issue = node.get("issue_id")
    if (
        issue
        and not entry.get("jump_eligible")
        and (
            not taste
            or issue not in taste["issues"]
            or taste["issues"][issue]["claim_id"] != spec.claim_id
        )
    ):
        raise ValueError("The named issue must exist and refer to this scientific claim")
    matching_plan = spec.plan
    if taste and not node["plan"] and not entry.get("jump_eligible"):
        occupied = {r.get("plan") for r in service._all("experiments")}
        occupied.update(n.get("plan") for n in state["directions"].values())
        candidates = [
            (search, candidate)
            for search in taste["searches"].values()
            if (not issue or search["target"] == issue)
            and (search["plan"] is None or search["plan"] not in occupied)
            and (not matching_plan or search["plan"] in (None, matching_plan))
            and service._taste_target(taste, search["target"]) == spec.claim_id
            for candidate in search["candidates"]
            if search["selected"] in (None, candidate["candidate_id"])
            and candidate["operation"].strip() == node["test"].strip()
            and (
                search["selected"]
                or service._taste_search_current(
                    taste, search, candidate_id=candidate["candidate_id"]
                )
                and any(
                    r["candidate"] == candidate["candidate_id"] and r["eligible"]
                    for r in search["ranking"]
                )
            )
        ]
        # Only a unique exact prospective operation can authorize automatic plan reuse.
        if len(candidates) == 1:
            search, candidate = candidates[0]
            if not search["selected"]:
                service._taste_select(
                    taste,
                    dict(
                        search=search["search_id"],
                        candidate=candidate["candidate_id"],
                        reason=spec.reason,
                    ),
                    existing_plan=matching_plan,
                )
                service._taste_save(taste)
            matching_plan = search["plan"]
    previous = state["active"]
    if node["plan"]:
        note = service._read("notebook", node["plan"])
    elif matching_plan:
        note = service._read("notebook", matching_plan)
        if note["statement"].strip() != node["test"].strip():
            raise ValueError("The existing next_test must specify the prospectively proposed test")
        if note["kind"] != "next_test" or note["claim"] != spec.claim_id:
            raise ValueError("Existing plan must be a next_test note on this claim")
        if any(r.get("plan") == matching_plan for r in service._all("experiments")):
            raise ValueError("An existing experiment already uses this plan")
        if any(n.get("plan") == matching_plan for n in state["directions"].values()):
            raise ValueError("Existing plan already belongs to a direction")
    else:
        note = ResearchNote(
            statement=node["test"],
            kind="next_test",
            claim=spec.claim_id,
            alternatives={k: v["prediction"][:1200] for k, v in node["outcomes"].items()},
            sources=[f"Exploration direction {chosen}", f"Frozen scope {digest(state['scope'])}"],
            estimated_seconds=entry["estimated_seconds"],
        )
        note = service._save_note(dict(note.model_dump(mode="json"), evidence_bindings={}))
    if taste:
        search = next((r for r in taste["searches"].values() if r.get("plan") == note["id"]), None)
        if search:
            if issue and search["target"] != issue:
                raise ValueError("Existing plan targets a different scientific issue")
            node.update(search_id=search["search_id"], candidate_id=search["selected"])
            if search["target"] in taste["issues"]:
                node["issue_id"] = search["target"]
    if previous and previous != chosen and state["directions"][previous]["status"] == "active":
        state["directions"][previous].update(status="paused", suspended_by_selection=True)
    now = time.time()
    # Receipts bind to the original plan admission time even after resuming the test.
    node.setdefault("selected_at", now)
    node.pop("suspended_by_selection", None)
    node.update(plan=note["id"], claim_id=spec.claim_id, status="active")
    state["active"] = chosen
    record_selection(state)
    state["selections"].append(
        dict(
            direction=chosen,
            previous=previous,
            plan=note["id"],
            reason=spec.reason,
            director_ref=node.get("director_ref"),
            **({"memory_refs": spec.memory_refs} if spec.memory_refs else {}),
            at=now,
            comparison=[
                {
                    k: candidate[k]
                    for k in (
                        "direction",
                        "eligible",
                        "reason",
                        "marginal_value",
                        "potential_value",
                        "detectability_status",
                        "estimated_seconds",
                        "value_per_second",
                    )
                }
                for candidate in ranking
            ],
            **(
                {
                    "mcts_selection": {
                        "decomposition_revision": state["goal_search"]["decompositions"][-1][
                            "revision"
                        ],
                        "candidates": [
                            {
                                k: r[k]
                                for k in (
                                    "direction",
                                    "eligible",
                                    "reason",
                                    "mcts_path",
                                    "mcts_visits",
                                    "mcts_mean_value",
                                    "mcts_uct",
                                )
                            }
                            for r in ranking
                        ],
                    }
                }
                if "goal_search" in state
                else {}
            ),
        )
    )
    _event(
        state,
        "pivot" if previous and previous != chosen else "selected",
        chosen,
        spec.reason,
        source=previous or "root",
        target=chosen,
        record=note["id"],
        at=now,
    )


def _reflect(state, spec):
    node = _direction(state, spec.direction)
    if not node.get("plan"):
        raise ValueError("Reflect on a selected direction")
    if any(
        ref not in state["evidence"]
        and ref not in state["reviews"]
        and ref not in state.get("review_feedback", {})
        for ref in spec.evidence_refs
    ):
        raise ValueError("Reflections can cite only actual attached evidence")
    if spec.decision in {"close", "pause", "pivot"}:
        node.pop("suspended_by_selection", None)
    if spec.decision == "close":
        node["status"] = "closed"
    elif spec.decision in {"pivot", "pause"}:
        node["status"] = "paused"
    row = spec.model_dump(mode="json")
    basis_records = [
        sorted((k, v["sha256"], v["status"]) for k, v in state["evidence"].items()),
        sorted(state["reviews"]),
        [e["record_id"] for e in state["events"] if e["kind"] == "operator_steer"],
    ]
    # Keep the identity of a legacy reflection when there is no new review feedback.
    if feedback := state.get("review_feedback"):
        basis_records.append(sorted(feedback))
    basis = digest(basis_records)
    row["basis_sha256"] = basis
    if any(
        r["direction"] == spec.direction and r["basis_sha256"] == basis and r != row
        for r in state["reflections"]
    ):
        raise ValueError(
            "Already reflected on this evidence state; design another test or hand off"
        )
    if row not in state["reflections"]:
        state["reflections"].append(row)
        _event(state, "reflection", node["id"], spec.finding + " " + spec.next_question)


def _refresh(service, state):
    from .research_service import fingerprint

    receipts = {r["id"]: r for r in service._all("experiments")}
    review_rows = {r["id"]: r for r in service._all("reviews")}
    approved, latest, _ = _reviewed(service, review_rows, receipts)
    plans = {n["plan"]: n for n in state["directions"].values() if n["plan"]}
    annotations = service.measurement_annotations()
    evidence, reviews, pending = {}, {}, []
    pending_directions = set()
    for experiment, receipt in receipts.items():
        node = plans.get(receipt.get("plan"))
        diagnostic = receipt.get("stage") == "exploration"
        jump_audit = service.jump_review_status(receipt) if receipt.get("jump_execution") else None
        if jump_audit and jump_audit["status"] == "pending":
            diagnostic = True
        if (
            node is None
            or receipt["created_at"] < node["selected_at"]
            or (not diagnostic and (receipt.get("commitment") or "root") != node["claim_id"])
            or receipt.get("research_direction") not in (None, node["id"])
        ):
            continue
        if receipt["status"] in {"queued", "running"}:
            pending.append(experiment)
            pending_directions.add(node["id"])
            continue
        status, reason = "inconclusive", receipt["status"]
        reason_code = "execution_" + receipt["status"]
        metrics, measurement_errors = {}, {}
        if receipt["status"] == "succeeded":
            try:
                if jump_audit and jump_audit["status"] == "rejected":
                    raise ValueError("Retrospective jump review rejected this experiment")
                # Validate the actual artifact manifest and source/method bindings. For a child
                # commitment, complete coverage of its cases is assessed in the independent review.
                if not diagnostic:
                    service._taste_evidence([experiment], qualified=True, claim="root")
                if not receipt.get("artifacts"):
                    raise ValueError("No recorded output artifacts")
                declared = service.experiment_measurements(
                    receipt, node, annotations.get(experiment, {})
                )
                if not declared and node.get("metrics"):
                    raise ValueError("This execution produced none of the proposed observables")
                if declared:
                    cells = service.measurement_cells(experiment, declared)
                    metrics = {
                        name: cell["value"]
                        for name, cell in cells.items()
                        if cell["status"] == "available"
                    }
                    measurement_errors = {
                        name: cell.get("reason", cell["status"])
                        for name, cell in cells.items() if cell["status"] != "available"
                    }
                    if not metrics:
                        raise ValueError("Specified observations are unavailable")
                if diagnostic and not metrics:
                    status, reason = "awaiting_measurement", (
                        "Execution succeeded; measurement fields are not registered"
                    )
                    reason_code = "measurement_not_registered"
                elif diagnostic:
                    status, reason = "checked_diagnostic", "Host verified exploratory output fields"
                    reason_code = "exploratory_fields_checked"
                    if measurement_errors:
                        reason = "Some exploratory fields were checked; others are unavailable"
                        reason_code = "exploratory_fields_partial"
                else:
                    status, reason = "checked_observation", "Host verified the recorded artifacts"
                    reason_code = "artifacts_checked"
            except (ValueError, OSError, KeyError) as error:
                reason_code = "evidence_check_error"
                reason = f"Evidence check failed ({type(error).__name__}): {str(error)[:600]}"
        row = dict(
            direction=node["id"],
            experiment=experiment,
            status=status,
            reason=reason,
            reason_code=reason_code,
            execution_status=receipt["status"],
            measurement_errors=measurement_errors,
            sha256=fingerprint(receipt),
            claim_id=node["claim_id"],
            outputs=sorted(
                name for name in receipt.get("outputs", []) if name in receipt.get("artifacts", {})
            ),
            artifact_count=len(receipt.get("artifacts", {})),
            artifact_manifest="experiments/" + experiment + ".json",
            observed_metrics=metrics,
            wall_seconds=(receipt.get("execution") or {}).get("wall_seconds"),
        )
        evidence[experiment] = row
        if node["status"] in {"active", "observed", "blocked"} or node.pop(
            "suspended_by_selection", False
        ):
            node["status"] = (
                "observed"
                if any(
                    x["status"] in {"checked_observation", "checked_diagnostic"}
                    for x in evidence.values()
                    if x["direction"] == node["id"]
                )
                else "blocked"
            )
        if state["evidence"].get(experiment) != row:
            _event(state, "experiment", node["id"], reason, record=experiment)
    for rid, review in approved.items():
        refs = review["experiments"]
        matches = {
            evidence[r]["direction"]
            for r in refs
            if r in evidence
            and evidence[r]["status"] == "checked_observation"
            and evidence[r]["claim_id"] == review["claim"]
        }
        if len(matches) != 1 or not all(
            r in evidence
            and evidence[r]["direction"] in matches
            and evidence[r]["status"] == "checked_observation"
            for r in refs
        ):
            continue
        direction = next(iter(matches))
        verdict = review["verdict"]
        row = dict(
            direction=direction,
            claim_id=review["claim"],
            review=rid,
            experiments=refs,
            conclusion=review["conclusion"],
            packet_sha256=review["packet_sha256"],
            criterion_scores=verdict.get("criterion_scores", {}),
            research_support=verdict.get("research_support"),
            status="independently_" + verdict["disposition"],
        )
        reviews[rid] = row
        if rid not in state["reviews"]:
            _event(state, "review", direction, row["status"], record=rid)
    # A reviewed legacy handoff binds its original journal revision. Keep genuine
    # evidence/steering checks active, without retroactively adding planning state.
    if not state["handoff"] or "review_feedback" in state:
        _refresh_review_feedback(service, state, evidence, review_rows, latest)
        state["pending_directions"] = sorted(pending_directions)
    for rid in state["reviews"].keys() - reviews.keys():
        _event(
            state,
            "review",
            state["reviews"][rid]["direction"],
            "Previous review is no longer current or its evidence no longer verifies",
            record=rid,
        )
    for eid in state["evidence"].keys() - evidence.keys():
        _event(
            state,
            "experiment",
            state["evidence"][eid]["direction"],
            "Previously attributed receipt no longer matches",
            record=eid,
        )
    state.update(
        evidence=evidence,
        reviews=reviews,
        pending=sorted(pending),
    )
    synchronize(service, state)
    known = {e["record_id"] for e in state["events"] if e["kind"] == "operator_steer"}
    for message in steering(service.root):
        if message["id"] not in known:
            then = [s for s in state["selections"] if s["at"] <= message["created_at"]]
            target = then[-1]["direction"] if then else "root"
            prefix = re.match(r"^\[([a-z][a-z0-9_-]{0,95})\]\s+", message["message"])
            if message.get("kind") == "intervention":
                target = message["direction"]
            elif prefix and prefix[1] in state["directions"]:
                target = prefix[1]
            _event(
                state,
                "operator_steer",
                target,
                message["message"],
                record=message["id"],
                at=message["created_at"],
            )


def _refresh_review_feedback(service, state, evidence, review_rows, latest):
    from .research_service import fingerprint

    # Revision requests guide further inquiry, including across directions on the root
    # claim. They never enter the set of independently supported/falsified results.
    feedback, pending_reviews = {}, []
    for rid, review in review_rows.items():
        claim, refs = review["claim"], review["experiments"]
        if not refs or not all(
            r in evidence
            and evidence[r]["status"] == "checked_observation"
            and (claim == "root" or evidence[r]["claim_id"] == claim)
            for r in refs
        ):
            continue
        if review.get("status") == "queued" and not service.review_blockers(review):
            pending_reviews.append(rid)
            continue
        verdict = review.get("verdict") or {}
        if (
            latest.get(claim, {}).get("id") != rid
            or verdict.get("decision") != "needs_revision"
            or verdict.get("claim_id") != claim
        ):
            continue
        try:
            if fingerprint(service.packet(service.review_body(review))) != review.get(
                "packet_sha256"
            ):
                continue
        except (ValueError, OSError, KeyError):
            continue
        directions = sorted({evidence[r]["direction"] for r in refs})
        feedback[rid] = dict(
            review=rid,
            claim_id=claim,
            directions=directions,
            experiments=refs,
            decision=verdict["decision"],
            disposition=verdict["disposition"],
            evidence_gaps=verdict["evidence_gaps"],
            next_test=verdict["next_test"],
            **(
                {"next_test_metrics": verdict["next_test_metrics"]}
                if verdict.get("next_test_metrics")
                else {}
            ),
            packet_sha256=review["packet_sha256"],
        )
        if not any(
            e["kind"] == "review_feedback" and e["record_id"] == rid for e in state["events"]
        ):
            _event(
                state,
                "review_feedback",
                directions[0] if len(directions) == 1 else "root",
                verdict["rationale"],
                record=rid,
                at=review["resolved_at"],
            )
    state.update(review_feedback=feedback, pending_reviews=sorted(pending_reviews))


def _results(state):
    rows = []
    for receipt in state["evidence"].values():
        if receipt["status"] == "checked_observation":
            rows.append(dict(kind="intermediate_result", **receipt))
        elif receipt["status"] == "checked_diagnostic":
            rows.append(dict(kind="exploratory_diagnostic", **receipt))
    for review in state["reviews"].values():
        kind = (
            "counterexample" if review["status"] == "independently_falsified" else "supported_claim"
        )
        rows.append(dict(kind=kind, **review))
    return rows


def _report_state(service, handoff_hash):
    from .research_service import sha

    final = report_status(service.root, service.manifest)
    candidates = [{**r, "type": "request"} for r in service._all("report_requests")]
    if final.get("report_status") in {"reviewed", "needs_revision"}:
        candidates.append(
            {
                **final,
                "status": "resolved",
                "type": "final",
                "resolved_at": final.get("finished_at") or 0,
            }
        )
    for candidate in sorted(
        candidates, key=lambda r: r.get("resolved_at") or r.get("created_at", 0), reverse=True
    ):
        try:
            row = (
                service.report_assessment_status(candidate["id"])
                if candidate["type"] == "request"
                else candidate
            )
            path = (service.root / row["packet"]).resolve()
            if not path.is_relative_to(service.root) or sha(path) != row["packet_sha256"]:
                continue
            packet = json.loads(path.read_bytes())
            if packet.get("review_target"):
                continue
            identity = packet.get("record_identity", {})
            if identity.get("exploration_handoff_sha256") != handoff_hash:
                continue
            if candidate["type"] == "request" and not row["current_report_unchanged"]:
                return dict(status="changed_since_review")
            if not service.exploration_report_current(packet):
                return dict(status="changed_since_review")
            return dict(
                status=(row.get("assessment") or {}).get("decision")
                if row["status"] == "resolved"
                else "pending",
                packet_sha256=row["packet_sha256"],
                report_sha256=row["report_sha256"],
                report=row["report"],
                report_id=row.get("id"),
                **(
                    {"goal_assessment": row["assessment"]["goal_assessment"]}
                    if (row.get("assessment") or {}).get("goal_assessment")
                    else {}
                ),
            )
        except (ValueError, KeyError, OSError):
            continue
    return dict(status="pending")


def _independent_handoffs(service):
    from .research_policy import science_first

    if science_first(service):
        return False  # The independent report review also assesses whether the findings suffice.
    return bool(service.manifest.get("free_exploration")) or bool(
        service.manifest.get("director_policy", {}).get("enabled")
    )


def _request_basis(service, state, proposal):
    from .exploration_feasibility import feasibility_inputs

    support = feasibility_inputs(service, referenced_files=proposal.get("source_files", []))
    files = support["inputs"]
    records = {
        kind: {r["id"]: digest(r) for r in service._all(kind)}
        for kind in ("experiments", "reviews", "methods", "capability_additions")
    }
    guidance = {
        r["id"]: {k: v for k, v in r.items() if k != "delivered_at"} for r in steering(service.root)
    }
    material = dict(
        study=service.manifest["study_id"],
        scope=state["scope"],
        records=records,
        guidance=guidance,
        evidence=state["evidence"],
        reviews=state["reviews"],
        feedback=state.get("review_feedback", {}),
        cutoff=execution_deadline(service.manifest),
        budget=service.manifest.get("budget_extensions", []),
        support=support,
        **({"goal_search": state["goal_search"]} if "goal_search" in state else {}),
    )
    # Every supplied file binds this particular request. Merely changing the list
    # of cited files, forecasts or prose cannot overturn a Director's rejection.
    basis = digest(
        [
            material,
            state["directions"],
            state["reflections"],
            state.get("intervention_responses", {}),
        ]
    )
    refs = {"objective", "budget", "capabilities", *guidance}
    if service.manifest.get("operator_protocol") is not None:
        refs.add("protocol")
    for ids in records.values():
        refs.update(ids)
    refs.update(f"file:{name}@{value}" for name, value in files.items() if value)
    refs.update(f"missing:{name}" for name in support.get("missing_referenced_files", []))
    return dict(
        basis_sha256=basis,
        material_sha256=digest(material),
        support=support,
        available_refs=sorted(refs),
    )


def _retain_handoff(state, proposal, source, unanswered):
    state["handoff"] = proposal
    state["handoff_source"] = source
    state["unanswered_at_handoff"] = unanswered
    _event(state, "delivery", state["active"] or "root", proposal["summary"])


def _refresh_handoff_request(service, state):
    request = state.get("handoff_request")
    if state["handoff"] or not request or request["status"] != "pending":
        return
    try:
        basis = _request_basis(service, state, request["proposal"])["basis_sha256"]
    except (OSError, KeyError, ValueError):
        basis = None  # A missing or replaced source cannot silently support early delivery.
    if basis != request["basis_sha256"]:
        request["status"] = "stale"
        _event(
            state,
            "handoff_stale",
            state["active"] or "root",
            "The evidence or available conditions changed before the feasibility decision",
            record=request["id"],
        )
    elif time.time() >= execution_deadline(service.manifest) and not state.get("pending"):
        unanswered = [r["id"] for r in _interventions(service, state) if r["response"] is None]
        request["status"] = "cutoff"
        _retain_handoff(state, request["proposal"], "compute_cutoff", unanswered)


def _terminal_outcomes_digest(state):
    evidence = {
        k: (r["status"], r["reason"], r["observed_metrics"], r["outputs"])
        for k, r in state["evidence"].items()
    }
    reviews = sorted((*state["reviews"], *state.get("review_feedback", {})))
    return digest([evidence, reviews])


def _reconsideration_allowed(service, state, rejection):
    """Observable changes that can justify reopening the Director's feasibility judgment."""
    from .exploration_feasibility import feasibility_inputs

    refs = rejection["assessment"]["evidence_refs"]
    # The original notice specifies missing inputs. For existing files use the
    # Director's actual citations. Other texts in the workspace are preview only.
    paths = set(rejection["support"].get("missing_referenced_files", []))
    paths.update(ref[5:].rsplit("@", 1)[0] for ref in refs if ref.startswith("file:"))
    support = feasibility_inputs(service, referenced_files=sorted(paths))
    old_inputs, inputs = rejection["support"]["inputs"], support["inputs"]
    files_changed = any(inputs.get(p) != old_inputs.get(p) for p in paths)
    resources_changed = support["resources"] != rejection["support"]["resources"]
    old_refs = set(rejection["available_refs"])
    messages = [row["id"] for row in steering(service.root) if row.get("author") == "operator"]
    operator_changed = bool(set(messages) - old_refs)
    # Use a terminal outcome on an admitted exploration plan or an independent
    # claim verdict. A queued review, a draft method, or a new plan is not one.
    outcomes_sha256 = _terminal_outcomes_digest(state)
    if "reviewed_outcomes_sha256" in rejection:
        outcomes_changed = outcomes_sha256 != rejection["reviewed_outcomes_sha256"]
    else:
        # An older saved request has its source index and timestamps, but no
        # snapshot of terminal outcomes. Require a verifiable subsequent outcome.
        evidence = state["evidence"]
        reviews = set(state["reviews"]) | set(state.get("review_feedback", {}))
        outcomes_changed = bool(set(evidence).union(reviews) - old_refs)
        if not outcomes_changed:
            outcomes_changed = any(
                r["id"] in reviews and (r.get("resolved_at") or 0) > rejection["created_at"]
                for r in service._all("reviews")
            ) or any(
                r["id"] in evidence and (r.get("finished_at") or 0) > rejection["created_at"]
                for r in service._all("experiments")
            )
    return files_changed or resources_changed or operator_changed or outcomes_changed


def _request_handoff(service, state, proposal):
    current = state.get("handoff_request")
    # A subsequent pending proposal can become stale. Its existence must not
    # erase the last substantive rejection if the new conditions also disappear.
    rejection = next(
        (
            r
            for r in (current, *reversed(state.get("handoff_request_history", [])))
            if r and r["status"] == "continue"
        ),
        None,
    )
    exhausted = "goal_search" in state and budget_status(service, state)["exhausted"]
    if rejection and not exhausted and not _reconsideration_allowed(service, state, rejection):
        raise ValueError(
            "The Director requested further investigation. Address its next test with "
            "new evidence, a verified blocker, or changed resources before resubmitting"
        )
    basis = _request_basis(service, state, proposal)
    if (
        current
        and current["status"] == "pending"
        and current["proposal"] == proposal
        and current["basis_sha256"] == basis["basis_sha256"]
    ):
        return
    sequence = len(state.get("handoff_request_history", [])) + int(bool(current)) + 1
    identity = "handoff_" + digest([basis["basis_sha256"], proposal, sequence])[:24]
    if current:
        state.setdefault("handoff_request_history", []).append(
            {**current, "status": "superseded"} if current["status"] == "pending" else current
        )
    state["handoff_request"] = dict(
        id=identity,
        proposal=proposal,
        created_at=time.time(),
        status="pending",
        **basis,
    )
    _event(
        state,
        "handoff_requested",
        state["active"] or "root",
        "Early handoff submitted for independent feasibility review",
        record=identity,
    )


def apply_handoff_assessment(service, director_id, packet):
    """Host-only Director callback. Never exposed through the worker's exploration actions."""
    from .research_service import fingerprint

    record = service._read("director", director_id)
    requested = (packet.get("exploration") or {}).get("handoff_request") or {}
    assessment = record.get("handoff_assessment") or {}
    if (
        not _independent_handoffs(service)
        or record.get("id") != director_id
        or record.get("packet_sha256") != fingerprint(packet)
        or requested.get("status") != "pending"
        or assessment.get("request_id") != requested.get("id")
        or assessment.get("basis_sha256") != requested.get("basis_sha256")
        or record.get("created_at", 0) < requested.get("created_at", 0)
    ):
        raise ValueError(
            "Director feasibility decision does not bind the issued packet and request"
        )
    refs = assessment.get("evidence_refs") or []
    decision = assessment.get("decision")
    if (
        decision not in {"accept", "continue"}
        or not refs
        or not set(refs).issubset(requested["available_refs"])
        or not (assessment.get("rationale") or "").strip()
        or decision == "continue"
        and not (assessment.get("next_test") or "").strip()
    ):
        raise ValueError(
            "Director feasibility review requires actual cited sources and an actionable decision"
        )
    journal = Journal(service, "active")
    with service.lock():
        revision, state = journal.snapshot(FAMILY)
        _initialize(service, state)
        before = digest(state)
        _refresh(service, state)
        _refresh_handoff_request(service, state)
        current = state.get("handoff_request") or {}
        if current.get("status") == "pending" and current["id"] == requested["id"]:
            if current != requested:
                raise ValueError("Current handoff request differs from the Director packet")
            apply_goal_assessment(service, state, assessment, director_id)
            current.update(
                status="accepted" if decision == "accept" else "continue",
                assessment={**assessment, "director_ref": director_id},
            )
            if decision == "continue":
                current["reviewed_outcomes_sha256"] = _terminal_outcomes_digest(state)
            _event(
                state,
                "handoff_review",
                state["active"] or "root",
                assessment["rationale"],
                record=director_id,
            )
            if decision == "accept":
                _retain_handoff(state, current["proposal"], "independent_director", [])
        after = digest(state)
        result = _tree(service, state, revision + int(before != after))
        if before != after:
            journal.save(
                FAMILY,
                result["revision"],
                state,
                dict(
                    operation="director_handoff_assessment",
                    director=director_id,
                    before=before,
                    after=after,
                ),
                result,
            )
        return result


def _resolvable_rivals(node):
    """A prospective interval gap can identify the decision without a second contrast form."""
    resolution = node.get("resolution")
    if not resolution:
        return False
    definitions = node.get("measurement_definitions", {})
    metric = resolution.get("metric")
    if metric is None:
        # Old forecasts can bind unambiguously via their unit only when all metrics
        # are defined and exactly one has that unit. Units are case-sensitive.
        matching = [
            name for name, field in definitions.items() if field["unit"] == resolution["unit"]
        ]
        if len(matching) != 1 or node.get("metrics", {}).keys() != definitions.keys():
            return False
        metric = matching[0]
    if definitions.get(metric, {}).get("unit") != resolution["unit"]:
        return False
    groups = defaultdict(list)
    for prediction in node.get("predictions", []):
        conditions = prediction.get("conditions")
        if prediction.get("metric") != metric or not conditions or not prediction.get("observable"):
            continue
        decisions = {
            outcome["decision"]
            for key, outcome in node["outcomes"].items()
            if outcome["probability"] > 0
            and (
                key == prediction["mechanism"]
                or prediction.get("expected") == outcome["prediction"]
            )
        }
        if len(decisions) == 1:
            key = (metric, prediction["observable"], conditions)
            groups[key].append((prediction, decisions.pop()))
    for rivals in groups.values():
        for (first, decision), (second, alternative) in combinations(rivals, 2):
            if first["mechanism"] == second["mechanism"] or _norm(decision) == _norm(alternative):
                continue
            for low, high in ((first, second), (second, first)):
                upper, lower = low.get("upper"), high.get("lower")
                if (
                    upper is not None
                    and lower is not None
                    and lower - upper > resolution["measurement_resolution"]
                ):
                    return True
    return False


def _tested_review_requests(state):
    feedback = state.get("review_feedback", {})
    tested = set()
    recovered = defaultdict(set)
    for receipt in state["evidence"].values():
        if receipt["status"] not in {"checked_observation", "checked_diagnostic"}:
            continue
        node = state["directions"][receipt["direction"]]
        for ref in node["evidence_refs"]:
            if ref not in feedback:
                continue
            required = feedback[ref].get("next_test_metrics", {})
            if not required:
                tested.add(ref)
                continue
            # A successor may run several programs under the same plan. Only combine
            # registered metrics with freshly verified values from this direction.
            measured = recovered[ref, node["id"]]
            for metric, unit in required.items():
                value = receipt.get("observed_metrics", {}).get(metric)
                definition = node.get("measurement_definitions", {}).get(metric, {})
                field = node.get("metrics", {}).get(metric)
                if (
                    type(value) in (int, float)
                    and math.isfinite(value)
                    and definition.get("unit") == unit
                    and field
                    and field[0] in receipt["outputs"]
                ):
                    measured.add(metric)
            if required.keys() <= measured:
                tested.add(ref)
    return tested


def _handoff_requirements(state, ranking, remaining, *, director_enabled=False):
    # An unselected contrast can still be feasible. Keep explicit opposing decisions
    # with a resolvable predicted effect available to the handoff Director.
    directions = []
    for candidate in ranking:
        if not candidate["eligible"]:
            continue
        ratio = candidate["detectability_ratio"]
        if ratio is not None and ratio < 1:
            continue
        node = state["directions"][candidate["direction"]]
        resolved_contrast = (
            ratio is not None
            and ratio >= 1
            and (node.get("discrimination_test") or _resolvable_rivals(node))
        )
        if node["plan"] or node["evidence_refs"] or node["guidance_refs"] or resolved_contrast:
            directions.append(node["id"])
    # An independent request for a discriminating test can precede a worker proposal.
    # Stop resurfacing it when a direction citing the request has produced a checked receipt.
    addressed = _tested_review_requests(state)
    untested_reviews = [
        rid
        for rid, feedback in state.get("review_feedback", {}).items()
        if rid not in addressed and feedback.get("next_test") and feedback.get("evidence_gaps")
    ]
    prior = state.get("handoff_request") or {}
    return dict(
        # A Worker can empty its candidate queue by pausing directions. The existing
        # Director judges whether a new attainable test is worthwhile before early delivery.
        required=bool(
            not state["handoff"]
            and remaining > 0
            and (
                director_enabled
                or directions
                or untested_reviews
                or prior.get("status") in {"pending", "continue"}
            )
        ),
        directions=directions,
        untested_review_refs=untested_reviews,
        review_refs=sorted(state.get("review_feedback", {})),
        pending_review_refs=state.get("pending_reviews", []),
    )


def _check_handoff_references(state, spec):
    tests = spec.continuation_assessment.tests if spec.continuation_assessment else []
    ids = {test.direction for test in tests if test.direction}
    refs = {ref for test in tests for ref in test.review_refs}
    if ids - state["directions"].keys():
        raise ValueError("A deferred direction must already exist in the research tree")
    if refs - state.get("review_feedback", {}).keys():
        raise ValueError("A deferred test must cite current independent review feedback")


def _tree(service, state, revision):
    from .research_policy import science_first

    streamlined = science_first(service)
    ranking, remaining = _rank(service, state)
    allocation = allocation_projection(service, state)
    by_id = {r["direction"]: r for r in ranking}
    active = state["active"]
    recommended = next((r["direction"] for r in ranking if r["eligible"]), None)
    results = _results(state)
    requirements = _handoff_requirements(
        state, ranking, remaining, director_enabled=_independent_handoffs(service)
    )
    handoff = state["handoff"]
    pending = state.get("pending", [])
    standalone = [
        r for r in service._all("experiments") if not r.get("research_direction")
    ] if streamlined else []
    if streamlined:
        pending = sorted(set(pending) | {
            r["id"] for r in standalone if r["status"] in {"queued", "running"}
        })
        results.extend(dict(
            kind="exploratory_diagnostic" if r.get("stage") == "exploration"
            else "intermediate_result",
            experiment=r["id"], direction="root", status="recorded_result",
            stage=r.get("stage", "evidence"), outputs=r.get("artifacts", {}),
        ) for r in standalone if r["status"] == "succeeded")
    interventions = _interventions(service, state)
    unanswered = [m["id"] for m in interventions if m["response"] is None]
    if unanswered and remaining > 0:
        phase, reason = (
            "await_intervention_response",
            "Respond to directed operator guidance before selecting or starting a new experiment",
        )
    elif handoff:
        phase, reason = "handoff", "A bounded handoff is available for independent report review"
    elif pending:
        phase, reason = "await_experiment", "A registered experiment is still running"
    elif remaining <= 0:
        phase, reason = (
            "prepare_handoff",
            "Experiment deadline reached; report evidence and limitations",
        )
    elif (state.get("handoff_request") or {}).get("status") == "pending":
        phase, reason = (
            "await_handoff_review",
            "The independent Director is reviewing attainable tests and the proposed handoff",
        )
    elif recommended:
        phase, reason = (
            "investigate",
            "Compare resolving power and scientific value. Cost breaks near ties."
            if by_id[recommended]["marginal_value"] is not None
            else (
                "Resolving power is unknown. Estimate it for the most valuable feasible candidate."
            ),
        )
    elif requirements["pending_review_refs"]:
        phase, reason = (
            "reflect_or_deliver",
            "An independent claim review is pending; use its evidence gaps before early handoff",
        )
    elif requirements["review_refs"]:
        phase, reason = (
            "reflect_or_deliver",
            "Compare the reviewer's next test with feasible alternatives or document its blocker",
        )
    elif state["directions"]:
        phase, reason = (
            "reflect_or_deliver",
            "Reassess the evidence or deliver a bounded result given the remaining resources",
        )
    else:
        phase, reason = "formulate", "Formulate a discriminating direction for the frozen objective"
    if streamlined and not handoff and not unanswered and remaining > 0:
        phase = "await_experiment" if pending else "investigate"
        reason = "Inspect actual results and choose the next useful calculation or analysis"
    from .scientific_state import migrated_steering_ids

    maintenance_ids = migrated_steering_ids(service.root)
    data = dict(
        schema_version=1,
        revision=revision,
        **state["scope"],
        root="root",
        active=active,
        recommended=recommended,
        plan=state["directions"][active]["plan"] if active else None,
        phase=phase,
        decision_reason=reason,
        stop_recommended=not pending
        and (not unanswered or remaining <= 0)
        and (bool(handoff) or remaining <= 0),
        handoff_requirements=requirements,
        handoff_review_mode="independent_director"
        if _independent_handoffs(service) and requirements["required"]
        else "worker_only",
        handoff_request=state.get("handoff_request"),
        handoff_review_history=[
            {k: r.get(k) for k in ("id", "status", "created_at", "assessment")}
            for r in state.get("handoff_request_history", [])
        ],
        review_feedback=list(state.get("review_feedback", {}).values()),
        selections=state["selections"],
        reflections=state["reflections"],
        director_review_needed=[
            n["id"]
            for n in state["directions"].values()
            if n["scope_relation"] == "contested_pivot" and not n.get("director_ref")
        ],
        score_authority="Forecasts; alignment and value require independent judgment",
        remaining_experiment_seconds=remaining,
        ranking=ranking,
        allocation=allocation,
        pending_experiments=pending,
        interventions=interventions,
        pending_interventions=unanswered,
        events=sorted(
            [
                e
                for e in state["events"]
                if not (
                    e["kind"] in {"operator_steer", "intervention_response"}
                    and e.get("record_id") in maintenance_ids
                )
            ],
            key=lambda e: e["at"],
        ),
        nodes=[
            dict(
                id="root",
                parent=None,
                kind="root",
                title=state["scope"]["goal"],
                status="root",
                evidence_refs=[],
                review_refs=[],
            )
        ],
        edges=[],
        delivery=None,
    )
    if streamlined:
        data["nodes"][0].update(
            evidence_refs=[r["id"] for r in standalone if r["status"] == "succeeded"],
            current_experiments=[dict(id=r["id"], status=r["status"])
                                 for r in standalone if r["id"] in pending],
        )
        data["stop_recommended"] = not pending and remaining <= 0
    if free := view(service, state):
        data["free_exploration"] = free
        if proof := service.parallel_proof_status():
            free["parallel_proof"] = proof
        for problem in (free["decomposition"] or {}).get("subproblems", []):
            parent = "root" if problem["parent"] == "root" else "macro:" + problem["parent"]
            key = "macro:" + problem["id"]
            data["nodes"].append(
                dict(
                    id=key,
                    parent=parent,
                    kind="subproblem",
                    title=problem["question"],
                    question=problem["question"],
                    goal_link=problem["goal_contribution"],
                    status="subproblem",
                    hypotheses=problem["hypotheses"],
                    success_criteria=problem["success_criteria"],
                    evidence_refs=[],
                    review_refs=[],
                )
            )
            data["edges"].append(dict(source=parent, target=key, kind="decomposition"))
        if free["phase"] in {"macro_decomposition", "macro_redecomposition", "budget_closeout"}:
            data["phase"] = free["phase"]
            data["decision_reason"] = "; ".join(free["redecomposition_reasons"]) or free["phase"]
        ready_jump = next((r for r in ranking if r["eligible"] and r.get("jump_eligible")), None)
        free["jump"] = dict(
            config=configuration(service).jump.model_dump(mode="json"),
            recommended=ready_jump["direction"] if ready_jump else None,
            experiments=[
                dict(
                    experiment=r["id"],
                    direction=r["jump_execution"]["direction"],
                    execution_status=r["status"],
                    audit=service.jump_review_status(r),
                )
                for r in service._all("experiments")
                if r.get("jump_execution")
            ],
        )
        if ready_jump and not pending and not handoff:
            data["phase"] = "jump_ready"
            data["decision_reason"] = (
                "High-impact feasible experiment meets jump thresholds; execute before review"
            )
        data["stop_recommended"] = not pending and (
            free["budget"]["exhausted"] or free["goal_answered"] or bool(handoff)
        )
    current_experiments = defaultdict(list)
    for experiment in service._all("experiments"):
        if experiment["status"] in {"queued", "running"} and experiment.get("research_direction"):
            current_experiments[experiment["research_direction"]].append(
                dict(id=experiment["id"], status=experiment["status"])
            )
    for node in state["directions"].values():
        refs = [eid for eid, r in state["evidence"].items() if r["direction"] == node["id"]]
        reviews = [rid for rid, r in state["reviews"].items() if r["direction"] == node["id"]]
        data["nodes"].append(
            dict(
                node,
                basis_refs=node["evidence_refs"],
                evidence_refs=refs,
                review_refs=reviews,
                observations=[state["evidence"][e] for e in refs],
                reviews=[state["reviews"][r] for r in reviews],
                current_experiments=sorted(current_experiments[node["id"]], key=lambda r: r["id"]),
                priority=by_id[node["id"]]["marginal_value"],
            )
        )
        parent = node["parent"]
        if free and (
            parent == "root" or free["assignments"][parent] != free["assignments"][node["id"]]
        ):
            parent = "macro:" + free["assignments"][node["id"]]
        if free:
            data["nodes"][-1]["research_parent"] = node["parent"]
        data["nodes"][-1]["parent"] = parent
        data["edges"].append(dict(source=parent, target=node["id"], kind="direction"))
    if handoff:
        status = (
            "independently_reviewed"
            if state["reviews"]
            else "intermediate_evidence"
            if results
            else "no_verified_evidence"
        )
        handoff_hash = digest(handoff)
        report = _report_state(service, handoff_hash)
        if streamlined and report.get("status") == "accepted" and not pending:
            data["stop_recommended"] = True
        if free and report.get("goal_assessment"):
            synthesis = report["goal_assessment"]
            free["goal_answered"] = bool(synthesis["answered"] and report["status"] == "accepted")
            free["goal_review"] = dict(
                assessment=synthesis,
                report_ref=report.get("report_id"),
                packet_sha256=report["packet_sha256"],
                source="independent_report_review",
            )
        theory = handoff.get("theory_candidate")
        if theory:
            valid = {
                r
                for r in theory["explained_observations"]
                if state["evidence"].get(r, {}).get("status") == "checked_observation"
            }
            related = [r for r in state["reviews"].values() if valid.intersection(r["experiments"])]
            theory = dict(
                theory,
                verified_observation_refs=sorted(valid),
                related_claim_reviews=related,
                status=(
                    "candidate_requires_independent_prediction_test"
                    if len(valid) == len(theory["explained_observations"])
                    else "evidence_changed"
                ),
            )
        data["delivery"] = dict(
            handoff,
            status=status,
            results=results,
            theory_candidate=theory,
            theory_status=theory["status"] if theory else "no_theory_claimed",
            handoff_sha256=handoff_hash,
            handoff_source=state.get("handoff_source", "legacy"),
            report_review=report,
            unresolved_interventions=unanswered,
            unresolved_at_handoff=state.get("unanswered_at_handoff", []),
            pending_independent_report_review=report["status"] != "accepted",
            **(
                {"goal_answered": free["goal_answered"], "goal_review": free["goal_review"]}
                if free
                else {}
            ),
        )
    if free:
        assessment = (
            report.get("assessment", {}) if handoff and report.get("status") == "accepted" else {}
        )
        free["completion"] = goal_completion(service, state, assessment.get("goal_assessment"))
    return data


def exploration_tree(service):
    revision, state = Journal(service, "active").snapshot(FAMILY)
    _initialize(service, state)
    return _tree(service, state, revision)


def exploration_schema():
    return dict(
        schema_version=1,
        actions={name: m.model_json_schema() for name, m in MODELS.items()},
        guide=(
            "Propose a falsifiable question linked to the frozen goal and a researcher decision. "
            "Estimate costs, outcomes and instrument resolution. Select a feasible direction. "
            "Use the returned plan in lab.run and the claim ID as commitment for a subclaim. "
            "Respond to directed interventions with a decision, reason and next action. "
            "Observe actual receipts and reflect before branching. A single relevant experiment "
            "can support an intermediate handoff. Closing a direction only closes that test. "
            "Use review_feedback as a basis for successors. With compute time left, inspect "
            "the attainable tests. Explain any scientifically important limitation and when "
            "to revisit it in the handoff. A Director can weigh an actionable alternative "
            "to delivery or follow up an existing decision. "
            "A cutoff can retain the draft and its limitations. Forecasts, feasibility "
            "reviews and report acceptance do not adjudicate scientific claims."
        ),
    )


def exploration_command(service, action, payload=None, *, key=None, expected_revision=None):
    """Serialize tree updates under the same native study lock as plan and receipt admission."""
    _scope(service)
    from .research_policy import science_first
    payload = {} if payload is None else payload
    if action in {"schema", "status", "tree"}:
        Empty.model_validate(payload)
        return exploration_schema() if action == "schema" else exploration_tree(service)
    model = Empty if action == "checkpoint" else MODELS.get(action)
    if model is None:
        raise ValueError("Unknown exploration operation")
    spec = model.model_validate(payload)
    if key is not None and (not isinstance(key, str) or not key.strip() or len(key) > 160):
        raise ValueError("Use a nonempty request key of at most 160 characters")
    if expected_revision is not None and (
        type(expected_revision) is not int or expected_revision < 0
    ):
        raise ValueError("Expected revision must be a nonnegative integer")
    key = "explore:" + key if key is not None else None
    signature = digest([FAMILY, action, payload])
    journal = Journal(service, "active")
    with service.lock():
        cached = journal.cached(key, signature)
        if cached is not None:
            return cached
        if action != "checkpoint":
            from .global_goal_review import check_epoch

            check_epoch(service)
        revision, state = journal.snapshot(FAMILY)
        if expected_revision is not None and revision != expected_revision:
            raise ValueError("Exploration revision changed; reread before retrying")
        before = digest(state)
        _initialize(service, state)
        _refresh(service, state)
        if action == "checkpoint":
            _refresh_handoff_request(service, state)
        if not science_first(service) and state["handoff"] and action not in {
            "checkpoint",
            "deliver",
            "observe",
            "respond_intervention",
        }:
            raise ValueError(
                "Exploration has a handoff; another investigation requires a new study"
            )
        if action == "propose":
            _propose(service, state, spec)
        elif action in AGENDA_MODELS:
            agenda_command(service, state, action, spec)
        elif action == "select":
            if any(row["response"] is None for row in _interventions(service, state)):
                raise ValueError(
                    "Respond to the pending operator intervention before selecting a direction"
                )
            _select(service, state, spec)
        elif action == "respond_intervention":
            _respond_intervention(service, state, spec)
        elif action == "reflect":
            _reflect(state, spec)
        elif action == "update_cycle":
            update_cycle(service, state, spec)
        elif action == "observe":
            _direction(state, spec.direction)
            receipt = state["evidence"].get(spec.experiment)
            if receipt is None or receipt["direction"] != spec.direction:
                raise ValueError(
                    "Observation requires a terminal receipt for the selected plan and claim"
                )
            if spec.review is not None:
                review = state["reviews"].get(spec.review)
                if review is None or spec.experiment not in review["experiments"]:
                    raise ValueError(
                        "Review must independently verify this experiment and matching claim"
                    )
        elif action == "deliver":
            from .research_policy import science_first

            already_sealed = bool(state["handoff"])
            _refresh_handoff_request(service, state)
            retained_at_cutoff = not already_sealed and bool(state["handoff"])
            unanswered = [r["id"] for r in _interventions(service, state) if r["response"] is None]
            if (
                not state["handoff"]
                and unanswered
                and time.time() < execution_deadline(service.manifest)
            ):
                raise ValueError(
                    "Respond to the pending operator intervention before early handoff"
                )
            if state.get("pending") or (science_first(service) and any(
                r["status"] in {"queued", "running"} for r in service._all("experiments")
            )):
                raise ValueError("An experiment is running; await or cancel it before delivering")
            if (
                not retained_at_cutoff
                and spec.theory_candidate
                and any(
                    state["evidence"].get(ref, {}).get("status") != "checked_observation"
                    for ref in spec.theory_candidate.explained_observations
                )
            ):
                raise ValueError("Candidate theory must identify actual verified observations")
            if not state["handoff"]:
                ranking, remaining = _rank(service, state)
                requirements = _handoff_requirements(
                    state, ranking, remaining, director_enabled=_independent_handoffs(service)
                )
                _check_handoff_references(state, spec)
                if (remaining > 0 and requirements["pending_review_refs"]
                        and not science_first(service)):
                    raise ValueError(
                        "Await the pending independent claim review before early handoff"
                    )
            # Preserve pre-existing handoff hashes and their immutable reviewed packets.
            proposal = spec.model_dump(mode="json")
            if spec.continuation_assessment is None:
                proposal.pop("continuation_assessment")
            if not spec.source_files:
                proposal.pop("source_files")
            if retained_at_cutoff:
                # Preserve the pending author's draft over a simultaneous generic cutoff fallback.
                proposal = state["handoff"]
            if state["handoff"] and state["handoff"] != proposal:
                raise ValueError(
                    "A submitted handoff is immutable; use an independent report assessment"
                )
            if state["handoff"] != proposal:
                if requirements["required"] and _independent_handoffs(service):
                    _request_handoff(service, state, proposal)
                else:
                    source = "compute_cutoff" if remaining <= 0 else "worker_only"
                    _retain_handoff(state, proposal, source, unanswered)
        if state.get("handoff_request", {}).get("status") == "pending" and action not in {
            "checkpoint",
            "deliver",
        }:
            _refresh_handoff_request(service, state)
        after = digest(state)
        commit = before != after or key is not None
        result = _tree(service, state, revision + int(commit))
        if commit:
            journal.save(
                FAMILY,
                result["revision"],
                state,
                dict(operation=action, inputs=payload, before=before, after=after),
                result,
                key=key,
                signature=signature,
            )
        return result


def exploration_checkpoint(service):
    return exploration_command(service, "checkpoint")
