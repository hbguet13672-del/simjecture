"""Goal-constrained research search above Simjecture's native evidence machinery.

Experiment receipts are the rollouts, never successful tool calls. Search statistics
are rebuilt from current verified evidence, so retries and invalidated outputs cannot
create scientific reward. Macro revisions and cross-branch inferences are journaled
separately from the immutable experimental/claim-review records.
"""

from __future__ import annotations

import math
import re
import time
from collections import defaultdict
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .research_harness import digest
from .research_issues import Identifier, TasteModel, Text

Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Refs = Annotated[list[Identifier], Field(max_length=64)]


class FreeExplorationConfig(TasteModel):
    hypothesis_scope: Annotated[dict[Identifier, Text], Field(min_length=1, max_length=32)]
    excluded: list[Text] = Field(default_factory=list, max_length=32)
    max_experiments: int = Field(default=64, ge=1, le=100000)
    max_directions: int = Field(default=128, ge=2, le=10000)
    max_decompositions: int = Field(default=8, ge=1, le=128)
    max_depth: int = Field(default=6, ge=1, le=32)
    initial_breadth: int = Field(default=2, ge=2, le=16)
    widening_constant: float = Field(default=2.0, ge=2, le=32, allow_inf_nan=False)
    widening_alpha: float = Field(default=0.5, gt=0, lt=1, allow_inf_nan=False)
    exploration_constant: float = Field(
        default=1.4142135623730951, ge=0, le=10, allow_inf_nan=False
    )
    reframe_interval: int = Field(default=6, ge=1, le=10000)
    dynamic_redecomposition: bool = True
    cross_branch_evidence: bool = True
    reward_policy: Literal["scientific_value", "bayesian_surprise"] = "scientific_value"

    @model_validator(mode="after")
    def breadth_fits(self):
        if self.initial_breadth > min(self.max_directions, self.widening_constant):
            raise ValueError("Initial breadth must fit the branch and widening allowances")
        return self


class Hypothesis(TasteModel):
    id: Identifier
    statement: Text
    falsifier: Text
    assumptions: Annotated[list[Text], Field(min_length=1, max_length=16)]


class Subproblem(TasteModel):
    id: Identifier
    parent: Identifier = "root"
    question: Text
    goal_contribution: Text
    scope_refs: Annotated[Refs, Field(min_length=1)]
    success_criteria: Annotated[list[Text], Field(min_length=1, max_length=16)]
    hypotheses: Annotated[list[Hypothesis], Field(min_length=1, max_length=16)]
    priority: Unit = 0.5


class Decompose(TasteModel):
    operation: Literal["initial", "split", "merge", "reorganize", "supplement", "reprioritize"]
    rationale: Text
    subproblems: Annotated[list[Subproblem], Field(min_length=2, max_length=128)]
    lineage: dict[Identifier, Refs] = Field(default_factory=dict, max_length=128)
    reassignments: dict[Identifier, Identifier] = Field(default_factory=dict, max_length=10000)
    evidence_refs: Refs = Field(default_factory=list)


class ScientificAssessment(TasteModel):
    direction: Identifier
    evidence_refs: Annotated[Refs, Field(min_length=1)]
    explanation_contribution: Unit
    mechanism_identification: Unit
    counterexample_significance: Unit
    unresolved_questions: Annotated[list[Text], Field(max_length=32)]
    followup_potential: Unit
    rationale: Text
    posterior_samples: list[bool] = Field(default_factory=list, max_length=256)


class EvidenceTransfer(TasteModel):
    source: Identifier
    target: Identifier
    metric_map: Annotated[dict[Identifier, Identifier], Field(min_length=1, max_length=12)]
    rationale: Text


class GoalSynthesis(TasteModel):
    answered: bool
    answer: Text
    coverage: dict[Identifier, Refs] = Field(default_factory=dict, max_length=128)
    unresolved_questions: Annotated[list[Text], Field(max_length=32)]
    next_decomposition: Annotated[list[Text], Field(max_length=16)]

    @model_validator(mode="after")
    def grounded_answer(self):
        if self.answered and (not self.coverage or self.next_decomposition):
            raise ValueError("An answered goal needs reviewed coverage and no blocking reframe")
        if not self.answered and not self.unresolved_questions:
            raise ValueError("An unanswered goal must identify its scientific gaps")
        return self


MODELS = dict(decompose=Decompose, assess=ScientificAssessment, link_evidence=EvidenceTransfer)


def configuration(service):
    raw = service.manifest.get("free_exploration")
    return FreeExplorationConfig.model_validate(raw) if raw is not None else None


def initialize(service, state):
    config = configuration(service)
    if config is None:
        return
    frozen = config.model_dump(mode="json")
    if "goal_search" in state:
        if state["goal_search"]["config"] != frozen:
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
    known = _refs(state)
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
        if (row.get("superseded_by") and row["status"] == "closed" and not row.get("plan")
                and row["superseded_by"] in ({r.id for r in spec.directions} | state["directions"].keys())):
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
        if not row.scope_refs or set(row.scope_refs) - set(problem["scope_refs"]):
            raise ValueError("Every branch must declare its frozen hypothesis scope")
        if not row.hypothesis_ids or set(row.hypothesis_ids) - {
            h["id"] for h in problem["hypotheses"]
        }:
            raise ValueError("Bind the experiment to actual candidate hypotheses of its subproblem")
        if any(p.mechanism not in row.hypothesis_ids for p in row.predictions):
            raise ValueError(
                "Each quantitative prediction must identify a declared candidate hypothesis"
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
    available = {search["assignments"][r["direction"]] for r in ranking if r["eligible"]}
    missing = uncovered - available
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
        elif due:
            reason = "Scientific feedback requires macro redecomposition before more experiments"
        elif missing:
            reason = "Breadth validation needs a candidate in: " + ", ".join(sorted(missing))
        elif uncovered and problem not in uncovered:
            reason = "Complete initial breadth validation before deepening a tested subproblem"
        elif shared:
            reason = (
                "Shared evidence already tests this contrast; design a successor or replication"
            )
        if reason and entry["eligible"]:
            entry.update(eligible=False, reason=reason)
    return sorted(
        ranking,
        key=lambda r: (
            not r["eligible"],
            tuple(-v for v in scores[r["direction"]]),
            r["estimated_seconds"],
            r["direction"],
        ),
    )


def before_select(service, state, spec, ranking):
    if configuration(service) is None:
        return
    recommended = next((r["direction"] for r in ranking if r["eligible"]), None)
    if spec.direction is not None and spec.direction != recommended:
        node = state["directions"].get(spec.direction)
        if node and spec.director_ref:
            record = service._read("director", spec.director_ref)
            if (record.get("decision") == "replan"
                    and record.get("created_at", 0) >= node["proposed_at"]
                    and spec.direction in re.findall(
                        r"[a-z][a-z0-9_-]*",
                        record.get("rationale", "") + " " + record.get("next_action", ""),
                    )):
                # MCTS is scheduling advice. A current independent Director
                # retains its existing authority to choose another eligible test.
                return
        raise ValueError(
            "Use the MCTS recommended branch, a current Director replan naming this "
            "direction, or revise the evidence-linked assessment first"
        )


def admission_guard(service, *, state=None, plan=None, stage="evidence", purpose=None):
    config = configuration(service)
    if config is None:
        return
    if len(service._all("experiments")) >= config.max_experiments:
        raise ValueError("Goal exploration experiment budget exhausted")
    if state is None:
        from .autonomous_exploration import FAMILY
        from .research_harness import Journal

        _, state = Journal(service, "active").snapshot(FAMILY)
    if not state.get("goal_search") or not _current(state):
        raise ValueError("Decompose the scientific goal before starting experiments")
    if stage == "exploration" and purpose == "diagnostic" and state.get("handoff"):
        return
    if budget_status(service, state)["exhausted"] or _reframe_reasons(service, state):
        raise ValueError("Goal search requires budget closeout or macro redecomposition")
    active = state.get("active")
    node = state["directions"].get(active, {})
    if (not plan or plan != node.get("plan")
            or node.get("status") not in {"active", "observed", "blocked"}):
        raise ValueError("Use the active MCTS direction's immutable plan for every experiment")


def validate_goal_assessment(service, state, assessment):
    goal = assessment.get("goal_assessment")
    if goal is None:
        raise ValueError("Independently assess whether the original scientific goal is answered")
    synthesis = GoalSynthesis.model_validate(goal)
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
    if not _current(state):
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
        goal_review=review,
        goal_review_history=search["goal_reviews"],
        goal_answered=bool(review and review["assessment"]["answered"]),
        authority=(
            "Search scores and transferred evidence are provisional; "
            "native claim reviews decide science"
        ),
    )


def command(service, state, action, spec):
    if configuration(service) is None:
        raise ValueError("This study has no frozen goal-constrained free exploration contract")
    {"decompose": decompose, "assess": assess, "link_evidence": link_evidence}[action](
        service, state, spec
    )


def worker_guidance(service):
    if configuration(service) is None:
        return ""
    return """
This study uses Goal-Constrained Free Exploration, the enhanced exploration workflow.
Run the complete loop autonomously: macro decomposition -> breadth validation ->
scientific-value selection -> deeper experiments -> evidence-driven macro redecomposition.
Before proposing experiments call explore('decompose', ...): partition the ORIGINAL
question into subproblems with goal_contribution, frozen scope_refs, success_criteria,
candidate hypotheses (statement, assumptions, falsifier) and priorities. Inspect the action
schema first. Design distinct initial low-cost tests across the leaf subproblems, rather
than immediately optimizing one hypothesis. Bind each Direction to subproblem,
hypothesis_ids and scope_refs. Supply evidence_context and exact measurement_definitions
when observations could transfer. Prediction.mechanism identifies a declared hypothesis.
Use the host's MCTS recommended direction, then the native immutable plan, experimental
tools, counterexample search, minimal hypothesis repair, numerical controls and independent
claim review. Experiment receipts are real rollouts; engineering success is not discovery.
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
