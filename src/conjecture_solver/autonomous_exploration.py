"""Evidence-linked direction selection for an operator's frozen scientific objective."""

from __future__ import annotations

import json
import math
import re
import time
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from typing import Annotated, Literal

from pydantic import Field, model_validator

from . import goal_exploration as goal_search
from .harness_progress import _reviewed
from .research_continuation import steering
from .research_experiment_search import DEFAULT_TIE_TOLERANCE, Prediction, order_by_scientific_value
from .research_finalization import execution_deadline, report_status
from .research_harness import Journal, digest
from .research_issues import Identifier, TasteModel, Text
from .research_notebook import ResearchNote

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
    metric: Identifier | None = Field(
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
        dict[Identifier, Annotated[list[Text], Field(min_length=2, max_length=2)]],
        Field(
            max_length=12, description="Optional prospective metric aliases to [output, JSON path]"
        ),
    ] = Field(default_factory=dict)
    measurement_definitions: dict[Identifier, MeasurementDefinition] = Field(
        default_factory=dict, max_length=12
    )
    predictions: list[Prediction] = Field(
        default_factory=list, max_length=16,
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
    hypothesis_ids: Refs = Field(default_factory=list)
    scope_refs: Refs = Field(default_factory=list)
    evidence_context: Text | None = None
    belief_prior_samples: list[bool] = Field(default_factory=list, max_length=256)

    @model_validator(mode="after")
    def meaningful_branches(self):
        if bool(self.repair_case) != bool(self.repair_candidate):
            raise ValueError("An execution repair names both its case and searched candidate")
        if self.resolution and self.resolution.metric and self.resolution.metric not in self.metrics:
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
    limitations: Annotated[list[Text], Field(min_length=1, max_length=32)]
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
    **goal_search.MODELS,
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
    goal_search.initialize(service, state)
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


def _rank(service, state):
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
        reason = None
        if row["status"] in {"closed", "blocked"} or (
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
                marginal_value_bounds=[0.0, potential] if adjusted is None else [adjusted, adjusted],
                overlap_with_tested=overlap,
                decision_relevance=row["decision_relevance"],
                detectability_ratio=ratio,
                estimated_seconds=cost,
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
                r for r in ranking
                if r["eligible"] == eligible and (r["marginal_value"] is not None) == known
            ]
            field = "marginal_value" if known else "potential_value"
            order.extend(order_by_scientific_value(
                group, tolerance, score=lambda r: r[field],
                cost=lambda r: (r["estimated_seconds"], r["direction"]),
            ))
    return goal_search.rank(service, state, order), remaining


def _propose(service, state, spec):
    goal_search.before_propose(service, state, spec)
    history = list(state["directions"].values())
    steer = {r["id"]: r for r in steering(service.root)}
    director = {r["id"]: r for r in service._all("director") if r.get("decision") == "replan"}
    for proposal in spec.directions:
        row = proposal.model_dump(mode="json")
        execution_repair = False
        if proposal.repair_case:
            if service.taste_config().extensions.get("repair") != "active":
                raise ValueError("Execution repair requires the active repair module")
            case = Journal(service, "active").snapshot("ideas")[1].get("repair_cases", {}).get(proposal.repair_case)
            if not case or case["status"] != "open":
                raise ValueError("Unknown or suspended execution repair case")
            repair = next((p for p in case["rounds"][-1]["proposals"] if p["candidate"] == proposal.repair_candidate), None)
            core = case["spec"]["core"]
            if not repair or any(row[field] != core[name] for field, name in (
                ("question", "proposition"), ("mechanism", "mechanism"), ("observable", "observable")
            )) or not set(core["invariant_controls"]) <= set(proposal.controls):
                raise ValueError("Execution repair must retain the searched scientific core and controls")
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
        if (state["selections"] and proposal.parent == "root" and not new_basis
                and "goal_search" not in state):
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
            inherited.update(goal_search.related_evidence(state, parent["id"]))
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
            comparisons = [
                _similarity(row[k], previous[k])
                for k in ("question", "mechanism", "observable", "test")
            ]
            same_design = all(
                _similarity(_parameter_template(row[k]), _parameter_template(previous[k])) >= 0.76
                for k in ("mechanism", "observable", "test")
            )
            if same_design and not (proposal.replication_of or proposal.discrimination_test or execution_repair):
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
            ):
                raise ValueError("Repeated thresholds require new evidence changing the decision")
            identical_action = all(
                _norm(row[k]) == _norm(previous[k]) for k in ("mechanism", "observable", "test")
            )
            predeclared_contrast = proposal.discrimination_test and not identical_action
            if not proposal.replication_of and not execution_repair and (
                identical_action
                or (all(s >= 0.9 for s in comparisons) and not predeclared_contrast)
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
    goal_search.after_propose(state, spec)


def _select(service, state, spec):
    ranking, _ = _rank(service, state)
    goal_search.before_select(service, state, spec, ranking)
    chosen = spec.direction or next((r["direction"] for r in ranking if r["eligible"]), None)
    entry = next((r for r in ranking if r["direction"] == chosen), None)
    authorizing = bool(
        entry
        and spec.director_ref
        and entry["reason"]
        and entry["reason"].startswith("requires a Director")
    )
    if entry is None or not (
        entry["eligible"] or authorizing and entry["fits"] and entry["potential_value"] > 1e-12
        and entry["marginal_value"] != 0
    ):
        raise ValueError("No eligible direction for this selection")
    node = _direction(state, chosen)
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
    if issue and (not taste or issue not in taste["issues"]
                  or taste["issues"][issue]["claim_id"] != spec.claim_id):
        raise ValueError("The named issue must exist and refer to this scientific claim")
    matching_plan = spec.plan
    if taste and not node["plan"]:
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
            and (search["selected"] or service._taste_search_current(
                taste, search, candidate_id=candidate["candidate_id"]
            ) and any(r["candidate"] == candidate["candidate_id"] and r["eligible"]
                      for r in search["ranking"]))
        ]
        # Only a unique exact prospective operation can authorize automatic plan reuse.
        if len(candidates) == 1:
            search, candidate = candidates[0]
            if not search["selected"]:
                service._taste_select(taste, dict(
                    search=search["search_id"], candidate=candidate["candidate_id"], reason=spec.reason
                ), existing_plan=matching_plan)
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
            estimated_seconds=node["estimated_seconds"],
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
    goal_search.record_selection(state)
    state["selections"].append(
        dict(
            direction=chosen,
            previous=previous,
            plan=note["id"],
            reason=spec.reason,
            director_ref=node.get("director_ref"),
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
            **({"mcts_selection": {
                "decomposition_revision": state["goal_search"]["decompositions"][-1]["revision"],
                "candidates": [
                    {k: r[k] for k in ("direction", "eligible", "reason", "mcts_path",
                                      "mcts_visits", "mcts_mean_value", "mcts_uct")}
                    for r in ranking
                ],
            }} if "goal_search" in state else {}),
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
        metrics = {}
        if receipt["status"] == "succeeded":
            try:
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
                    metrics = {name: cell["value"] for name, cell in cells.items()
                               if cell["status"] == "available"}
                    if not metrics:
                        raise ValueError("Specified observations are unavailable")
                if diagnostic:
                    if not metrics:
                        raise ValueError("Diagnostic has no verified metric")
                    status, reason = "checked_diagnostic", "Host verified exploratory output fields"
                else:
                    status, reason = "checked_observation", "Host verified the recorded artifacts"
            except (ValueError, OSError, KeyError) as error:
                reason = f"Evidence check failed ({type(error).__name__})"
        row = dict(
            direction=node["id"],
            experiment=experiment,
            status=status,
            reason=reason,
            sha256=fingerprint(receipt),
            claim_id=node["claim_id"],
            outputs=sorted(name for name in receipt.get("outputs", [])
                           if name in receipt.get("artifacts", {})),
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
    goal_search.synchronize(service, state)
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
            **({"next_test_metrics": verdict["next_test_metrics"]} if verdict.get("next_test_metrics") else {}),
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
                **({"goal_assessment": row["assessment"]["goal_assessment"]}
                   if (row.get("assessment") or {}).get("goal_assessment") else {}),
            )
        except (ValueError, KeyError, OSError):
            continue
    return dict(status="pending")


def _independent_handoffs(service):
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
    exhausted = "goal_search" in state and goal_search.budget_status(service, state)["exhausted"]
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
            goal_search.apply_goal_assessment(service, state, assessment, director_id)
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
        matching = [name for name, field in definitions.items() if field["unit"] == resolution["unit"]]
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
            outcome["decision"] for key, outcome in node["outcomes"].items()
            if outcome["probability"] > 0 and (
                key == prediction["mechanism"] or prediction.get("expected") == outcome["prediction"]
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
                if upper is not None and lower is not None:
                    if lower - upper > resolution["measurement_resolution"]:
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
                if (type(value) in (int, float) and math.isfinite(value) and definition.get("unit") == unit
                        and field and field[0] in receipt["outputs"]):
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
        resolved_contrast = ratio is not None and ratio >= 1 and (
            node.get("discrimination_test") or _resolvable_rivals(node)
        )
        if node["plan"] or node["evidence_refs"] or node["guidance_refs"] or resolved_contrast:
            directions.append(node["id"])
    # An independent request for a discriminating test can precede a worker proposal.
    # Stop resurfacing it when a direction citing the request has produced a checked receipt.
    addressed = _tested_review_requests(state)
    untested_reviews = [
        rid for rid, feedback in state.get("review_feedback", {}).items()
        if rid not in addressed and feedback.get("next_test") and feedback.get("evidence_gaps")
    ]
    prior = state.get("handoff_request") or {}
    return dict(
        # A Worker can empty its candidate queue by pausing directions. The existing
        # Director judges whether a new attainable test is worthwhile before early delivery.
        required=bool(
            not state["handoff"] and remaining > 0
            and (director_enabled or directions or untested_reviews
                 or prior.get("status") in {"pending", "continue"})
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
    ranking, remaining = _rank(service, state)
    by_id = {r["direction"]: r for r in ranking}
    active = state["active"]
    recommended = next((r["direction"] for r in ranking if r["eligible"]), None)
    results = _results(state)
    requirements = _handoff_requirements(
        state, ranking, remaining, director_enabled=_independent_handoffs(service)
    )
    handoff = state["handoff"]
    pending = state.get("pending", [])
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
            else "Resolving power is unknown. Estimate it for the most valuable feasible candidate.",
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
    from .research_maintenance import migrated_steering_ids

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
        pending_experiments=pending,
        interventions=interventions,
        pending_interventions=unanswered,
        events=sorted(
            [e for e in state["events"] if not (
                e["kind"] in {"operator_steer", "intervention_response"}
                and e.get("record_id") in maintenance_ids
            )], key=lambda e: e["at"],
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
    if free := goal_search.view(service, state):
        data["free_exploration"] = free
        for problem in (free["decomposition"] or {}).get("subproblems", []):
            parent = "root" if problem["parent"] == "root" else "macro:" + problem["parent"]
            key = "macro:" + problem["id"]
            data["nodes"].append(dict(
                id=key, parent=parent, kind="subproblem", title=problem["question"],
                question=problem["question"], goal_link=problem["goal_contribution"],
                status="subproblem", hypotheses=problem["hypotheses"],
                success_criteria=problem["success_criteria"], evidence_refs=[], review_refs=[],
            ))
            data["edges"].append(dict(source=parent, target=key, kind="decomposition"))
        if free["phase"] in {"macro_decomposition", "macro_redecomposition", "budget_closeout"}:
            data["phase"] = free["phase"]
            data["decision_reason"] = "; ".join(free["redecomposition_reasons"]) or free["phase"]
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
            parent == "root"
            or free["assignments"][parent] != free["assignments"][node["id"]]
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
        if free and report.get("goal_assessment"):
            synthesis = report["goal_assessment"]
            free["goal_answered"] = bool(synthesis["answered"] and report["status"] == "accepted")
            free["goal_review"] = dict(
                assessment=synthesis, report_ref=report.get("report_id"),
                packet_sha256=report["packet_sha256"], source="independent_report_review",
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
            **({"goal_answered": free["goal_answered"], "goal_review": free["goal_review"]}
               if free else {}),
        )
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
        revision, state = journal.snapshot(FAMILY)
        if expected_revision is not None and revision != expected_revision:
            raise ValueError("Exploration revision changed; reread before retrying")
        before = digest(state)
        _initialize(service, state)
        _refresh(service, state)
        if action == "checkpoint":
            _refresh_handoff_request(service, state)
        if state["handoff"] and action not in {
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
        elif action in goal_search.MODELS:
            goal_search.command(service, state, action, spec)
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
            if state.get("pending"):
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
                if remaining > 0 and requirements["pending_review_refs"]:
                    raise ValueError("Await the pending independent claim review before early handoff")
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
