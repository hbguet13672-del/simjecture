"""Prospective competing predictions and configurable, non-Bayesian heuristic search."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_validator

from .research_issues import Identifier, References, TasteModel, Text

UnitScore = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Nonnegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class Mechanism(TasteModel):
    mechanism_id: Identifier
    target: Identifier
    claim_id: Identifier | None = None
    review_refs: References = Field(default_factory=list)
    explanation: Text
    applicable_conditions: Text
    observable_predictions: Annotated[list[Text], Field(min_length=1, max_length=16)]
    evidence_refs: References = Field(default_factory=list)
    status: Literal["untested", "consistent", "conflicting", "indistinguishable", "excluded"] = (
        "untested"
    )
    unknown_explanations_possible: bool = True
    coexistence: Text


class Prediction(TasteModel):
    mechanism: Identifier
    observable: Text
    expected: Text | None
    conditions: Text
    numerical_controls: Annotated[list[Text], Field(min_length=1, max_length=16)]
    discriminator: Text
    unknown_reason: Text | None = None
    # A named lab.compare metric. Bounds describe a prospective prediction, not acceptance.
    metric: Annotated[str, Field(min_length=1, max_length=160)] | None = None
    lower: Annotated[float, Field(allow_inf_nan=False)] | None = None
    upper: Annotated[float, Field(allow_inf_nan=False)] | None = None

    @model_validator(mode="after")
    def complete(self):
        if self.expected is None and self.unknown_reason is None:
            raise ValueError("Unknown prediction requires unknown_reason")
        if (self.lower is not None or self.upper is not None) and self.metric is None:
            raise ValueError("Quantitative prediction requires a metric")
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError("Prediction bounds have an empty intersection")
        return self


class Control(TasteModel):
    name: Text
    kind: Literal["numerical", "physical"]
    arrangement: Text
    evidence_refs: References = Field(default_factory=list)


class ResourceEstimate(TasteModel):
    cpus: Annotated[int, Field(ge=1, le=65536)]
    memory_mb: Annotated[int, Field(ge=128, le=16 * 1024**2)]
    gpus: Annotated[int, Field(ge=0, le=256)]


class ExecutionPlan(TasteModel):
    source: Annotated[str, Field(min_length=1, max_length=500)]
    args: Annotated[list[str], Field(max_length=128)] = Field(default_factory=list)
    inputs: Annotated[list[str], Field(max_length=64)] = Field(default_factory=list)
    outputs: Annotated[list[str], Field(min_length=1, max_length=32)]
    capability: Identifier | None = None
    stage: Literal["exploration", "evidence"] = "evidence"
    method: Identifier | None = None
    timeout: Positive = 60.0
    machine: Identifier | None = None
    resources: ResourceEstimate | None = None
    remote_inputs: dict[str, dict[str, str]] = Field(default_factory=dict, max_length=64)


class Score(TasteModel):
    D: UnitScore | None = None
    I: UnitScore | None = None  # noqa: E741 - published project scoring notation
    U: UnitScore | None = None
    F: UnitScore | None = None
    reasons: dict[Literal["D", "I", "U", "F"], Text]
    evidence_refs: References = Field(default_factory=list)
    unknown_reason: Text | None = None

    @model_validator(mode="after")
    def explained(self):
        if set(self.reasons) != {"D", "I", "U", "F"}:
            raise ValueError("Explain all four heuristic scores")
        if any(getattr(self, k) is None for k in ("D", "I", "U", "F")) and not self.unknown_reason:
            raise ValueError("Missing score requires unknown_reason, not a default zero")
        return self


class Candidate(TasteModel):
    candidate_id: Identifier
    target: Identifier
    operation: Text
    distinctness: Text
    execution: ExecutionPlan | None = Field(
        default=None,
        description="Omit before implementation. The selected plan binds its first actual program at native run admission; unchosen alternatives need no dummy programs.",
    )
    metrics: dict[str, list[str]] = Field(default_factory=dict, max_length=12)
    predictions: Annotated[list[Prediction], Field(max_length=16)]
    missing_predictions_reason: Text | None = None
    controls: Annotated[list[Control], Field(min_length=1, max_length=16)]
    expected_evidence: Text
    outcome_decisions: Annotated[dict[str, Text], Field(min_length=1, max_length=8)]
    estimated_seconds: Positive | None
    estimated_storage_bytes: Annotated[int, Field(ge=0)] | None
    estimated_cost: Nonnegative | None
    cost_unit: Text
    unknown_cost_reason: Text | None = None
    dependencies: References = Field(default_factory=list)
    cheaper_alternative: Text
    replication_reason: Text | None = None
    score: Score

    @model_validator(mode="after")
    def honest_unknowns(self):
        if not self.predictions and not self.missing_predictions_reason:
            raise ValueError("Missing predictions require an explicit reason")
        if len({(p.mechanism, p.metric, p.conditions) for p in self.predictions}) != len(self.predictions):
            raise ValueError("Duplicate mechanism, metric and conditions in prediction matrix row")
        if (
            self.estimated_seconds is None
            or self.estimated_storage_bytes is None
            or self.estimated_cost is None
        ) and not self.unknown_cost_reason:
            raise ValueError("Unknown cost requires unknown_cost_reason")
        return self


class SearchRequest(TasteModel):
    search_id: Identifier
    trigger: Literal[
        "initial", "mechanisms", "anomaly", "routes", "expensive", "review_gap", "replan"
    ]
    target: Identifier
    candidates: Annotated[list[Candidate], Field(min_length=1, max_length=4)]
    single_candidate_reason: Text | None = None
    budget_seconds: Positive

    @model_validator(mode="after")
    def distinct_candidates(self):
        if len(self.candidates) == 1 and not self.single_candidate_reason:
            raise ValueError("A single feasible candidate needs a scientific reason")
        if len({c.candidate_id for c in self.candidates}) != len(self.candidates):
            raise ValueError("Duplicate candidate IDs")
        for field in ("operation", "distinctness"):
            texts = [" ".join(getattr(c, field).lower().split()) for c in self.candidates]
            if len(set(texts)) != len(texts):
                raise ValueError("Candidates must describe substantively distinct operations")
        if any(c.target != self.target for c in self.candidates):
            raise ValueError("All candidates must address the search target")
        return self


class Selection(TasteModel):
    search: Identifier
    candidate: Identifier | None = None
    reason: Text


class Feedback(TasteModel):
    search: Identifier
    experiment: Identifier
    deviation_reason: Text | None = None
    metrics: Annotated[dict[str, list[str]], Field(max_length=12)] = Field(default_factory=dict)
    interpretation: Text
    issue_conflict: Text | None = None


SCORE_RUBRIC = {
    "D": "0=no distinction; .5=partial; 1=separates plausible mechanisms with controls",
    "I": "0=optional extension; .5=supporting evidence; 1=blocks the original core answer",
    "U": "0=known/redundant; .5=reduces one gap; 1=resolves a decisive uncertainty",
    "F": "0=no demonstrated path; .5=qualification needed; 1=ready, controlled, feasible",
}


DEFAULT_TIE_TOLERANCE = 0.03


def order_by_scientific_value(rows, tolerance, *, score, cost):
    """Within each band of comparable scientific value, prefer the lower feasible cost."""
    remaining = sorted(rows, key=score, reverse=True)
    result = []
    start = 0
    while start < len(remaining):
        top = score(remaining[start])
        end = start + 1
        while end < len(remaining) and top - score(remaining[end]) <= tolerance:
            end += 1
        result.extend(sorted(remaining[start:end], key=cost))
        start = end
    return result


def rank_candidates(candidates, checks, weights, tie_tolerance):
    """Hard constraints first; close scientific scores favor lower known wall cost."""
    ranked = []
    for candidate in candidates:
        identifier = candidate["candidate_id"]
        components = candidate["score"]
        score = (
            sum(weights[k] * components[k] for k in weights)
            if all(components[k] is not None for k in weights)
            else None
        )
        reasons = list(checks[identifier])
        if score is None:
            reasons.append("Scientific score is incomplete; obtain missing information")
        ranked.append(
            dict(candidate=identifier, score=score, eligible=not reasons, reasons=reasons)
        )
    eligible = [r for r in ranked if r["eligible"]]
    by_id = {c["candidate_id"]: c for c in candidates}
    order = order_by_scientific_value(
        eligible, tie_tolerance, score=lambda r: r["score"],
        cost=lambda r: (
            by_id[r["candidate"]]["estimated_seconds"],
            by_id[r["candidate"]]["estimated_cost"],
            r["candidate"],
        ),
    )
    order.extend(sorted((r for r in ranked if not r["eligible"]), key=lambda r: r["candidate"]))
    selected = next((r["candidate"] for r in order if r["eligible"]), None)
    for i, row in enumerate(order):
        row["rank"] = i + 1 if row["eligible"] else None
        row["selection_reason"] = (
            "Recommended by configured heuristic and near-tie cost rule"
            if row["candidate"] == selected
            else "; ".join(row["reasons"])
            if row["reasons"]
            else "Lower heuristic rank or higher cost within configured score tolerance"
        )
    return order, selected
