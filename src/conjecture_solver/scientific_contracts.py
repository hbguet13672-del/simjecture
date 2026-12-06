"""Scientific contracts, experiment portfolios and source-grounded knowledge."""

from __future__ import annotations

import json
import math
import time
from contextlib import suppress
from pathlib import Path
from typing import Annotated, Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Issues


Identifier = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,95}$")]
Text = Annotated[str, Field(min_length=1, max_length=2400)]
References = Annotated[list[Identifier], Field(max_length=64)]
IssueStatus = Literal["open", "partial", "provisional", "resolved", "blocked"]


class TasteModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class ScientificIssue(TasteModel):
    issue_id: Identifier
    question: Text
    claim_id: Identifier = "root"
    priority: Literal["P0", "P1", "P2"] = "P0"
    status: IssueStatus = "open"
    related_hypotheses: References = Field(default_factory=list)
    evidence_refs: References = Field(default_factory=list)
    evidence_gap: Text
    resolution_criteria: Annotated[list[Text], Field(min_length=1, max_length=16)]
    dependencies: References = Field(default_factory=list)
    candidate_plans: References = Field(default_factory=list)
    review_refs: References = Field(default_factory=list)

    @model_validator(mode="after")
    def distinct_links(self):
        for field in (
            "related_hypotheses",
            "evidence_refs",
            "dependencies",
            "candidate_plans",
            "review_refs",
        ):
            refs = getattr(self, field)
            if len(set(refs)) != len(refs):
                raise ValueError(f"Duplicate {field}")
        return self


class IssueChange(TasteModel):
    issue: ScientificIssue
    reason: Text


def validate_dependencies(issues):
    """Check the whole graph including resolved/blocked nodes, not just ready issues."""
    visiting, visited = set(), set()

    def visit(identifier):
        if identifier in visiting:
            raise ValueError("Cyclic issue dependencies (including self dependency)")
        if identifier in visited:
            return
        if identifier not in issues:
            raise ValueError(f"Unknown issue dependency: {identifier}")
        visiting.add(identifier)
        for dependency in issues[identifier]["dependencies"]:
            visit(dependency)
        visiting.remove(identifier)
        visited.add(identifier)

    for identifier in issues:
        visit(identifier)


def ready_issues(issues):
    """Unresolved, unblocked P0 first, only after every dependency is resolved."""
    return sorted(
        (
            row
            for row in issues.values()
            if row["status"] not in {"resolved", "blocked"}
            and all(issues[d]["status"] == "resolved" for d in row["dependencies"])
        ),
        key=lambda row: (row["priority"], row["issue_id"]),
    )


# Experiment search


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
    metric: Annotated[str, Field(min_length=1)] | None = None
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


class StorageForecast(TasteModel):
    """Incremental peak allocation, including simultaneously retained copies."""

    raw_bytes: Annotated[int, Field(ge=0)]
    temporary_bytes: Annotated[int, Field(ge=0)]
    archive_bytes: Annotated[int, Field(ge=0)]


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
    storage_forecast: StorageForecast | None = None
    remote_inputs: dict[str, dict[str, str]] = Field(default_factory=dict, max_length=64)


class EmpiricalCost(TasteModel):
    progress: Identifier
    execution: ExecutionPlan
    context: Annotated[dict[Identifier, float | str | bool], Field(min_length=1, max_length=32)]


class ReductionSupport(TasteModel):
    claim: Identifier
    review: Identifier
    features: Annotated[list[Identifier], Field(min_length=1, max_length=24)]
    rationale: Text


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
        description=(
            "Omit before implementation. The selected plan binds its first actual program "
            "at native run admission; unchosen alternatives need no dummy programs."
        ),
    )
    metrics: dict[str, list[str]] = Field(default_factory=dict)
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
        if len({(p.mechanism, p.metric, p.conditions) for p in self.predictions}) != len(
            self.predictions
        ):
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
    metrics: dict[str, list[str]] = Field(default_factory=dict)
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
        eligible,
        tie_tolerance,
        score=lambda r: r["score"],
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


# Protocol


Module = Literal[
    "novelty",
    "repair",
    "oed",
    "progress",
    "stagnation",
    "strategy",
    "context",
    "isolation",
    "visibility",
    "experience",
    "value_feedback",
    "reactivation",
    "evaluation",
]
Mode = Literal["off", "shadow", "active"]
MODULES = get_args(Module)
IDEAS = frozenset({"novelty", "repair", "oed"})
COGNITION = frozenset({"progress", "stagnation", "strategy", "context", "isolation", "visibility"})
MEMORY = frozenset(MODULES) - IDEAS - COGNITION


class ExtensionCommand(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    version: Literal[1] = 1
    module: Module
    action: str = Field(min_length=1, max_length=96)
    inputs: dict[str, Any] = Field(default_factory=dict)


class RecordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal[
        "problem",
        "hypothesis",
        "candidate",
        "receipt",
        "progress",
        "experience",
        "observation",
        "knowledge",
        "decision",
    ]
    id: str = Field(min_length=1, max_length=240)
    search_id: str | None = None


def implementation(module):
    if module in IDEAS:
        from .scientific_ideas import ideas_command, ideas_schema

        return "ideas", ideas_command, ideas_schema
    if module in COGNITION:
        from .scientific_cognition import cognition_command, cognition_schema

        return "cognition", cognition_command, cognition_schema
    if module in MEMORY:
        from .scientific_memory import memory_command, memory_schema

        return "memory", memory_command, memory_schema
    raise ValueError(f"Unknown scientific module: {module}")


def enabled(service, lane):
    modes = service.taste_config().extensions
    return [module for module in MODULES if modes.get(module) == lane]


def catalog(service, lane, module=None):
    from .research_taste import MODELS

    modules = enabled(service, lane)
    if module is not None and module not in modules:
        raise ValueError(f"Module unavailable in {lane}: {module}")
    return {
        "version": 1,
        "mode": lane,
        "modules": modules,
        "envelope": ExtensionCommand.model_json_schema(),
        "record_query": RecordRequest.model_json_schema(),
        "record_operation": "extension_record",
        "operation": "extension",
        "schema": implementation(module)[2](module) if module else None,
        "legacy_records": {name: model.__name__ for name, model in MODELS.items()},
        "identity": (
            "Existing issue_id, mechanism_id, search_id, experiment and review IDs refer to "
            "study records. Extension revisions are scoped to study, mode and module family."
        ),
    }


# Science


class SourceDatum(TasteModel):
    id: Identifier
    kind: Literal["observation", "physical_constraint"]
    quantity: Text
    value: float | str
    unit: Text
    uncertainty: str | None = Field(default=None, max_length=2400)
    conditions: dict[str, float | str | bool] = Field(default_factory=dict, max_length=32)
    source: Text
    quote: str = ""
    locator: str = "not_reported"

    @model_validator(mode="after")
    def finite(self):
        values = [self.value, *self.conditions.values()]
        if any(type(v) is float and not math.isfinite(v) for v in values):
            raise ValueError("Scientific inputs must be finite")
        return self


class ScientificInputs(TasteModel):
    records: list[SourceDatum]


class IntervalChange(TasteModel):
    parameter: Text
    unit: Text
    before: list[float] = Field(min_length=2, max_length=2)
    after: list[float] = Field(min_length=2, max_length=2)

    @model_validator(mode="after")
    def narrows(self):
        a, b = self.before
        c, d = self.after
        if (
            not all(math.isfinite(x) for x in (a, b, c, d))
            or not a <= c <= d <= b
            or (a, b) == (c, d)
        ):
            raise ValueError("Declare a strict, finite interval reduction in the same unit")
        return self


class Contribution(TasteModel):
    id: Identifier
    kind: Literal[
        "conditional_result",
        "parameter_bound",
        "counterexample",
        "mechanism_discrimination",
        "new_prediction",
    ]
    statement: Text
    scope: Text
    assumptions: list[Text] = Field(min_length=1, max_length=24)
    limitations: list[Text] = Field(min_length=1, max_length=24)
    issue_id: Identifier | None = None
    claim_id: Identifier = "root"
    experiments: list[Identifier] = Field(min_length=1, max_length=32)
    metrics: dict[str, Annotated[list[str], Field(min_length=2, max_length=2)]] = Field(
        default_factory=dict,
        description="Metric name to [declared output filename, dotted JSON path], never values",
    )
    uncertainty_change: IntervalChange | None = None
    excludes: list[Identifier] = Field(default_factory=list, max_length=24)
    next_decision: Text
    review_ref: Identifier | None = None


class KnowledgeAssessment(TasteModel):
    contribution: Identifier
    decision: Literal["supported_within_scope", "unsupported", "needs_revision"]
    rationale: Text


def _digest(value):
    from .scientific_state import digest

    return digest(value)


def source_text(service, name):
    if name == "operator_protocol":
        return service.manifest.get("operator_protocol") or ""
    from .research_helper_runtime import regular_file

    p = Path(name)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError("Scientific sources use study-relative paths")
    path = service.work / p
    if not path.resolve().is_relative_to(service.work.resolve()):
        raise ValueError("Scientific source is not a regular study file")
    with regular_file(path) as stream:
        raw = stream.read()
    from .scientific_data import decode_text, selected_data

    try:
        if raw.startswith((b"%PDF-", b"PK\x03\x04", b"\x93NUMPY")):
            raise ValueError("Use content reader")
        return decode_text(raw)[0]
    except ValueError:
        value, info = selected_data(path)
        return json.dumps(dict(data=value, decoding=info), ensure_ascii=False)


def _space(text):
    return " ".join(text.split())


def register_inputs(service, store, records):
    pool = store.setdefault("scientific_inputs", {})
    result = []
    for item in records:
        row = item if isinstance(item, SourceDatum) else SourceDatum.model_validate(item)
        document = source_text(service, row.source)
        body = row.model_dump(mode="json")
        matched = bool(row.quote.strip()) and _space(row.quote) in _space(document)
        location = document.find(row.quote) if row.quote else -1
        start = max(0, location - 1000) if location >= 0 else 0
        body.update(source_sha256=_digest(document), authority="model_extracted_source_candidate",
                    quote_literal_match=matched, semantic_status="unreviewed_model_extraction",
                    source_excerpt=document[start:start + 8000],
                    source_excerpt_offset=start,
                    verification_note="Assess value, units, conditions and attribution against the "
                    "source. A literal match does not verify correctness; retrieve more if needed.")
        old = pool.get(row.id)
        if old and (old.get("source_sha256") != body["source_sha256"] or any(
            old.get(k) != body[k] for k in SourceDatum.model_fields
        )):
            raise ValueError("A scientific input ID binds an immutable source and datum")
        pool[row.id] = body
        result.append(row.id)
    return result


def derived_helper_sources(service, names=()):
    """Handoffs and copied host records are derived context, never primary observations."""
    derived = {r["destination"] for r in service._all("helper_imports") if r.get("destination")}
    for name in names:
        if Path(name).parts[:1] == ("tool_logs",):
            # Exact historical messages are derived context, even when they quote measurements.
            # Reuse the original source or experiment receipt for observation-only helpers.
            derived.add(name)
            continue
        try:
            document = json.loads(source_text(service, name))
        except (OSError, ValueError, UnicodeError):
            continue
        if isinstance(document, dict):
            manifest = service.manifest
            host_status = (
                document.get("hypothesis") == manifest["hypothesis"]
                and document.get("deadline") == manifest["deadline"]
                and {"workflow", "experiments", "finalization", "resource_limits"}
                <= document.keys()
            )
            host_tree = (
                document.get("goal") == manifest["hypothesis"]
                and document.get("root") == "root"
                and {"nodes", "selections", "score_authority"} <= document.keys()
            )
            if host_status or host_tree:
                derived.add(name)
                continue
        rows = document if isinstance(document, list) else [document]
        if isinstance(document, dict) and {"total", "offset", "notes"} <= document.keys():
            rows = document["notes"]
        if rows and all(
            isinstance(row, dict)
            and str(row.get("id", "")).startswith("note_")
            and row.get("authority") == "worker_note"
            and row.get("kind") in {"question", "observation", "next_test", "interpretation"}
            for row in rows
        ):
            derived.add(name)
            continue
        if rows and all(
            isinstance(row, dict)
            and str(row.get("id", "")).startswith("director_")
            and row.get("decision") in {"continue", "replan", "finish"}
            and row.get("authority")
            for row in rows
        ):
            derived.add(name)
    return derived


def raw_inputs(service, store=None):
    if store is None:
        from .scientific_state import Journal

        store = Journal(service, getattr(service, "lane", "active")).snapshot("cognition")[1]
    observations, constraints = [], []
    derived = derived_helper_sources(
        service, {row["source"] for row in store.get("scientific_inputs", {}).values()}
    )
    for row in store.get("scientific_inputs", {}).values():
        if row["source"] in derived:
            continue
        try:
            if _digest(source_text(service, row["source"])) != row["source_sha256"]:
                continue
        except (OSError, ValueError, UnicodeError):
            continue
        target = observations if row["kind"] == "observation" else constraints
        target.append(
            {
                k: row.get(k)
                for k in (
                    "id",
                    "quantity",
                    "value",
                    "unit",
                    "uncertainty",
                    "conditions",
                    "source",
                    "quote",
                    "locator",
                    "source_sha256",
                    "authority",
                    "semantic_status",
                    "quote_literal_match",
                    "source_excerpt",
                    "source_excerpt_offset",
                    "verification_note",
                )
            }
        )
    return observations, constraints


def _evidence(service, spec):
    from .research_service import fingerprint, sha

    result = {}
    for eid in spec["experiments"]:
        receipt = service._read("experiments", eid)
        if receipt["status"] != "succeeded" or not receipt.get("artifacts"):
            raise ValueError("A knowledge contribution needs completed, recorded outputs")
        for name, meta in receipt["artifacts"].items():
            path = service.root / "experiments" / eid / "workspace" / name
            if path.is_symlink() or not path.is_file() or sha(path) != meta["sha256"]:
                raise ValueError("A contribution's evidence changed")
        result[eid] = fingerprint(receipt)
    if spec.get("metrics"):
        service.compare(spec["experiments"], spec["metrics"])
    return result


def register_contribution(service, store, payload):
    spec = Contribution.model_validate(payload).model_dump(mode="json")
    if spec["issue_id"] and spec["issue_id"] not in service._taste_load().get("issues", {}):
        raise ValueError("Link the contribution to an existing scientific issue")
    row = dict(spec, evidence=_evidence(service, spec), created_at=time.time())
    rows = store.setdefault("knowledge_contributions", {})
    old = rows.get(spec["id"])
    if old:
        if any(old[k] != row[k] for k in spec):
            raise ValueError("A contribution ID identifies one scoped scientific statement")
        return old
    # Equivalent prose and the same evidence cannot repeatedly reset stagnation.
    row["semantic_identity"] = _digest(
        [
            spec["kind"],
            _space(spec["statement"]).casefold(),
            _space(spec["scope"]).casefold(),
            spec["uncertainty_change"],
            sorted(spec["excludes"]),
        ]
    )
    row["status"] = "provisional"
    rows[spec["id"]] = row
    return row


def contribution_projection(service, store):
    """Recompute authority from existing independent reviews, never the Worker label."""
    accepted, provisional, invalid = {}, {}, {}
    report_requests = list(service._all("report_requests"))
    root = getattr(service, "root", None)
    if root is not None and (root / "finalization.json").is_file():
        final = json.loads((root / "finalization.json").read_text())
        if final.get("report_status") == "reviewed" and final.get("assessment"):
            report_requests.append(
                dict(final, id="final_" + final["packet_sha256"][:24], status="resolved")
            )
    for row in store.get("knowledge_contributions", {}).values():
        cid = row["id"]
        try:
            if _evidence(service, row) != row["evidence"]:
                raise ValueError("Contribution receipt changed")
        except (OSError, KeyError, ValueError) as exc:
            invalid[cid] = str(exc)
            continue
        authority = None
        for review in sorted(
            service._all("reviews"), key=lambda r: r.get("resolved_at", 0), reverse=True
        ):
            vote = next(
                (
                    v
                    for v in (review.get("verdict") or {}).get("knowledge_assessments", [])
                    if v["contribution"] == cid
                ),
                None,
            )
            bound = next(
                (r for r in review.get("knowledge_contributions", []) if r["id"] == cid), None
            )
            if not vote or not bound or review.get("status") != "resolved":
                continue
            try:
                from .research_service import fingerprint

                if (
                    bound["evidence"] != row["evidence"]
                    or bound["statement"] != row["statement"]
                    or fingerprint(service.packet(service.review_body(review)))
                    != review["packet_sha256"]
                ):
                    continue
                if vote["decision"] == "supported_within_scope":
                    authority = dict(
                        kind="scoped_claim_review",
                        review=review["id"],
                        at=review["resolved_at"],
                        rationale=vote["rationale"],
                    )
            except (OSError, KeyError, ValueError):
                authority = None
            break
        if row.get("review_ref"):
            review = service._read("reviews", row["review_ref"])
            verdict = review.get("verdict") or {}
            if (
                review.get("status") == "resolved"
                and verdict.get("decision") == "approved"
                and review.get("claim") == row["claim_id"]
                and set(row["experiments"]) <= set(review.get("experiments", []))
            ):
                from .scientific_cognition import _reviewed

                approvals, _, _ = _reviewed(
                    service,
                    {review["id"]: review},
                    {e: service._read("experiments", e) for e in row["experiments"]},
                )
                if review["id"] in approvals:
                    authority = dict(
                        kind="claim_review", review=review["id"], at=review["resolved_at"]
                    )
        for request in sorted(report_requests, key=lambda r: r.get("resolved_at", 0), reverse=True):
            assessment = request.get("assessment") or {}
            votes = [
                x for x in assessment.get("knowledge_assessments", []) if x["contribution"] == cid
            ]
            if request.get("status") != "resolved" or not votes:
                continue
            # This report's scientific packet must contain this exact contribution/evidence.
            try:
                from .research_service import sha

                packet_path = service.root / request["packet"]
                if sha(packet_path) != request["packet_sha256"]:
                    raise ValueError("Report packet changed")
                packet = json.loads(packet_path.read_text())
                bound = next(
                    (x for x in packet.get("knowledge_contributions", []) if x["id"] == cid), None
                )
                if (
                    bound is None
                    or bound.get("evidence") != row["evidence"]
                    or bound.get("statement") != row["statement"]
                ):
                    continue
                vote = votes[0]
                if (
                    vote["decision"] == "supported_within_scope"
                    and assessment["decision"] == "accepted"
                ):
                    authority = dict(
                        kind="scoped_report_review",
                        review=request["id"],
                        at=request.get("resolved_at", row["created_at"]),
                        rationale=vote["rationale"],
                    )
                else:
                    authority = None
            except (OSError, ValueError, KeyError):
                authority = None
            break
        body = dict(
            row,
            authority=authority,
            status="supported_within_scope" if authority else "provisional",
        )
        (accepted if authority else provisional)[cid] = body
    return accepted, provisional, invalid


def current_conditions(service, store=None):
    """Only measured settings and actual available capabilities; no guessed resources."""
    from .scientific_memory import Conditions

    settings = dict((store or {}).get("condition_settings", {}))
    resources = dict((store or {}).get("observed_resources", {}))
    capabilities = list((store or {}).get("observed_capabilities", []))
    pool = service.execution_pool()
    if pool:
        for name, worker in pool.get("workers", {}).items():
            config = worker.get("profile", {}).get("config", {})
            for field in ("cpus", "memory_mb"):
                if type(config.get(field)) in (int, float):
                    resources[f"{name}-{field}"] = config[field]
            resources[f"{name}-gpus"] = len(config.get("gpu_ids", []))
        capabilities.extend(pool.get("capabilities", {}))
    else:
        import os

        resources["local-cpus"] = float(os.cpu_count() or 1)
        with suppress(OSError, ValueError, AttributeError):
            resources["local-memory_mb"] = (
                os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**20
            )
    limits = service.storage_limits()
    used = service.artifact_storage()
    resources["storage_bytes"] = max(
        0, limits["max_total_bytes"] - used["used_bytes"] - used["reserved_bytes"]
    )
    return Conditions(
        settings=settings, resources=resources, capabilities=sorted(capabilities)
    ).model_dump(mode="json")


def schema():
    from .scientific_memory import Conditions

    return {
        "inputs": ScientificInputs.model_json_schema(),
        "contribution": Contribution.model_json_schema(),
        "conditions": Conditions.model_json_schema(),
    }


def command(service, lane, payload):
    from .scientific_state import transact

    action = payload.get("action")
    data = payload.get("inputs", {})
    if action not in {"inputs", "contribution", "state", "conditions"}:
        raise ValueError("Use inputs, contribution, conditions, or state")

    def apply(store):
        if action == "inputs":
            return {
                "registered": register_inputs(
                    service, store, ScientificInputs.model_validate(data).records
                )
            }
        if action == "contribution":
            return register_contribution(service, store, data)
        if action == "conditions":
            from .scientific_memory import Conditions

            observation = Conditions.model_validate(data)
            store["condition_settings"] = observation.settings
            store["observed_resources"] = observation.resources
            store["observed_capabilities"] = observation.capabilities
            return current_conditions(service, store)
        accepted, proposed, invalid = contribution_projection(service, store)
        observations, constraints = raw_inputs(service, store)
        return dict(
            observations=observations,
            constraints=constraints,
            supported=accepted,
            provisional=proposed,
            invalid=invalid,
        )

    return transact(service, lane, "cognition", "science." + action, data, apply)


# Goal decomposition and scientific scheduling contracts

AgendaUnit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


AgendaRefs = Annotated[list[Identifier], Field(max_length=64)]


class JumpConfig(TasteModel):
    enabled: bool = False
    contribution_threshold: AgendaUnit = 0.75
    success_probability_threshold: AgendaUnit = 0.8


class GoalCriterion(TasteModel):
    description: Text
    weight: Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)]
    complete_when: Text


class GoalCriterionScore(TasteModel):
    completion: AgendaUnit
    evidence_refs: AgendaRefs = Field(default_factory=list)
    finding: Text
    remaining: list[Text] = Field(default_factory=list, max_length=12)

    @model_validator(mode="after")
    def grounded(self):
        if self.completion > 0 and not self.evidence_refs:
            raise ValueError("Positive goal completion requires actual experiment evidence")
        return self


class EvidenceArgument(TasteModel):
    statement: Text
    support: AgendaUnit = Field(
        description="Evidence-strength rating, not a calibrated truth probability"
    )
    argument: Text
    evidence_refs: AgendaRefs = Field(default_factory=list)
    scope: Text
    limitations: list[Text] = Field(default_factory=list, max_length=12)

class EvidenceSupport(EvidenceArgument):
    @model_validator(mode="after")
    def observed(self):
        if self.support > 0 and not self.evidence_refs:
            raise ValueError("A positive support rating needs actual experimental evidence")
        return self


class ComparableGoalSupport(EvidenceSupport):
    comparable_value_reason: Text = Field(
        description="Why this established scientific result has "
        "value comparable to the original goal; routine engineering "
        "or a speculative option is insufficient"
    )


class ResearchSupport(TasteModel):
    main_support: EvidenceArgument
    main_refutation: EvidenceArgument
    evidence_adequacy: AgendaUnit
    comparable_goals: list[ComparableGoalSupport] = Field(default_factory=list, max_length=8)
    strongest_conclusion: Text

    @model_validator(mode="after")
    def complementary(self):
        evidence = self.main_support.evidence_refs + self.main_refutation.evidence_refs
        total = self.main_support.support + self.main_refutation.support
        if not evidence:
            self.main_support.support = self.main_refutation.support = 0.5
            self.evidence_adequacy = 0.0
        else:
            share = self.main_support.support / total if total else 0.5
            self.main_support.support = share
            self.main_refutation.support = 1.0 - share
        return self


class GoalProgressAssessment(TasteModel):
    criterion_scores: dict[Identifier, GoalCriterionScore] = Field(
        default_factory=dict, max_length=12
    )
    research_support: ResearchSupport | None = None

    @model_validator(mode="after")
    def substantive(self):
        if not self.criterion_scores and self.research_support is None:
            raise ValueError(
                "Supply goal-criterion scores or a substantive research-support assessment"
            )
        return self


class JumpForecast(TasteModel):
    goal_contribution: AgendaUnit
    success_probability: AgendaUnit = Field(
        description="Investigator estimate of obtaining an "
        "interpretable result within resources, not probability that a hypothesis is true"
    )
    criterion_refs: AgendaRefs = Field(default_factory=list)


class ParallelProofConfig(TasteModel):
    enabled: bool = False
    input_files: list[str] = Field(default_factory=list, max_length=64)
    max_experiment_bytes: int = Field(default=4 * 1024**3, gt=0)
    max_total_bytes: int = Field(default=12 * 1024**3, gt=0)

    @model_validator(mode="after")
    def resource_bounds(self):
        if self.max_experiment_bytes > self.max_total_bytes:
            raise ValueError("Proof track storage must cover one experiment")
        return self


class FreeExplorationConfig(TasteModel):
    hypothesis_scope: Annotated[dict[Identifier, Text], Field(min_length=1, max_length=32)]
    excluded: list[Text] = Field(default_factory=list, max_length=32)
    max_experiments: int = Field(default=64, ge=1, le=100000)
    max_directions: int = Field(default=128, ge=2, le=10000)
    max_decompositions: int = Field(default=8, ge=1, le=128)
    max_depth: int = Field(default=6, ge=1, le=32)
    initial_breadth: int = Field(default=1, ge=1, le=16)
    widening_constant: float = Field(default=2.0, ge=2, le=32, allow_inf_nan=False)
    widening_alpha: float = Field(default=0.5, gt=0, lt=1, allow_inf_nan=False)
    exploration_constant: float = Field(
        default=1.4142135623730951, ge=0, le=10, allow_inf_nan=False
    )
    reframe_interval: int = Field(default=6, ge=1, le=10000)
    dynamic_redecomposition: bool = True
    cross_branch_evidence: bool = True
    reward_policy: Literal["scientific_value", "bayesian_surprise"] = "scientific_value"
    goal_execution_policy: Literal["legacy", "linked"] = "legacy"
    allocation_policy: Literal["legacy", "discrimination_cycle"] = "legacy"
    pilot_max_seconds: float = Field(default=300, gt=0, allow_inf_nan=False)
    research_drive: Literal["falsification", "proof"] = "falsification"
    parallel_proof: ParallelProofConfig = Field(default_factory=ParallelProofConfig)
    goal_scoring: bool = False
    jump: JumpConfig = Field(default_factory=JumpConfig)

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
    scope_refs: Annotated[AgendaRefs, Field(min_length=1)]
    success_criteria: Annotated[list[Text], Field(min_length=1, max_length=16)]
    hypotheses: Annotated[list[Hypothesis], Field(min_length=1, max_length=16)]
    priority: AgendaUnit = 0.5


class GoalObservable(TasteModel):
    unit: Text
    definition: Text
    required_features: dict[Identifier, Text] = Field(
        default_factory=dict,
        max_length=24,
        description="Necessary geometry, physics, data or inference features chosen for this goal; "
        "a reviewed reduction may replace them. Not a solver/tool whitelist.",
    )


class Decompose(TasteModel):
    main_proposition: Text | None = None
    operation: Literal["initial", "split", "merge", "reorganize", "supplement", "reprioritize"]
    rationale: Text
    subproblems: Annotated[list[Subproblem], Field(min_length=1, max_length=128)]
    target_observables: dict[Identifier, GoalObservable] = Field(
        default_factory=dict, max_length=12
    )
    goal_criteria: dict[Identifier, GoalCriterion] = Field(default_factory=dict, max_length=12)
    lineage: dict[Identifier, AgendaRefs] = Field(default_factory=dict, max_length=128)
    reassignments: dict[Identifier, Identifier] = Field(default_factory=dict, max_length=10000)
    evidence_refs: AgendaRefs = Field(default_factory=list)


class ScientificAssessment(TasteModel):
    direction: Identifier
    evidence_refs: Annotated[AgendaRefs, Field(min_length=1)]
    explanation_contribution: AgendaUnit
    mechanism_identification: AgendaUnit
    counterexample_significance: AgendaUnit
    unresolved_questions: Annotated[list[Text], Field(max_length=32)]
    followup_potential: AgendaUnit
    rationale: Text
    posterior_samples: list[bool] = Field(default_factory=list, max_length=256)


class EvidenceTransfer(TasteModel):
    source: Identifier
    target: Identifier
    metric_map: Annotated[dict[str, str], Field(min_length=1)]
    rationale: Text


class GoalSynthesis(TasteModel):
    answered: bool
    research_support: ResearchSupport | None = None
    criterion_scores: dict[Identifier, GoalCriterionScore] = Field(
        default_factory=dict, max_length=12
    )
    answer: Text
    coverage: dict[Identifier, AgendaRefs] = Field(default_factory=dict, max_length=128)
    unresolved_questions: Annotated[list[Text], Field(max_length=32)]
    next_decomposition: Annotated[list[Text], Field(max_length=16)]

    @model_validator(mode="after")
    def grounded_answer(self):
        if self.answered and (not self.coverage or self.next_decomposition):
            raise ValueError("An answered goal needs reviewed coverage and no blocking reframe")
        if not self.answered and not self.unresolved_questions:
            raise ValueError("An unanswered goal must identify its scientific gaps")
        return self


class PrepareDecision(TasteModel):
    """Substantive mechanism/method choice; ordinary selection and controls are model-free."""

    direction: Identifier
    novelty: bool = False
