"""Inspectable evaluation from receipts and independent annotations, never GPT taste scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pydantic import Field

from .scientific_contracts import Identifier, TasteModel, Text


class ExperimentEvaluation(TasteModel):
    experiment: Identifier
    evaluator: Text
    authority: str = Field(pattern=r"^independent_(human|reviewer)$")
    rationale: Text
    review_refs: list[Identifier] = Field(default_factory=list, max_length=16)
    effective_discrimination: bool | None = None
    effective_counterexample: bool | None = None
    necessary_controls_covered: bool | None = None
    invalid: bool | None = None
    redundant: bool | None = None


class CoreIssueEvaluation(TasteModel):
    issue_id: Identifier
    claim_id: Identifier = "root"
    criterion: Text
    evaluator: Text
    authority: str = Field(pattern=r"^independent_(human|reviewer)$")
    resolved: bool | None = None
    evidence_refs: list[Identifier] = Field(default_factory=list, max_length=64)
    review_refs: list[Identifier] = Field(default_factory=list, max_length=16)


def rate(numerator, denominator, unknown, source):
    return dict(
        numerator=numerator,
        denominator=denominator,
        unknown=unknown,
        value=numerator / denominator if denominator else None,
        source=source,
        unknown_policy="Unknown excluded from denominator and counted explicitly; empty rate=null",
    )


def evaluate(service, annotations=()):
    """Single-study readout. Pool numerators/denominators, not per-study percentages."""
    from .provider_usage import request_accounting
    from .research_service import fingerprint
    from .study_status import read, supervisor_directory

    experiments = service._all("experiments")
    by_id = {r["id"]: r for r in experiments}
    terminal = [r for r in experiments if r["status"] not in {"queued", "running"}]
    reviews = service._all("reviews")
    resolved = [r for r in reviews if r.get("status") == "resolved"]
    state = service._taste_load()
    core = [r for r in state["issues"].values() if r["priority"] == "P0"]
    external_core = None
    if isinstance(annotations, dict):
        if set(annotations) - {"experiments", "core_issues"}:
            raise ValueError("Annotation document supports experiments and core_issues only")
        if "core_issues" in annotations:
            external_core = [
                CoreIssueEvaluation.model_validate(r).model_dump()
                for r in annotations["core_issues"]
            ]
        annotations = annotations.get("experiments", [])
    if external_core is not None:
        if len({r["issue_id"] for r in external_core}) != len(external_core):
            raise ValueError("Duplicate independent core issue IDs")
        for row in external_core:
            service._taste_claim(row["claim_id"])
            service._taste_evidence(row["evidence_refs"])
            independent_reviews = [
                service._taste_reference("reviews", ref) for ref in row["review_refs"]
            ]
            if row["resolved"] is True and not any(
                review.get("claim") == row["claim_id"]
                and review.get("status") == "resolved"
                and review.get("verdict", {}).get("decision") == "approved"
                and row["evidence_refs"]
                and set(row["evidence_refs"]).issubset(review.get("experiments", []))
                for review in independent_reviews
            ):
                raise ValueError("Independent issue resolution needs applicable review evidence")
    annotations = [ExperimentEvaluation.model_validate(r).model_dump() for r in annotations]
    if len({r["experiment"] for r in annotations}) != len(annotations):
        raise ValueError("Provide one consolidated independent annotation per experiment")
    for row in annotations:
        if row["experiment"] not in by_id:
            raise ValueError("Independent annotation references an unknown experiment")
        for ref in row["review_refs"]:
            review = service._taste_reference("reviews", ref)
            if review["status"] != "resolved" or row["experiment"] not in review["experiments"]:
                raise ValueError("Annotation review must independently inspect this experiment")
    annotated = {r["experiment"]: r for r in annotations}

    def scientific_rate(field):
        known = [
            annotated[r["id"]][field]
            for r in terminal
            if r["id"] in annotated and annotated[r["id"]][field] is not None
        ]
        return rate(
            sum(known),
            len(known),
            len(terminal) - len(known),
            f"Independent experiment annotation: {field}; all terminal attempts eligible",
        )

    explicit = 0
    for experiment in terminal:
        plan = experiment.get("plan")
        if plan:
            note = service._taste_reference("notebook", plan)
            alternatives = note.get("alternatives", {})
            if not any(
                str(source).startswith("Scientific taste search ")
                for source in note.get("sources", [])
            ) and (
                note["created_at"] < experiment["created_at"]
                and len(alternatives) >= 2
                and (len(set(alternatives.values())) >= 2)
            ):
                explicit += 1
                continue
        for search in state["searches"].values():
            candidate = next(
                (c for c in search["candidates"] if c["candidate_id"] == search["selected"]), None
            )
            if (
                candidate is None
                or search["plan"] is None
                or search["plan"] != experiment.get("plan")
            ):
                continue
            predictions = candidate["predictions"]
            if experiment["created_at"] <= search["created_at"] or (
                experiment["binding"] != search["bindings"][search["selected"]]
            ):
                continue
            known = [p for p in predictions if p["expected"] is not None]
            # This is a structural metric, not proof of useful physical discrimination.
            if len(known) >= 2 and len({p["expected"] for p in known}) >= 2:
                explicit += 1
                break
    wall = [(r.get("execution") or {}).get("wall_seconds") for r in terminal]
    wall_known = [v for v in wall if type(v) in {int, float}]
    directory = supervisor_directory(service.root)
    usages = []
    durations = {}
    traces = sorted(directory.rglob("response.json"))
    for path in traces:
        usage = request_accounting(path)
        usages.append(dict(trace=str(path.relative_to(service.root)), usage=usage))
        for line in path.read_text(errors="replace").splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict) or event.get("type") != "provider_request":
                continue
            identifier = event.get("request_id")
            if identifier:
                duration_key = (str(path), identifier)
                seconds = event.get("seconds")
                if type(seconds) in {int, float} and 0 <= seconds < float("inf"):
                    durations[duration_key] = seconds
                else:
                    durations.setdefault(duration_key, None)
    reported = [r["usage"] for r in usages if r["usage"]]
    supervisor = read(directory / "state.json")
    counters = list(supervisor.get("usage_by_thread", {}).values()) or reported
    started = supervisor.get("started_at")
    ended = supervisor.get("finished_at")
    elapsed_source = "finished_at - started_at"
    if ended is None and supervisor.get("status") in {"completed", "cancelled", "budget_exhausted"}:
        ended = supervisor.get("updated_at")
        elapsed_source = (
            "terminal supervisor updated_at - started_at (includes shutdown bookkeeping)"
        )
    elapsed = (
        ended - started if type(ended) in {int, float} and type(started) in {int, float} else None
    )
    native_invocations = sum(
        json.loads(p.read_text()).get("scope") == "cumulative_thread"
        for p in directory.rglob("usage.json")
    )
    token_fields = (
        "input_tokens",
        "output_tokens",
        "cached_input_tokens",
        "reasoning_output_tokens",
    )
    feedback = list(state["feedback"].values())
    selected = [r for r in state["searches"].values() if r["selected"] is not None]
    # One decision is the denominator, even if its plan is executed multiple times.
    decision_feedback = {
        r["search_id"]: [f for f in feedback if f["search"] == r["search_id"]] for r in selected
    }
    evaluated_decisions = [
        [f for f in rows if f["adopted"] is not None]
        for rows in decision_feedback.values()
        if any(f["adopted"] is not None for f in rows)
    ]
    manifest = service.manifest
    return dict(
        schema_version=1,
        study_id=manifest["study_id"],
        config=service.frozen_taste_config().model_dump(),
        scope="Research-decision evaluation; never a scientific acceptance gate",
        independent_review_pass_rate=rate(
            sum(r.get("verdict", {}).get("decision") == "approved" for r in resolved),
            len(resolved),
            len(reviews) - len(resolved),
            "Original scientific review receipts; denominator=resolved claim reviews (not studies)",
        ),
        core_issue_resolution_rate=rate(
            sum(r["resolved"] is True for r in external_core)
            if external_core is not None
            else sum(r["status"] == "resolved" for r in core),
            sum(r["resolved"] is not None for r in external_core)
            if external_core is not None
            else len(core),
            sum(r["resolved"] is None for r in external_core) if external_core is not None else 0,
            "Fixed independent core issue catalog"
            if external_core is not None
            else "All recorded P0 issues including blocked; absent ledger gives an empty rate",
        ),
        explicit_competing_prediction_rate=rate(
            explicit,
            len(terminal),
            0,
            (
                "All terminal attempts; two different prospective known "
                "predictions and exact plan binding"
            ),
        ),
        effective_discrimination_rate=scientific_rate("effective_discrimination"),
        effective_counterexample_rate=scientific_rate("effective_counterexample"),
        numerical_control_coverage=scientific_rate("necessary_controls_covered"),
        invalid_experiment_rate=scientific_rate("invalid"),
        redundant_experiment_rate=scientific_rate("redundant"),
        simulation_cost=dict(
            recorded_wall_seconds=sum(wall_known),
            measured_attempts=len(wall_known),
            unknown_attempts=len(wall) - len(wall_known),
            cpu_seconds=None,
            gpu_seconds=None,
            monetary_cost=None,
            note="Sum of measured attempt wall times; not CPU/GPU hours or study elapsed time",
        ),
        gpt=dict(
            calls=sum(u["requests"] for u in reported if "requests" in u),
            unknown_call_count_traces=sum(
                not u["usage"] or "requests" not in u["usage"] for u in usages
            ),
            known_tokens={k: sum(u.get(k, 0) or 0 for u in counters) for k in token_fields},
            token_source="Deduplicated supervisor usage_by_thread; trace accounting if absent",
            native_invocations=native_invocations,
            measured_request_seconds=sum(v for v in durations.values() if v is not None),
            requests_without_duration=sum(v is None for v in durations.values()),
            native_request_seconds=None if native_invocations else 0,
            duration_note="Reported provider-request seconds; native internal durations unknown",
            unreported_native_threads=len(supervisor.get("usage_unreported_threads", {})),
            requests_without_usage=sum(u.get("requests_without_usage", 0) for u in reported),
            trace_accounting=usages,
            additional_dedicated_calls=0,
            incremental_worker_tokens=None,
            note=(
                "No new model calls; embedded Worker/Director prompt "
                "overhead requires A-D paired runs"
            ),
        ),
        study_elapsed_seconds=elapsed,
        elapsed_note=elapsed_source
        if elapsed is not None
        else "No recorded terminal duration; do not substitute the live clock",
        recommendation_adoption=rate(
            sum(any(f["adopted"] for f in rows) for rows in evaluated_decisions),
            len(evaluated_decisions),
            len(selected) - len(evaluated_decisions),
            "Selected search decisions with actual receipt feedback; unexecuted decisions unknown",
        ),
        deviations=[
            dict(
                search=f["search"],
                experiment=f["experiment"],
                reason=f["deviation_reason"]
                or state["searches"][f["search"]]["selection"]["reason"],
            )
            for f in feedback
            if f["adopted"] is False
        ],
        annotation_sha256=fingerprint(annotations),
        independent_annotations=annotations,
        independent_core_issues=external_core,
        missing_ledger_warning=not bool(core) and external_core is None,
        denominator_warning=(
            "P0 completeness is researcher-declared; compare against the frozen original task"
        ),
    )


def main(argv=None):
    from .research_service import ResearchService

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    annotations = json.loads(args.annotations.read_text()) if args.annotations else []
    body = evaluate(ResearchService(args.root), annotations)
    raw = json.dumps(body, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        if args.output.exists():
            raise ValueError("Choose a new evaluation output; preserve previous evaluations")
        args.output.write_text(raw)
    else:
        print(raw, end="")


if __name__ == "__main__":
    main()
