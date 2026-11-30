"""Source-grounded inputs and scoped knowledge, shared by the scientific modules.

An observed value, a proposed inference, and an independently reviewed inference
have different identities. None of them changes the original claim's verdict.
"""

from __future__ import annotations

import json
import math
import time
from contextlib import suppress
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .research_issues import Identifier, TasteModel, Text


class SourceDatum(TasteModel):
    id: Identifier
    kind: Literal["observation", "physical_constraint"]
    quantity: Text
    value: float | str
    unit: Text
    uncertainty: str | None = Field(default=None, max_length=2400)
    conditions: dict[str, float | str | bool] = Field(default_factory=dict, max_length=32)
    source: Text
    quote: str = Field(min_length=1, max_length=6000)
    locator: Text

    @model_validator(mode="after")
    def finite(self):
        values = [self.value, *self.conditions.values()]
        if any(type(v) is float and not math.isfinite(v) for v in values):
            raise ValueError("Scientific inputs must be finite")
        return self


class ScientificInputs(TasteModel):
    records: list[SourceDatum] = Field(max_length=256)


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
        default_factory=dict, max_length=12,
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
    from .research_harness import digest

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
        return stream.read().decode("utf-8")


def _space(text):
    return " ".join(text.split())


def register_inputs(service, store, records):
    pool = store.setdefault("scientific_inputs", {})
    result = []
    for item in records:
        row = item if isinstance(item, SourceDatum) else SourceDatum.model_validate(item)
        document = source_text(service, row.source)
        if _space(row.quote) not in _space(document):
            raise ValueError("Observation or constraint must quote the actual source text")
        body = row.model_dump(mode="json")
        body.update(source_sha256=_digest(document), authority="source_attributed_input")
        old = pool.get(row.id)
        if old and old != body:
            raise ValueError("A scientific input ID binds an immutable source and datum")
        pool[row.id] = body
        result.append(row.id)
    return result


def derived_helper_sources(service, names=()):
    """Handoffs and copied host decisions are derived context, never primary observations."""
    derived = {r["destination"] for r in service._all("helper_imports") if r.get("destination")}
    for name in names:
        if Path(name).suffix.lower() != ".json":
            continue
        try:
            path = service.work / name
            if path.stat().st_size > 262144:
                continue
            document = json.loads(source_text(service, name))
        except (OSError, ValueError, UnicodeError):
            continue
        rows = document if isinstance(document, list) else [document]
        if rows and all(
            isinstance(row, dict) and str(row.get("id", "")).startswith("director_")
            and row.get("decision") in {"continue", "replan", "finish"}
            and row.get("authority")
            for row in rows
        ):
            derived.add(name)
    return derived


def raw_inputs(service, store=None):
    if store is None:
        from .research_harness import Journal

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
                k: row[k]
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
                from .harness_progress import _reviewed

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
    from .harness_memory import Conditions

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
    from .harness_memory import Conditions

    return {
        "inputs": ScientificInputs.model_json_schema(),
        "contribution": Contribution.model_json_schema(),
        "conditions": Conditions.model_json_schema(),
    }


def command(service, lane, payload):
    from .research_harness import transact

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
            from .harness_memory import Conditions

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
