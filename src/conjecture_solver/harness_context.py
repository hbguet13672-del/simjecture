"""ACE-style trace, reflection, localized playbook edits and audience-specific projections."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .harness_progress import Empty, _taste, key
from .research_issues import Identifier, TasteModel, Text


class Trace(TasteModel):
    task: Text
    action: Text
    observed_result: Text
    sources: list[str] = Field(min_length=1, max_length=32)
    helpful: list[str] = Field(default_factory=list, max_length=32)
    harmful: list[str] = Field(default_factory=list, max_length=32)

    @model_validator(mode="after")
    def distinct(self):
        if set(self.helpful) & set(self.harmful) or len(set(self.helpful + self.harmful)) != len(
            self.helpful + self.harmful
        ):
            raise ValueError("Each cited context item receives one feedback tag")
        return self


class Reflection(TasteModel):
    trace: str
    prior_reflection: str | None = None
    diagnosis: Text
    lesson: Text
    boundary: Text
    counterevidence: list[str] = Field(default_factory=list, max_length=32)


class Embedding(TasteModel):
    encoder: Text
    values: list[Annotated[float, Field(allow_inf_nan=False)]] = Field(
        min_length=2, max_length=4096
    )

    @model_validator(mode="after")
    def nonzero(self):
        if not (0 < math.hypot(*self.values) < math.inf):
            raise ValueError("Finite nonzero embedding norm required")
        return self


class Edit(TasteModel):
    operation: Literal["add", "revise", "merge", "retire"]
    item: Identifier
    expected_revision: int = Field(ge=0)
    kind: Literal["tentative_explanation", "open_question", "decision_experience"]
    text: Text
    scope: Text
    stance: Literal["supports", "opposes", "conditional", "neutral"]
    embedding: Embedding | None = None
    merge_into: Identifier | None = None
    target_revision: int | None = Field(default=None, ge=1)
    equivalence_reason: Text | None = None

    @model_validator(mode="after")
    def consistent(self):
        if self.operation == "merge":
            if not self.merge_into or not self.target_revision or not self.equivalence_reason:
                raise ValueError(
                    "Merge requires target, target revision and equivalence adjudication"
                )
            if self.merge_into == self.item:
                raise ValueError("Cannot merge an item into itself")
        elif any(
            v is not None for v in (self.merge_into, self.target_revision, self.equivalence_reason)
        ):
            raise ValueError("Merge fields only apply to merge")
        return self


class Curation(TasteModel):
    reflection: str
    edits: list[Edit] = Field(min_length=1, max_length=16)


class Projection(TasteModel):
    audience: Literal["worker", "helper", "director", "review", "isolated"] = "worker"
    max_bytes: int = Field(default=12000, ge=1024, le=80000)
    query: Embedding | None = None


class Measurement(TasteModel):
    experiment: Identifier
    claim: Identifier = "root"
    metrics: dict[Identifier, list[str]] = Field(min_length=1, max_length=12)


CONTEXT_MODELS = {
    "context": dict(
        trace=Trace, reflect=Reflection, curate=Curation, project=Projection, status=Empty
    ),
    "isolation": dict(project=Empty, observe=Measurement, status=Empty),
    "visibility": dict(project=Projection, status=Empty),
}


def _cosine(a, b):
    if not a or not b or a["encoder"] != b["encoder"] or len(a["values"]) != len(b["values"]):
        return None
    av, bv = a["values"], b["values"]
    an, bn = math.hypot(*av), math.hypot(*bv)
    return sum((x / an) * (y / bn) for x, y in zip(av, bv, strict=True))


def _normalized(text):
    return " ".join(text.casefold().split())


def _refs(service, refs, state):
    source_sets = {}
    for ref in refs:
        collection, sep, identifier = ref.partition("/")
        if collection == "fact" and identifier in state.get("verified", {}):
            continue
        if (
            collection
            not in {"experiments", "reviews", "methods", "notebook", "director", "commitments"}
            or not sep
        ):
            raise ValueError("Expected a host record source or verified fact ID")
        if collection not in source_sets:
            source_sets[collection] = {r["id"] for r in service._all(collection)}
        if identifier not in source_sets[collection]:
            raise ValueError("Unknown host record: " + ref)


def _apply(playbook, package):
    """Local snapshot with compare-and-swap revisions; publish entire batch at the end."""
    from copy import deepcopy

    rid = package["reflection"]
    if rid not in playbook["reflections"]:
        raise ValueError("Unknown Reflector result")
    delta_id = key(package)
    if delta_id in playbook["deltas"]:
        return playbook["deltas"][delta_id]
    items = deepcopy(playbook["items"])
    aliases = dict(playbook["aliases"])
    similar = {}
    changed = []
    for edit in package["edits"]:
        iid, operation = edit["item"], edit["operation"]
        if iid in aliases:
            raise ValueError("Superseded ID; use canonical item " + aliases[iid])
        old = items.get(iid)
        if (old or {}).get("revision", 0) != edit["expected_revision"]:
            raise ValueError("Stale context item revision")
        if (operation == "add") != (old is None):
            raise ValueError("Add requires new ID; revise/retire/merge require an existing ID")
        if old and (old["kind"] != edit["kind"] or not old["active"]):
            raise ValueError("Cannot reclassify or overwrite retired items")
        group = (edit["kind"], _normalized(edit["scope"]), edit["stance"])
        peers = {
            i: r
            for i, r in items.items()
            if i != iid
            and r["active"]
            and (r["kind"], _normalized(r["scope"]), r["stance"]) == group
        }
        equivalent = next(
            (i for i, r in peers.items() if _normalized(r["text"]) == _normalized(edit["text"])),
            None,
        )

        def merge_history(target, source):
            target["reflections"] = sorted(
                set(target["reflections"]) | set(source.get("reflections", [])) | {rid}
            )
            # One trace tagging two aliases contributes at most once per sign.
            for tag in ("helpful", "harmful"):
                target[tag] = sorted(set(target[tag]) | set(source.get(tag, [])))
            target["revision"] += 1

        if operation == "add" and equivalent:
            aliases[iid] = equivalent
            merge_history(items[equivalent], {})
            changed.append(equivalent)
            continue
        if operation == "merge":
            target = peers.get(edit["merge_into"])
            if not target or target["revision"] != edit["target_revision"]:
                raise ValueError("Merge target must be current, same type, stance and scope")
            if (old["stance"], _normalized(old["scope"])) != (
                edit["stance"],
                _normalized(edit["scope"]),
            ):
                raise ValueError("Cannot merge across boundaries or polarity")
            aliases[iid] = edit["merge_into"]
            merge_history(target, old)
            changed.append(edit["merge_into"])
        if operation in {"add", "revise"}:
            # Similarity proposes neighbors. The curator explicitly checks equivalence.
            for other, row in peers.items():
                sim = _cosine(edit.get("embedding"), row.get("embedding"))
                if sim is not None and sim >= 0.88:
                    similar.setdefault(iid, []).append(dict(item=other, cosine=sim))
        row = {k: edit[k] for k in ("kind", "text", "scope", "stance", "embedding")}
        if operation in {"retire", "merge"}:
            row = {k: old[k] for k in row}
        row.update(
            active=operation not in {"retire", "merge"},
            revision=edit["expected_revision"] + 1,
            helpful=(old or {}).get("helpful", []),
            harmful=(old or {}).get("harmful", []),
            reflections=sorted(set((old or {}).get("reflections", [])) | {rid}),
        )
        items[iid] = row
        changed.append(iid)
    # Keep delta contents; disjoint edits commute and overlapping revisions conflict.
    result = dict(id=delta_id, changed=changed, semantic_neighbors=similar, package=package)
    playbook.update(items=items, aliases=aliases)
    playbook["deltas"][delta_id] = result
    return result


def _read_measurement(service, registration):
    refs = [registration["experiment"]]
    service._taste_evidence(refs, qualified=True, claim=registration["claim"])
    cells = service.compare(refs, registration["metrics"])["rows"][0]["metrics"]
    result = []
    for metric, cell in cells.items():
        value = cell.get("value")
        if (
            type(value) not in (float, int)
            or not math.isfinite(value)
            or cell.get("status") != "available"
        ):
            raise ValueError("Independent observation must be a recorded finite scalar")
        result.append(dict(metric=metric, value=value, experiment=refs[0], artifact=cell["sha256"]))
    return result


def isolated_context(service, store):
    """Positive selection only; never return free-form notebook, filenames or reviewer text."""
    state = store.get("cognitive_state", {})
    observations = {}
    for record in state.get("observations", {}).values():
        if record.get("kind") == "recorded_artifacts":
            continue
        # A helper may be dispatched long after the checkpoint. Revalidate the exact
        # recorded cell before sharing it; a modified artifact invalidates the sample.
        try:
            current = service.compare(
                [record["experiment"]], {record["metric"]: [record["output"], record["path"]]}
            )["rows"][0]["metrics"][record["metric"]]
        except (OSError, ValueError, KeyError):
            continue
        if (
            current.get("status") != "available"
            or current.get("sha256") != record["artifact"]
            or current.get("value") != record["value"]
        ):
            continue
        if re.fullmatch(r"[\w.%-]{1,80}", record["metric"]):
            obs = {k: record[k] for k in ("experiment", "metric", "value", "artifact")}
            try:
                receipt = service._read("experiments", record["experiment"])
                node = service.direction_plans().get(receipt.get("plan"), {})
                definition = node.get("measurement_definitions", {}).get(record["metric"], {})
            except (AttributeError, OSError, ValueError, KeyError):
                definition = {}
            obs.update(unit=definition.get("unit", "not_reported"),
                       definition=definition.get("definition", record["metric"]),
                       uncertainty=definition.get("uncertainty"), conditions=definition.get("conditions", {}))
            observations[key(obs)] = obs
    for registration in store.get("measurement_registrations", {}).values():
        try:
            for obs in _read_measurement(service, registration):
                observations[key(obs)] = obs
        except (OSError, KeyError, ValueError):
            continue
    from .harness_science import raw_inputs

    source_observations, source_constraints = raw_inputs(service, store)
    constraints = []
    # Operator-specified atomic physical constraints are safe to project. The full arbitrary
    # protocol can contain preferred mechanisms, prior work or implementation instructions.
    protocol = service.manifest.get("operator_protocol") or ""
    for line in protocol.splitlines():
        match = re.match(
            r"^\s*(?:[-*]\s*)?(?:physical constraint|\u7269\u7406\u7ea6\u675f)"
            r"\s*[:\uff1a]\s*(\S.*)$",
            line,
            re.I,
        )
        if match:
            constraints.append(match.group(1))
    return dict(
        goal=service.manifest["hypothesis"],
        constraints=[*constraints, *source_constraints],
        observations=[*source_observations, *observations.values()],
    )


SCHEDULE = {
    "mechanism_exploration": ("verified_fact", "open_question", "tentative_explanation"),
    "hypothesis_validation": (
        "verified_fact",
        "tentative_explanation",
        "open_question",
        "decision_experience",
    ),
    "counterexample_repair": (
        "verified_fact",
        "open_question",
        "decision_experience",
        "tentative_explanation",
    ),
    "stagnation": ("open_question", "verified_fact", "decision_experience"),
}
FULL = ("verified_fact", "open_question", "tentative_explanation", "decision_experience")


def project(service, store, modules, *, audience="worker", max_bytes=12000, query=None):
    if audience == "isolated":
        return isolated_context(service, store)
    if audience not in {"worker", "helper", "director", "review"}:
        raise ValueError("Unknown context audience")
    state = store.get("cognitive_state", {})
    phase = state.get("stage", "mechanism_exploration")
    order = (
        FULL
        if audience in {"director", "review"} or "visibility" not in modules
        else SCHEDULE[phase]
    )
    taste = _taste(service)
    entries = []

    def append(i, category, body, affinity=0.0, priority=0):
        if category in order:
            entries.append(
                (
                    (order.index(category), -priority, -affinity, i),
                    {**body, "id": i, "kind": category},
                )
            )

    for i, fact in state.get("verified", {}).items():
        append("fact/" + i, "verified_fact", fact | {"evidence_kind": fact["kind"]})
    for i, result in state.get("scoped_knowledge", {}).items():
        append("knowledge/" + i, "verified_fact", result | {"evidence_kind": "supported_within_scope"})
    for i, result in state.get("provisional_knowledge", {}).items():
        append("provisional/" + i, "tentative_explanation", result | {"authority": "unreviewed_inference"})
    for i, issue in taste.get("issues", {}).items():
        if "resolved_issue/" + i not in state.get("verified", {}):
            append(
                "issue/" + i,
                "open_question",
                dict(text=issue["question"], gap=issue["evidence_gap"]),
                priority={"P0": 3, "P1": 2, "P2": 1}[issue["priority"]],
            )
    for i, m in taste.get("mechanisms", {}).items():
        append(
            "mechanism/" + i,
            "tentative_explanation",
            dict(text=m["explanation"], scope=m["applicable_conditions"]),
        )
    for i, item in store.get("playbook", {}).get("items", {}).items():
        if item["active"]:
            score = (len(item["helpful"]) - len(item["harmful"])) / (
                2 + len(item["helpful"]) + len(item["harmful"])
            )
            score += _cosine(query, item["embedding"]) or 0.0
            append(
                i,
                item["kind"],
                {k: item[k] for k in ("text", "scope", "stance", "revision", "reflections")},
                score,
            )
    base = isolated_context(service, store)
    numeric = base.pop("observations")
    packet = dict(**base, stage=phase, audience=audience, entries=[], observations=[], omitted={})
    omitted = Counter()

    def fits(group, obj):
        packet[group].append(obj)
        if len(json.dumps(packet, ensure_ascii=False).encode()) + 160 > max_bytes:
            packet[group].pop()
            return False
        return True

    for measurement in numeric:
        if not fits("observations", measurement):
            omitted["observations"] += 1
    for _, obj in sorted(entries, key=lambda e: e[0]):
        if not fits("entries", obj):
            omitted[obj["kind"]] += 1
    packet["omitted"] = dict(omitted)
    return packet


def context_command(module, action, payload, store, service):
    model = CONTEXT_MODELS[module].get(action)
    if model is None or service is None:
        raise ValueError("Unknown context action or missing study service")
    data = model.model_validate(payload).model_dump(mode="json")
    playbook = store.setdefault(
        "playbook", dict(traces={}, reflections={}, deltas={}, items={}, aliases={})
    )
    state = store.get("cognitive_state", {})
    if action == "status":
        return dict(stage=state.get("stage", "mechanism_exploration"), **playbook)
    if action == "project":
        if module == "isolation":
            return isolated_context(service, store)
        return project(service, store, {module}, **data)
    if action == "observe":
        result = _read_measurement(service, data)
        store.setdefault("measurement_registrations", {})[key(data)] = data
        return {"observations": result}
    if action == "trace":
        _refs(service, data["sources"], state)
        trace_id = key(data)
        if trace_id not in playbook["traces"]:
            for tag in ("helpful", "harmful"):
                for iid in data[tag]:
                    if iid not in playbook["items"] or not playbook["items"][iid]["active"]:
                        raise ValueError("Trace tag requires an active context item")
            playbook["traces"][trace_id] = data
            for tag in ("helpful", "harmful"):
                for iid in data[tag]:
                    playbook["items"][iid][tag].append(trace_id)
        return {"trace": trace_id}
    if action == "reflect":
        if data["trace"] not in playbook["traces"]:
            raise ValueError("Reflection requires a stored generator trajectory")
        if (
            data["prior_reflection"] is not None
            and playbook["reflections"].get(data["prior_reflection"], {}).get("trace")
            != data["trace"]
        ):
            raise ValueError("Unknown prior reflection on the same trace")
        _refs(service, data["counterevidence"], state)
        rid = key(data)
        playbook["reflections"][rid] = data
        return {"reflection": rid}
    return _apply(playbook, data)
