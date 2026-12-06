"""Researcher-authored exploration diagrams, separate from execution and claim authority."""

from __future__ import annotations

import json
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

STRUCTURES = ("auto", "macro", "brief")


def validate_structure(value):
    if value not in STRUCTURES:
        raise ValueError("Choose auto, macro or brief exploration structure")
    return value


def structure_preference(service):
    path = service.root / "exploration_preferences.json"
    saved = json.loads(path.read_text()) if path.exists() else {}
    return validate_structure(saved.get("structure", service.manifest.get(
        "exploration_structure", "auto"
    )))


def configure_structure(service, structure):
    from .research_service import put

    structure = validate_structure(structure)
    with service.lock():
        put(service.root / "exploration_preferences.json",
            dict(structure=structure, updated_at=time.time(), source="operator"))
    return dict(structure=structure)


class DiagramNode(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$")
    parent: str = "root"
    title: str = Field(min_length=1, max_length=160)
    kind: Literal["step", "subproblem"] = "step"
    summary: str = Field(default="", max_length=1600)
    experiments: list[str] = Field(default_factory=list, max_length=128)


class ExplorationDiagram(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    claim: str = "root"
    mode: Literal["macro", "brief"]
    rationale: str = Field(min_length=1, max_length=1600)
    nodes: list[DiagramNode] = Field(min_length=1, max_length=128)


def experiment_owner(identifier, experiments):
    seen = set()
    while identifier in experiments and identifier not in seen:
        seen.add(identifier)
        record = experiments[identifier]
        if record.get("commitment"):
            return record["commitment"]
        identifier = record.get("parent_experiment")
    return "root"


def exploration_map(service, nodes=None, *, mode=None, claim="root", rationale=None):
    """Read or revise an advisory map; this never schedules or reruns an experiment."""
    if claim != "root":
        service._read("commitments", claim)
    if nodes is None:
        rows = [r for r in service._all("exploration_diagrams") if r["claim"] == claim]
        return dict(structure=structure_preference(service),
                    diagram=max(rows, key=lambda r: r["revision"]) if rows else None)
    spec = ExplorationDiagram(nodes=nodes, mode=mode, claim=claim, rationale=rationale)
    ids = {n.id for n in spec.nodes}
    if "root" in ids or len(ids) != len(spec.nodes):
        raise ValueError("Diagram nodes need distinct IDs other than root")
    by_id = {n.id: n for n in spec.nodes}
    for node in spec.nodes:
        seen = {node.id}
        parent = node.parent
        while parent != "root":
            if parent not in ids or parent in seen:
                raise ValueError("Diagram parents must form a tree rooted at root")
            seen.add(parent)
            parent = by_id[parent].parent
    macro = any(n.kind == "subproblem" for n in spec.nodes)
    if (spec.mode == "macro") != macro:
        raise ValueError("Macro trees need subproblems; brief maps use research steps")
    from .research_service import fingerprint, put

    with service.lock():
        preference = structure_preference(service)
        if preference != "auto" and spec.mode != preference:
            raise ValueError(f"The operator selected {preference}; organize the map in that mode")
        experiments = {r["id"]: r for r in service._all("experiments")}
        for node in spec.nodes:
            for identifier in node.experiments:
                if identifier not in experiments:
                    raise ValueError("Diagram evidence must reference recorded experiments")
                if experiment_owner(identifier, experiments) != claim:
                    raise ValueError("Diagram evidence must belong to its target claim")
        rows = [r for r in service._all("exploration_diagrams") if r["claim"] == claim]
        previous = max(rows, key=lambda r: r["revision"]) if rows else None
        body = spec.model_dump(mode="json")
        if previous and all(previous[k] == v for k, v in body.items()):
            return previous
        body.update(revision=previous["revision"] + 1 if previous else 1,
                    previous=previous["id"] if previous else None)
        identifier = "diagram_" + fingerprint(body)[:24]
        row = dict(id=identifier, created_at=time.time(), authority="researcher_diagram", **body)
        (service.root / "exploration_diagrams").mkdir(exist_ok=True)
        put(service.root / "exploration_diagrams" / (identifier + ".json"), row)
        return row


def project_diagram(view, diagram, records, reviews):
    nodes = [view["nodes"][0]]
    for step in diagram["nodes"]:
        refs = list(dict.fromkeys(step["experiments"]))
        pending = [eid for eid in refs if records[eid]["status"] in {"queued", "running"}]
        status = "running" if pending else "succeeded" if refs and all(
            records[eid]["status"] == "succeeded" for eid in refs
        ) else "recorded" if refs else "proposed"
        nodes.append(dict(
            id="map:" + step["id"],
            parent="root" if step["parent"] == "root" else "map:" + step["parent"],
            kind=step["kind"], title=step["title"], summary=step["summary"], status=status,
            evidence_refs=refs, review_refs=[r["id"] for r in reviews if set(refs).intersection(
                r["experiments"]
            )],
            current_experiments=[dict(id=eid, status=records[eid]["status"]) for eid in pending],
            hypotheses=[], success_criteria=[],
        ))
    view.update(nodes=nodes,
                edges=[dict(source=n["parent"], target=n["id"], kind=n["kind"]) for n in nodes[1:]],
                active=None, recommended=None, ranking=[], plan=None,
                diagram=dict(id=diagram["id"], rationale=diagram["rationale"]),
                selections=[], reflections=[])


def apply_structure(view, preference, diagrams, records, reviews):
    """Prefer authored structure; keep the original macro tree when no replacement exists."""
    has_macro = any(n["kind"] == "subproblem" for n in view["nodes"])
    rows = [r for r in diagrams if r["claim"] == view["claim"]["id"]]
    selected = max(rows, key=lambda r: r["revision"]) if rows else None
    mode = preference if preference != "auto" else selected["mode"] if selected else (
        "macro" if has_macro else "brief"
    )
    matching = [r for r in rows if r["mode"] == mode]
    diagram = max(matching, key=lambda r: r["revision"]) if matching else (
        None if mode == "macro" and has_macro else selected
    )
    # Receipts may have been removed externally; omit stale maps instead of inventing evidence.
    if diagram and all(eid in records for n in diagram["nodes"] for eid in n["experiments"]):
        project_diagram(view, diagram, records, reviews)
        has_macro = diagram["mode"] == "macro"
    if mode == "brief" and has_macro:
        # Collapse to the original top-level scientific questions, retaining all their receipts.
        source = {n["id"]: n for n in view["nodes"]}
        groups = [n for n in view["nodes"] if n["parent"] == "root"]
        for group in groups:
            refs = set(group.get("evidence_refs", []))
            for node in source.values():
                parent, seen = node.get("parent"), set()
                while parent in source and parent not in seen:
                    if parent == group["id"]:
                        refs.update(node.get("evidence_refs", []))
                        break
                    seen.add(parent)
                    parent = source[parent].get("parent")
            group.update(
                kind="step", evidence_refs=sorted(refs),
                review_refs=[r["id"] for r in reviews if refs.intersection(r["experiments"])],
                current_experiments=[dict(id=eid, status=records[eid]["status"])
                                     for eid in refs if eid in records and
                                     records[eid]["status"] in {"queued", "running"}],
                observations=[], reviews=[],
            )
        view.update(nodes=[view["nodes"][0], *groups],
                    edges=[dict(source="root", target=n["id"], kind="step") for n in groups],
                    active=None, recommended=None, ranking=[], selections=[], reflections=[])
        has_macro = False
    view["structure"] = dict(preference=preference, mode=mode,
                             pending=mode == "macro" and not has_macro)


def worker_guidance(service):
    preference = structure_preference(service)
    return (
        f"\nExploration structure preference: {preference}. "
        "In auto mode decide the structure yourself from the scientific task, not a fixed time "
        "or experiment-count threshold. For sustained research with distinct subquestions, "
        "retain the original X-pinch-style macro tree: subproblems, research branches and linked "
        "evidence. For a simple investigation without macro decomposition, write a brief "
        "exploration map with a few meaningful research steps. Group related runs and analyses "
        "under the same step; name the question or scientific action in the question's language. "
        "Respect an explicit macro/brief operator choice. Read lab.exploration_map(claim='root') "
        "for the current preference and map. Write/revise lab.exploration_map(mode='brief' or "
        "'macro', claim='root', rationale='why this structure fits', nodes=[{'id':'comparison', "
        "'parent':'root', 'kind':'step', 'title':'Compare the two controlled cases', "
        "'experiments':['exp_ID'], 'summary':'bounded interpretation'}]). Macro maps also use "
        "kind='subproblem' parents; keep original macro exploration records when already present. "
        "Each map belongs to one claim; use that commitment ID for a repaired claim. Update the "
        "map as the work changes and before delivery. Planned steps may have no experiments. "
        "This is a lightweight record, never a prerequisite for running a calculation; do not "
        "rerun work to repair diagram bookkeeping. Native tools expose record_exploration_map.\n"
    )
