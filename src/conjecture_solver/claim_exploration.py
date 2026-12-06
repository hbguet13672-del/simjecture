"""Claim-owned exploration views derived from existing plans and immutable receipts."""

from __future__ import annotations

from copy import deepcopy

from .research_diagrams import apply_structure, structure_preference

EXPERIMENT_TITLES = {
    "baseline": "Baseline experiment",
    "diagnostic": "Data analysis",
    "debug": "Debugging test",
    "comparison": "Comparison experiment",
    "validation": "Validation test",
    "timing": "Timing test",
    "parity": "Parity check",
    "experiment": "Numerical experiment",
}


def _experiment_name(record, plans, number, claim_id):
    """Use recorded intent, never a filename, retry key or inferred conclusion."""
    if title := record.get("title"):
        return dict(title=title, title_source="record")
    plan = plans.get(record.get("plan"), {})
    if plan.get("kind") == "next_test" and (plan.get("claim") or "root") == claim_id:
        question = plan["statement"]
        title = question.strip().splitlines()[0]
        if len(title) > 120:
            title = title[:117].rsplit(" ", 1)[0] if " " in title[:117] else title[:117]
            title += "…"
        return dict(title=title, title_source="plan", question=question)
    kind = record.get("purpose") or "experiment"
    return dict(title=f"{EXPERIMENT_TITLES.get(kind, EXPERIMENT_TITLES['experiment'])} {number}",
                title_source="fallback")


def claim_explorations(service, tree=None):
    claims = {"root": dict(id="root", statement=service.manifest["hypothesis"], parent=None)}
    claims.update(
        {
            c["id"]: dict(id=c["id"], statement=c["statement"], parent=c.get("parent", "root"))
            for c in service._all("commitments")
        }
    )
    experiments = {r["id"]: r for r in service._all("experiments")}
    numbers = {
        record["id"]: number
        for number, record in enumerate(
            sorted(experiments.values(), key=lambda r: (r.get("created_at", 0), r["id"])), 1
        )
    }
    plans = {r["id"]: r for r in service._all("notebook")}
    diagrams = service._all("exploration_diagrams")
    preference = structure_preference(service)
    reviews = service._all("reviews")
    all_review_ids = {r["id"] for r in reviews}
    source = tree or {}
    source_nodes = {n["id"]: n for n in source.get("nodes", [])}
    owners = {}

    def owner(identifier, seen=None):
        if identifier in owners:
            return owners[identifier]
        seen = set() if seen is None else seen
        record = experiments[identifier]
        parent = record.get("parent_experiment")
        claim = record.get("commitment")
        if claim is None and parent in experiments and parent not in seen:
            claim = owner(parent, seen | {identifier})
        owners[identifier] = claim or "root"
        return owners[identifier]

    for identifier in experiments:
        owner(identifier)
    result = {}
    for claim_id, claim in claims.items():
        records = {eid: r for eid, r in experiments.items() if owners[eid] == claim_id}
        claim_reviews = [r for r in reviews if r.get("claim") == claim_id]
        review_ids = {r["id"] for r in claim_reviews}
        directions = {
            n["id"]
            for n in source_nodes.values()
            if n.get("kind") == "direction" and (n.get("claim_id") or "root") == claim_id
        } | {r["research_direction"] for r in records.values() if r.get("research_direction")}
        included = set(directions)
        for direction in directions:
            parent = source_nodes.get(direction, {}).get("parent")
            seen = {direction}
            while parent and parent != "root" and parent in source_nodes and parent not in seen:
                seen.add(parent)
                # Macro grouping is context; another claim's experimental branch is not.
                if source_nodes[parent].get("kind") == "subproblem":
                    included.add(parent)
                parent = source_nodes[parent].get("parent")
        if claim_id == "root":
            included.update(n["id"] for n in source_nodes.values() if n.get("kind") == "subproblem")
        pending = [eid for eid, r in records.items() if r["status"] in {"queued", "running"}]
        terminal = [eid for eid, r in records.items() if r["status"] not in {"queued", "running"}]
        view = deepcopy(source)
        root = dict(
            id="root",
            parent=None,
            kind="root",
            title=claim["statement"],
            status="root",
            claim_id=claim_id,
            evidence_refs=terminal,
            review_refs=sorted(review_ids),
            current_experiments=[dict(id=eid, status=records[eid]["status"]) for eid in pending],
        )
        nodes = [root]
        for identifier in sorted(included):
            if identifier not in source_nodes:
                continue
            node = deepcopy(source_nodes[identifier])
            node["parent"] = node.get("parent") if node.get("parent") in included else "root"
            node["claim_id"] = claim_id
            node["evidence_refs"] = [eid for eid in node.get("evidence_refs", []) if eid in records]
            node["review_refs"] = [rid for rid in node.get("review_refs", []) if rid in review_ids]
            node["observations"] = [
                r for r in node.get("observations", []) if r.get("experiment") in records
            ]
            node["reviews"] = [r for r in node.get("reviews", []) if r.get("review") in review_ids]
            node["current_experiments"] = [
                r for r in node.get("current_experiments", []) if r["id"] in records
            ]
            node["basis_refs"] = [
                ref for ref in node.get("basis_refs", []) if ref in records or ref in review_ids
            ]
            nodes.append(node)
        represented = {eid for node in nodes[1:] for eid in node.get("evidence_refs", [])}
        represented.update(
            r["experiment"] for node in nodes[1:] for r in node.get("observations", [])
        )
        standalone = {
            eid
            for eid, r in records.items()
            if r.get("research_direction") not in included and eid not in represented
        }
        for eid, record in sorted(records.items(), key=lambda pair: numbers[pair[0]]):
            if eid not in standalone:
                continue
            nodes.append(
                dict(
                    id="experiment:" + eid,
                    parent="experiment:" + record["parent_experiment"]
                    if record.get("parent_experiment") in standalone
                    else "root",
                    kind="experiment",
                    claim_id=claim_id,
                    **_experiment_name(record, plans, numbers[eid], claim_id),
                    experiment_number=numbers[eid],
                    purpose=record.get("purpose")
                    if record.get("purpose") in EXPERIMENT_TITLES else "experiment",
                    program=dict(source=(record.get("binding") or {}).get("source"),
                                 args=(record.get("binding") or {}).get("args", []),
                                 key=record.get("key")),
                    status=record["status"],
                    evidence_refs=[eid],
                    review_refs=[r["id"] for r in claim_reviews if eid in r["experiments"]],
                    current_experiments=[dict(id=eid, status=record["status"])]
                    if eid in pending
                    else [],
                    observations=[
                        dict(
                            experiment=eid,
                            status=record["status"],
                            stage=record.get("stage", "evidence"),
                            outputs=list(record.get("artifacts", {})),
                        )
                    ],
                )
            )
        current_reviews = sorted(
            (
                r
                for r in claim_reviews
                if r.get("verdict", {}).get("decision") == "approved" and not r.get("superseded_by")
            ),
            key=lambda r: r.get("resolved_at", 0),
        )
        view.update(
            schema_version=1,
            root="root",
            claim=claim,
            goal=claim["statement"],
            nodes=nodes,
            edges=[dict(source=n["parent"], target=n["id"], kind=n["kind"]) for n in nodes[1:]],
            constraints=source.get(
                "constraints", {"operator_protocol": service.manifest.get("operator_protocol")}
            ),
            pending_experiments=pending,
            phase=source.get("phase", "await_experiment" if pending else "investigate")
            if claim_id == "root"
            else "await_experiment"
            if pending
            else "reflect_or_deliver"
            if claim_reviews
            else "investigate",
            active=source.get("active") if source.get("active") in included else None,
            recommended=source.get("recommended")
            if source.get("recommended") in included
            else None,
            disposition=current_reviews[-1]["verdict"]["disposition"]
            if current_reviews
            else "unresolved",
        )
        for field in ("selections", "reflections", "ranking", "review_feedback"):
            view[field] = [
                r
                for r in source.get(field, [])
                if (
                    r.get("review") in review_ids
                    if field == "review_feedback"
                    else r.get("direction") in directions
                )
            ]
        view["events"] = [
            e
            for e in source.get("events", [])
            if (e.get("record_id") in records or e.get("record_id") in review_ids)
            or (
                e.get("record_id") not in experiments
                and e.get("record_id") not in all_review_ids
                and (
                    e.get("node_id") in included
                    or (e.get("node_id") == "root" and claim_id == "root")
                )
            )
        ]
        view["interventions"] = [
            r
            for r in source.get("interventions", [])
            if r.get("direction") in included
            or (r.get("direction") == "root" and claim_id == "root")
        ]
        view["pending_interventions"] = [
            r["id"] for r in view["interventions"] if not r.get("response")
        ]
        view["director_review_needed"] = [
            n for n in source.get("director_review_needed", []) if n in included
        ]
        if source.get("active") not in included:
            view["plan"] = None
        if claim_id != "root":
            for field in (
                "delivery",
                "handoff_request",
                "handoff_review_history",
                "free_exploration",
                "handoff_requirements",
                "decision_reason",
                "allocation",
            ):
                view.pop(field, None)
        elif view.get("delivery"):
            view["delivery"]["results"] = [
                r
                for r in view["delivery"].get("results", [])
                if r.get("experiment") in records or r.get("review") in review_ids
            ]
        free = view.get("free_exploration")
        if free:
            if free.get("jump"):
                free["jump"]["experiments"] = [
                    r for r in free["jump"]["experiments"] if r["experiment"] in records
                ]
            free["cross_branch_inferences"] = [
                r for r in free.get("cross_branch_inferences", []) if r.get("experiment") in records
            ]
        apply_structure(view, preference, diagrams, records, claim_reviews)
        result[claim_id] = view
    return result
