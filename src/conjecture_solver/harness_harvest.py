"""Deterministic evidence/condition hooks. No model calls or evaluation launches."""

from __future__ import annotations

from .research_harness import Journal, SourceView, transact


def sync_scoped_issues(service, state):
    cognition = Journal(service, "active").snapshot("cognition")[1]
    from .harness_science import contribution_projection

    accepted, _, _ = contribution_projection(service, cognition)
    changes = []
    for issue in state.get("issues", {}).values():
        before = issue.get("knowledge_refs", [])
        refs = sorted(i for i, r in accepted.items() if r.get("issue_id") == issue["issue_id"])
        if refs == before:
            continue
        issue["knowledge_refs"] = refs
        # This is partial evidence, not satisfaction of the original resolution criteria.
        if refs and issue["status"] == "open":
            issue["status"] = "partial"
        if not refs and before and issue["status"] == "partial":
            issue["status"] = "open"
        changes.append("knowledge/" + issue["issue_id"])
    return changes


def memory_checkpoint(service, lane="active"):
    modes = service.frozen_taste_config().extensions
    modules = {m for m, value in modes.items() if value == lane}
    if not modules.intersection({"experience", "reactivation", "value_feedback"}):
        return {}
    from .harness_memory import apply_feedback, reactivate, refresh_verdicts
    from .harness_science import current_conditions

    source = SourceView(service, lane)
    cognition = Journal(service, lane).snapshot("cognition")[1]
    current = current_conditions(source, cognition)

    def update(store):
        if "experience" in modules:
            refresh_verdicts(store, source)
        previous = store.get("observed_conditions")
        newly_eligible = []
        if "reactivation" in modules and previous is not None and previous != current:
            newly_eligible = reactivate(store, previous, current)
        store["observed_conditions"] = current
        applied = []
        if "value_feedback" in modules:
            for rid in store.get("owner_evaluations", {}):
                if rid not in store.get("applied_reports", {}):
                    applied.append(apply_feedback(store, rid))
        return dict(reactivated=newly_eligible, feedback=applied)

    return transact(service, lane, "memory", "memory.host_checkpoint", {}, update)["data"]
