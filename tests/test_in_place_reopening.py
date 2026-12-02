import time

import pytest

from conjecture_solver.research_budget import reopen_budget
from conjecture_solver.research_service import ResearchService, put, sha
from conjecture_solver.scientific_exploration import FAMILY
from conjecture_solver.scientific_state import Journal


def ended(tmp_path):
    service = ResearchService.create(tmp_path / "study", "Original physical question",
                                     wall_seconds=300, report_reserve_seconds=60)
    manifest = service.manifest
    manifest["deadline"] = time.time() - 100
    put(service.root / "research.json", manifest)
    (service.root / "supervisor").mkdir()
    put(service.root / "supervisor/state.json", dict(
        campaign=str(service.root), status="completed", round=17, run_id="original-run",
        deadline=manifest["deadline"], usage_input_tokens=123,
    ))
    put(service.root / "campaign_closeout.json", dict(status="closed", report="old-report"))
    put(service.root / "finalization.json", dict(phase="finished", report_status="reviewed"))
    return service


def test_reopening_preserves_tree_receipts_identity_and_archives_delivery(tmp_path):
    service = ended(tmp_path)
    manifest = service.manifest
    receipt = service.root / "experiments/exp_prior.json"
    put(receipt, dict(id="exp_prior", status="succeeded", scientific_status="unreviewed"))
    receipt_hash = sha(receipt)
    journal = Journal(service, "active")
    tree = dict(directions={"old": {"status": "closed"}}, evidence={"exp_prior": {"x": 3}},
                handoff={"summary": "Earlier bounded report"}, handoff_source="compute_cutoff",
                handoff_request={"id": "old-handoff", "status": "accepted"})
    journal.save(FAMILY, 1, tree, {}, {})
    arguments = dict(hours=6, key="explicit-user-continuation",
                     reason="Continue the original study in place")
    before = time.time()
    event = reopen_budget(service.root, **arguments)
    assert before + 21600 <= event["new_deadline"] <= time.time() + 21600
    assert reopen_budget(service.root, **arguments) == event
    assert sha(receipt) == receipt_hash
    current = service.manifest
    assert current["study_id"] == manifest["study_id"]
    assert current["created_at"] == manifest["created_at"]
    assert current["hypothesis"] == manifest["hypothesis"]
    assert current["finalization_policy"]["deadline"] == event["new_deadline"]
    assert current["finalization_policy"]["compute_deadline"] == event["new_deadline"] - 60
    import json

    state = json.loads((service.root / "supervisor/state.json").read_text())
    assert (state["status"], state["round"], state["run_id"], state["usage_input_tokens"]) == (
        "paused", 17, "original-run", 123,
    )
    revision, reopened = journal.snapshot(FAMILY)
    assert revision == 2 and reopened["handoff"] is None
    assert reopened["directions"] == tree["directions"]
    assert reopened["evidence"] == tree["evidence"]
    assert reopened["previous_handoffs"][0]["handoff"] == tree["handoff"]
    for name in ("campaign_closeout.json", "finalization.json"):
        assert not (service.root / name).exists()
        record = event["archive"][name]
        assert sha(service.root / record["path"]) == record["sha256"]
    with pytest.raises(ValueError, match="different reopening"):
        reopen_budget(service.root, **(arguments | {"hours": 5}))


def test_reopening_rejects_live_process_and_active_receipts(tmp_path, monkeypatch):
    import conjecture_solver.mvp_launch as launch

    service = ended(tmp_path)
    arguments = dict(hours=6, key="reopen", reason="Explicit user requested continuation")
    monkeypatch.setattr(launch, "load_supervisor_record", lambda _: object())
    monkeypatch.setattr(launch, "process_identity_matches", lambda _: True)
    with pytest.raises(ValueError, match="running"):
        reopen_budget(service.root, **arguments)
    monkeypatch.setattr(launch, "load_supervisor_record", lambda _: None)
    put(service.root / "experiments/exp_live.json", dict(id="exp_live", status="running"))
    with pytest.raises(ValueError, match="active experiments"):
        reopen_budget(service.root, **arguments)
    assert not service.manifest.get("budget_extensions")


def test_original_native_launch_can_resume_after_explicit_reopening(tmp_path, monkeypatch):
    import conjecture_solver.execution as execution
    from conjecture_solver.study_launch import materialize_native, resume_native
    from tests.test_initial_study_budgets import request

    monkeypatch.setattr(execution, "require_execution_backend", lambda _: {"available": True})
    plan = materialize_native(request(tmp_path))
    service = ResearchService(plan.output_directory)
    (service.root / "supervisor").mkdir()
    put(service.root / "supervisor/state.json", dict(status="completed"))
    with pytest.raises(ValueError, match="terminal"):
        resume_native(service.root)
    reopen_budget(service.root, hours=6, key="in-place", reason="Resume this same investigation")
    resumed = resume_native(service.root)
    assert resumed.output_directory == plan.output_directory
    assert resumed.request == plan.request
