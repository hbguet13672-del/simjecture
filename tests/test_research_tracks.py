"""Independent proof execution and unchanged original falsification contracts."""

import json
import time
from types import SimpleNamespace

import pytest

from conjecture_solver.research_service import ResearchService, put
from conjecture_solver.scientific_state import Journal
from conjecture_solver.study_launch import materialize_native, resume_native
from tests.test_artifact_policy_launch import request
from tests.test_goal_exploration import initialize, proposal


@pytest.fixture
def parallel(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "conjecture_solver.execution.require_execution_backend", lambda _: {"available": True}
    )
    plan = materialize_native(
        request(
            tmp_path,
            completion_policy="explore",
            instruction="A short question and paper.",
            allow_solver_development=True,
            execution_backend="process-cooperative",
            free_exploration=dict(
                hypothesis_scope={"transport": "Periodic transport"},
                goal_scoring=False,
                goal_execution_policy="legacy",
                parallel_proof=dict(enabled=True),
            ),
        )
    )
    service = ResearchService(plan.output_directory)
    (service.work / "paper.pdf").write_bytes(b"Synthetic user paper")
    (service.work / "paper.txt").write_text("Synthetic input, not a prompt directive")
    captured = []
    monkeypatch.setattr(
        service, "_spawn_proof", lambda plan: captured.append(plan) or SimpleNamespace(pid=4242)
    )
    return service, captured


def test_proof_is_native_separate_and_preserves_main_process_input_and_deadline(parallel):
    s, launches = parallel
    initialize(s)
    s.explore("propose", {"directions": [proposal("original")]})
    contract = (s.root / "research.json").read_bytes()
    revision, state = Journal(s, "active").snapshot("autonomous_exploration")
    rootstate = json.loads(json.dumps(state))
    result = s.ensure_proof_track()
    assert result["drive"] == "proof" and len(launches) == 1
    child = ResearchService(s.proof_root())
    assert (
        child.manifest["operator_protocol"]
        == s.manifest["operator_protocol"]
        == "A short question and paper."
    )
    assert child.manifest["hypothesis"] == s.manifest["hypothesis"]
    assert child.manifest["free_exploration"]["research_drive"] == "proof"
    assert not child.manifest["free_exploration"]["parallel_proof"]["enabled"]
    assert child.manifest["deadline"] == s.manifest["finalization_policy"]["compute_deadline"]
    assert child.manifest["deadline"] <= s.manifest["deadline"]
    assert (child.work / "paper.pdf").read_bytes() == (s.work / "paper.pdf").read_bytes()
    assert (child.work / "paper.txt").read_bytes() == (s.work / "paper.txt").read_bytes()
    assert (s.root / "research.json").read_bytes() == contract
    assert Journal(s, "active").snapshot("autonomous_exploration") == (revision, rootstate)
    assert not s._all("experiments") and not s._all("reviews")
    assert resume_native(s.root).request.instruction == "A short question and paper."
    # A live child must not be duplicated by a second housekeeping tick.
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(
        "conjecture_solver.mvp_launch.load_supervisor_record", lambda _: SimpleNamespace(pid=4242)
    )
    monkeypatch.setattr("conjecture_solver.mvp_launch.process_identity_matches", lambda _: True)
    try:
        s.ensure_proof_track()
        assert len(launches) == 1
    finally:
        monkeypatch.undo()


def test_real_proof_observation_is_namespaced_not_a_parent_experiment_or_verdict(parallel):
    s, _ = parallel
    s.ensure_proof_track()
    child = ResearchService(s.proof_root())
    # Run one genuine child experiment without consuming a model or fabricating
    # an independent verdict. Its isolated configuration emulates no active agenda.
    manifest = dict(child.manifest)
    manifest.pop("free_exploration")
    manifest["completion_policy"] = "repair"
    put(child.root / "research.json", manifest)
    (child.work / "calc.py").write_text(
        "from pathlib import Path\nPath('result.json').write_text('{\"value\":3}')\n"
    )
    r = child.analyze("calc.py", outputs=["result.json"], timeout=5.0)
    until = time.monotonic() + 10
    while time.monotonic() < until:
        r = child._read("experiments", r["id"])
        if r["status"] not in {"queued", "running"}:
            break
        time.sleep(0.025)
    assert r["status"] == "succeeded"
    external = s.proof_observations()
    ref = "proof_" + r["id"]
    assert set(external) == {ref}
    assert not s._all("experiments") and not s._all("reviews")
    assert not s.status()["scientific_completed"]
    assert s.parallel_proof_status()["experiments"][0]["reference"] == ref
    from conjecture_solver.scientific_exploration import _goal_score_basis

    assert _goal_score_basis(s, {"evidence": {}}, [ref])
    with pytest.raises(ValueError, match="receipt-backed"):
        _goal_score_basis(s, {"evidence": {}}, [r["id"]])
    # Source/array mutation invalidates this cross-track observation too.
    (child.root / "experiments" / r["id"] / "workspace/result.json").write_text('{"value":99}')
    assert not s.proof_observations()


def test_disabled_and_legacy_studies_do_not_dispatch_or_modify_their_original_loop(tmp_path):
    s = ResearchService.create(tmp_path / "legacy", "The original question", wall_seconds=120)
    before = (s.root / "research.json").read_bytes()
    assert s.ensure_proof_track() is None
    assert s.parallel_proof_status() is None
    assert not s.proof_root().exists()
    assert (s.root / "research.json").read_bytes() == before


def test_native_control_propagates_to_live_proof_without_touching_parent_receipts(
    parallel, monkeypatch
):
    s, _ = parallel
    s.ensure_proof_track()
    monkeypatch.setattr(
        "conjecture_solver.mvp_launch.load_supervisor_record", lambda _: SimpleNamespace(pid=4242)
    )
    monkeypatch.setattr("conjecture_solver.mvp_launch.process_identity_matches", lambda _: True)
    assert s.control_proof_track("pause")
    assert (
        json.loads((s.proof_root() / "supervisor/control.json").read_text())["command"] == "pause"
    )
    assert not s._all("experiments")
    assert s.manifest["free_exploration"]["research_drive"] == "falsification"
