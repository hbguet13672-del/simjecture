"""Exercise host cancellation, nested driver timeouts and long-job reviews."""

import json
import os
import time

import pytest

from conjecture_solver.research_service import ResearchService, put, sha
from conjecture_solver.simulation_policy import (
    SimulationPolicy,
    enable_health_review,
    review_state,
    save_assessment,
    validate_stop,
)


def service(tmp_path, **kwargs):
    value = ResearchService.create(
        tmp_path / "study",
        "Resolve the complete numerical trajectory",
        execution_backend="process-cooperative",
        wall_seconds=7200,
        **kwargs,
    )
    enable_health_review(value)
    return value


def active(value, *, elapsed=10):
    record = dict(
        id="exp_simulation",
        status="running",
        created_at=time.time() - elapsed,
        started_at=time.time() - elapsed,
        outputs=[],
        simulation_policy=SimulationPolicy().model_dump(),
    )
    put(value.root / "experiments" / (record["id"] + ".json"), record)
    return record


def assessment(identifier, decision="stop"):
    return dict(
        experiment=identifier,
        decision=decision,
        health="normal",
        necessity="necessary" if decision == "continue" else "unnecessary",
        rationale="Native progress and the prospective comparison justify this decision.",
        evidence_refs=["native progress log and original comparison plan"],
    )


def test_short_requested_timeout_becomes_an_estimate_bounded_by_campaign(tmp_path, monkeypatch):
    value = service(tmp_path, report_reserve_seconds=300)
    monkeypatch.setattr(value, "_spawn_experiment", lambda record: None)
    source = value.work / "driver.py"
    source.write_text("print('simulation')\n")
    receipt = value.run("driver.py", outputs=["result.json"], timeout=250, stage="exploration")
    assert receipt["requested_timeout"] == 250
    assert 6800 < receipt["timeout"] <= 6900
    cutoff = value.manifest["finalization_policy"]["compute_deadline"]
    assert receipt["execution_deadline"] == cutoff
    assert receipt["simulation_policy"]["review_after_seconds"] == 7200


@pytest.mark.parametrize("elapsed", [0, 250, 3599, 3600, 7199])
def test_automated_stop_cannot_interrupt_first_two_hours(tmp_path, elapsed):
    value = service(tmp_path)
    record = active(value, elapsed=elapsed)
    with pytest.raises(ValueError, match="protected"):
        value.cancel(
            record["id"],
            reason="A faster configuration might be available",
            assessment=assessment(record["id"]),
        )
    assert not value._read("experiments", record["id"]).get("cancel_requested")


def test_exact_two_hours_requests_review_and_does_not_imply_stop():
    record = dict(id="exp_clock", status="running", started_at=100)
    manifest = dict(simulation_policy=SimulationPolicy().model_dump())
    assert review_state(record, manifest, now=7299.9)["protected"]
    state = review_state(record, manifest, now=7300)
    assert not state["protected"] and state["review_due"]
    assert "cancel_requested" not in record


def test_long_job_requires_explicit_necessity_assessment_to_stop(tmp_path):
    value = service(tmp_path)
    record = active(value, elapsed=7300)
    with pytest.raises(ValueError, match="necessity assessment"):
        value.cancel(record["id"], reason="Choose a different experiment")
    wrong = assessment("exp_different")
    with pytest.raises(ValueError, match="this experiment"):
        validate_stop(record, value.manifest, wrong)
    result = value.cancel(
        record["id"],
        reason="Native diagnostics show the comparison is already redundant",
        assessment=assessment(record["id"]),
    )
    assert result["cancel_requested"]


def test_continue_after_two_hours_records_reason_and_next_review_without_stopping(tmp_path):
    value = service(tmp_path)
    record = active(value, elapsed=7300)
    result = save_assessment(
        value, assessment(record["id"], "continue"), director_decision="director_live"
    )
    stored = value._read("experiments", record["id"])
    assert stored["status"] == "running" and not stored.get("cancel_requested")
    assert result["necessity"] == "necessary"
    assert not review_state(stored, value.manifest)["review_due"]
    assert review_state(stored, value.manifest, now=result["next_review_at"] + 1)["review_due"]


def test_explicit_operator_can_stop_during_protected_hour(tmp_path):
    value = service(tmp_path)
    record = active(value)
    assert value.cancel(
        record["id"], reason="Operator explicitly requested cancellation", operator=True
    )["cancel_requested"]


def test_director_cannot_omit_long_job_review_or_stop_early(tmp_path):
    from tests.test_research_director import supervisor

    director = supervisor(tmp_path)
    value = director.service
    enable_health_review(value)
    record = active(value, elapsed=7300)
    packet = dict(
        active_experiments=[
            dict(id=record["id"], simulation_review=review_state(record, value.manifest))
        ]
    )
    verdict = dict(stop_experiments=[], simulation_assessments=[])
    with pytest.raises(ValueError, match="every simulation"):
        director.validate_simulation_assessments(packet, verdict)
    verdict["simulation_assessments"] = [assessment(record["id"], "continue")]
    assert record["id"] in director.validate_simulation_assessments(packet, verdict)
    record = active(value, elapsed=100)
    packet["active_experiments"][0]["simulation_review"] = review_state(record, value.manifest)
    verdict.update(
        stop_experiments=[record["id"]], simulation_assessments=[assessment(record["id"])]
    )
    with pytest.raises(ValueError, match="protected"):
        director.validate_simulation_assessments(packet, verdict)


def test_legacy_one_hour_receipt_keeps_its_recorded_policy():
    manifest = dict(simulation_policy=SimulationPolicy().model_dump())
    record = dict(
        id="exp_legacy",
        status="running",
        started_at=100,
        simulation_policy=SimulationPolicy(review_after_seconds=3600).model_dump(),
    )
    state = review_state(record, manifest, now=3700)
    assert state["review_due"] and not state["protected"]
    assert state["policy"]["review_after_seconds"] == 3600


def test_real_nested_python_driver_ignores_local_kill_timers_and_preserves_inputs(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("Cooperative execution refuses root")
    pytest.importorskip("psutil")
    value = service(tmp_path)
    source = value.work / "driver.py"
    source.write_text(
        "import subprocess,sys,json\nfrom pathlib import Path\n"
        "for name in ['run','call','check_call','check_output']:\n"
        " getattr(subprocess,name)([sys.executable,'-c',"
        "'import time; time.sleep(0.06)'],timeout=0.001)\n"
        'nested="import subprocess,sys; subprocess.run([sys.executable,'
        "'-c','import time; time.sleep(0.06)'],timeout=0.001,check=True)\"\n"
        "subprocess.run([sys.executable,'-c',nested],timeout=0.001,check=True)\n"
        "Path('result.json').write_text(json.dumps({'completed':True}))\n"
    )
    checksum = sha(source)
    receipt = value.run("driver.py", outputs=["result.json"], timeout=0.01, stage="exploration")
    end = time.monotonic() + 15
    while receipt["status"] in {"queued", "running"} and time.monotonic() < end:
        time.sleep(0.1)
        receipt = value._read("experiments", receipt["id"])
    assert receipt["status"] == "succeeded", receipt
    workspace = value.root / "experiments" / receipt["id"] / "workspace"
    assert json.loads((workspace / "result.json").read_text())["completed"]
    assert sha(source) == checksum == sha(workspace / "driver.py")
    assert not receipt["input_mutations"]
    assert not receipt["execution"]["timed_out"]
    assert receipt["execution"]["driver_timeout_policy_sha256"]


def test_real_campaign_deadline_still_harvests_partial_outputs(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("Cooperative execution refuses root")
    pytest.importorskip("psutil")
    from conjecture_solver.experiment_executor import execute_frozen

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "driver.py"
    source.write_text(
        "from pathlib import Path\nimport time\n"
        "Path('progress.json').write_text('123')\ntime.sleep(60)\n"
    )
    binding = dict(
        source="driver.py",
        inputs={"driver.py": sha(source)},
        args=[],
        capability=None,
        runtime_sha256=None,
    )
    result = execute_frozen(
        workspace,
        binding,
        ["result.json"],
        timeout=2,
        execution_backend="process-cooperative",
        simulation_policy=SimulationPolicy().model_dump(),
    )
    assert result["execution"]["timed_out"]
    assert result["status"] == "failed" and result["missing_outputs"] == ["result.json"]
    assert (workspace / "progress.json").read_text() == "123"


def test_executor_adopts_live_policy_for_legacy_shaped_request(tmp_path, monkeypatch):
    if os.geteuid() == 0:
        pytest.skip("Cooperative execution refuses root")
    pytest.importorskip("psutil")
    value = service(tmp_path)
    source = value.work / "driver.py"
    source.write_text(
        "import subprocess,sys\nfrom pathlib import Path\n"
        "subprocess.run([sys.executable,'-c','import time; time.sleep(0.08)'],"
        "timeout=0.001,check=True)\nPath('result.json').write_text('{}')\n"
    )
    monkeypatch.setattr(value, "_spawn_experiment", lambda record: None)
    receipt = value.run("driver.py", outputs=["result.json"], timeout=0.01, stage="exploration")
    receipt.pop("simulation_policy")
    receipt.pop("requested_timeout")
    receipt["timeout"] = 0.01
    launcher = ResearchService(value.root)
    with launcher.lock():
        put(value.root / "experiments" / (receipt["id"] + ".json"), receipt)
        launcher._spawn_experiment(receipt)
        put(value.root / "experiments" / (receipt["id"] + ".json"), receipt)
    end = time.monotonic() + 15
    while receipt["status"] in {"queued", "running"} and time.monotonic() < end:
        time.sleep(0.1)
        receipt = value._read("experiments", receipt["id"])
    assert receipt["status"] == "succeeded", receipt
    assert receipt["requested_timeout"] == 0.01
    assert receipt["simulation_policy"]["mode"] == "health_review"
    assert not receipt["execution"]["timed_out"]


def test_legacy_remote_worker_cannot_silently_ignore_health_policy(tmp_path):
    from conjecture_solver.execution_pool import select_worker

    pool = dict(
        registry=str(tmp_path / "registry"),
        capabilities={},
        workers={"legacy": dict(probe=dict(features={}))},
    )
    with pytest.raises(ValueError, match="health-review policy"):
        select_worker(pool, None, "legacy", {}, require_simulation_policy=True)


def test_overdue_execution_review_precedes_handoff_without_mutating_request(tmp_path):
    from tests.test_autonomous_exploration import select_actionable_test
    from tests.test_research_director import supervisor

    director = supervisor(tmp_path, wall_seconds=14400, completion_policy="explore")
    value = director.service
    enable_health_review(value)
    select_actionable_test(value)
    tree = value.explore(
        "deliver",
        dict(
            summary="One scale leaves the trend ambiguous.",
            limitations=["Model comparison remains open."],
            open_questions=["Check the slope"],
        ),
    )
    record = active(value, elapsed=7300)
    record["binding"] = dict(
        source="calc.py",
        args=[],
        inputs={"calc.py": sha(value.work / "calc.py")},
        capability=None,
        runtime_sha256=None,
    )
    put(value.root / "experiments" / (record["id"] + ".json"), record)
    packet = director.director_packet()
    assert packet["exploration"]["handoff_request"] is None
    assert packet["exploration"]["deferred_handoff_request"]["id"] == tree["handoff_request"]["id"]
    assert value.explore()["handoff_request"]["id"] == tree["handoff_request"]["id"]
    assert packet["active_experiments"][0]["simulation_review"]["review_due"]
