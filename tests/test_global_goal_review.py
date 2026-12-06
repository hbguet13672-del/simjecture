"""Host controls with explicit reviewer doubles; these do not validate scientific judgment."""

import argparse
import copy
import json
import sys
import time
from concurrent.futures import Future
from copy import deepcopy

import pytest

from conjecture_solver import global_goal_review as review
from conjecture_solver.global_goal_review import GlobalVerdict
from conjecture_solver.research_service import ResearchService, put
from conjecture_solver.research_supervisor import ResearchSupervisor
from conjecture_solver.simulation_policy import enable_health_review
from conjecture_solver.study_launch import NativeStudyRequest
from tests.test_goal_exploration import initialize, problem
from tests.test_goal_exploration import study as goal_study


@pytest.fixture
def sup(tmp_path):
    service = ResearchService.create(
        tmp_path / "study",
        "Determine whether transport explains the measured trajectory.",
        wall_seconds=14400,
        execution_backend="process-cooperative",
        workflow_policy="reviewed",
    )
    instructions = tmp_path / "instructions.txt"
    instructions.write_text("Resolve the original question using actual recorded observations.")
    args = argparse.Namespace(
        campaign=service.root,
        state_dir=service.root / "supervisor",
        wall_seconds=14400,
        instructions_file=instructions,
        backend="codex",
        model="worker",
        judge_model="reviewer",
        director_enabled=True,
        turn_seconds=60,
    )
    result = ResearchSupervisor(args)
    review.configure(result.service, dict(require_full_read=False))
    enable_health_review(result.service)
    yield result
    result.stop_global_review()
    result.service.cancel_active()


def verdict(choice="continue", **changes):
    result = dict(
        scientific_correctness=dict(
            status="no_error_identified", findings=[], affected_evidence=[]
        ),
        goal_assessment=[
            dict(
                goal="Explain the measured trajectory",
                status="insufficient",
                finding="The current proxy has not yet measured the original target trajectory.",
                evidence_refs=[],
                gaps=["A direct target observable is still needed"],
            )
        ],
        decision=choice,
        rationale="Prioritize a direct test that addresses the original target.",
        resource_decisions=[],
        stop_experiments=[],
        replacement_plan=[],
        next_actions="Measure the target trajectory and compare the competing predictions.",
    )
    result.update(changes)
    return result


def track_plan(name="root", **changes):
    result = dict(
        track=name,
        instructions="Replace the proxy with an actual target trajectory measurement.",
        experiments=[
            dict(
                question="Does the model explain the full trajectory?",
                intervention="Use the actual geometry and sweep the physical transport term.",
                observations=["Layer position versus time in mm and ns"],
                decision_rule=(
                    "Compare the predicted and measured full trajectory within its domain."
                ),
                resources="Use one available CPU worker and the remaining authorized storage.",
            )
        ],
        max_parallel_experiments=2,
    )
    result.update(changes)
    return result


def fake_reviewer(sup, monkeypatch, response, *, during=None):
    calls = []

    def launch(runner, directory, prompt):
        calls.append((runner, directory, prompt))
        assert runner is not sup
        assert "GLOBAL GOAL REVIEWER" in prompt
        assert "Do not score novelty" in prompt
        if during:
            during()
        body = response() if callable(response) else response
        (directory / "response.json").write_text(
            json.dumps(
                dict(type="item.completed", item=dict(type="agent_message", text=json.dumps(body)))
            )
            + "\n"
            + json.dumps(dict(type="turn.completed", usage={}))
            + "\n"
        )
        runner.state["usage_by_thread"] = {directory.name: dict(input_tokens=123, output_tokens=45)}
        return 0

    monkeypatch.setattr(sup, "launch_global_reviewer", launch)
    return calls


def origin(sup):
    return review.read(review.folder(sup.service) / "state.json")["origin"]


def test_large_campaign_prompt_pages_the_complete_packet(sup):
    from conjecture_solver.review_assets import read_asset

    invocation = sup.directory / "global-review-large"
    invocation.mkdir()
    body = review.packet(sup.service, invocation, 1, 1)
    large_statement = "source-bound history " * 100000
    body["tracks"]["root"]["records"]["notebook"].append(
        dict(reference="root:note_large", statement=large_statement)
    )
    rendered = review.prompt(body)
    assert len(rendered.encode()) < 65536
    view = json.loads(rendered.split("\nPACKET:\n", 1)[1])
    assert view["track_index"]["root"]["records"]["notebook"] == 1
    reference = view["packet_reference"]
    page = read_asset(sup.root, reference["sha256"],
                      json_path="tracks.root.records.notebook[0].statement", max_bytes=1000)
    assert "source-bound history" in page["content"]
    assert page["next_offset"] is not None
    frozen = json.loads((sup.root / reference["path"]).read_bytes())
    assert frozen == body


def test_default_review_skips_mandatory_inventory_but_keeps_hourly_review(sup, monkeypatch):
    def unexpected_inventory(*args, **kwargs):
        raise AssertionError("Default global reviews must not inventory every source")

    monkeypatch.setattr("conjecture_solver.review_reading.build_inventory", unexpected_inventory)
    service = sup.service
    state_path = review.folder(service) / "state.json"
    state = review.read(state_path)
    state["config"].pop("require_full_read")
    put(state_path, state)
    assert review.ReviewConfig().enabled
    assert review.ReviewConfig().interval_seconds == 3600
    assert not review.ReviewConfig().require_full_read
    fake_reviewer(sup, monkeypatch, verdict())
    assert sup.global_review_tick(now=origin(sup) + 3600, background=False)
    invocation = next(sup.directory.glob("global-review-00001-*"))
    body = json.loads((invocation / "packet.json").read_text())
    assert "required_reading" not in body
    assert not (invocation / "required-reading.json").exists()
    assert review.read(review.folder(service) / "latest.json")["status"] == "applied"


def test_report_only_records_rebuild_without_changing_research(sup, monkeypatch):
    s = sup.service
    (s.work / "old.py").write_text("import time\ntime.sleep(20)\n")
    exp = s.run("old.py", outputs=["result.txt"], stage="exploration", timeout=30)
    until = time.monotonic() + 5
    while time.monotonic() < until:
        if s._read("experiments", exp["id"])["status"] == "running":
            break
        time.sleep(0.02)
    review.configure(s, dict(enabled=True, interval_seconds=3600,
                             interventions_enabled=False))
    calls = fake_reviewer(sup, monkeypatch, verdict(
        "rebuild", replacement_plan=[track_plan()],
        scientific_correctness=dict(status="error_found", findings=["A proxy gap was identified"],
                                    affected_evidence=["root:" + exp["id"]]),
        stop_experiments=[dict(track="root", experiment=exp["id"],
                               reason="Recommendation only: inspect the target mapping first")],
        resource_decisions=[dict(track="root", kind="file", resource="old.py", action="abandon",
                                 reason="Recommendation only: consider a direct target method")],
    ))
    assert sup.global_review_tick(now=origin(sup) + 3600, background=False), review.read(
        review.folder(s) / "state.json"
    )
    record = review.read(review.folder(s) / "latest.json")
    assert record["status"] == "observed" and record["decision"] == "rebuild"
    assert record["stop_experiments"][0]["experiment"] == exp["id"]
    assert s.global_review_status()["latest"] is None
    assert s.global_review_status()["latest_observation"]["id"] == record["id"]
    review.configure(s, dict(enabled=True, interval_seconds=3600))
    assert not s.global_review_status()["interventions_enabled"]
    assert not review.active_plan(s) and not review.evidence_holds(s)
    assert s._read("experiments", exp["id"])["status"] == "running"
    assert not (s.root / "storage_adjustments").exists()
    assert "REPORT ONLY" in calls[0][2]
    assert not (review.read(review.folder(s) / "state.json").get("applying_decision"))


def test_report_only_records_material_issues_without_requiring_intervention(sup, monkeypatch):
    review.configure(sup.service, dict(interventions_enabled=False))
    result = verdict(scientific_correctness=dict(
        status="unresolved_material_issue", findings=["The target mapping is still unresolved"],
        affected_evidence=[],
    ))
    with pytest.raises(ValueError, match="corrective experimental plan"):
        GlobalVerdict.model_validate(result)
    fake_reviewer(sup, monkeypatch, result)
    assert sup.global_review_tick(now=origin(sup) + 3600, background=False)
    record = review.read(review.folder(sup.service) / "latest.json")
    assert record["status"] == "observed"
    assert record["scientific_correctness"]["status"] == "unresolved_material_issue"
    assert not review.active_plan(sup.service)


def test_defaults_fixed_slots_and_separate_context(sup, monkeypatch):
    calls = fake_reviewer(sup, monkeypatch, verdict())
    status = sup.service.global_review_status()
    assert status["enabled"] and status["interval_seconds"] == 3600
    assert not sup.global_review_tick(now=origin(sup) + 3599, background=False)
    assert sup.global_review_tick(now=origin(sup) + 3600, background=False)
    assert len(calls) == 1
    assert status["next_review_at"] == origin(sup) + 3600
    assert sup.service.global_review_status()["next_review_at"] == origin(sup) + 7200
    assert not sup.global_review_tick(now=origin(sup) + 7199, background=False)
    assert sup.global_review_tick(now=origin(sup) + 7200, background=False)
    assert len(calls) == 2
    assert set(sup.state["usage_roles_by_thread"].values()) == {"global_reviewer"}
    assert not sup.service.status()["scientific_completed"]


def test_off_persists_and_reenable_skips_disabled_slots(sup, monkeypatch):
    calls = fake_reviewer(sup, monkeypatch, verdict())
    t0 = origin(sup)
    review.configure(sup.service, dict(enabled=False), now=t0 + 10)
    review.configure(ResearchService(sup.root), initialize=True)
    assert not sup.global_review_tick(now=t0 + 3601, background=False)
    assert not sup.service.global_review_status()["enabled"]
    review.configure(sup.service, dict(enabled=True), now=t0 + 4000)
    assert sup.service.global_review_status()["next_review_at"] == t0 + 7200
    assert not sup.global_review_tick(now=t0 + 4001, background=False)
    assert sup.global_review_tick(now=t0 + 7200, background=False)
    assert len(calls) == 1


def test_disabling_during_call_revokes_result(sup, monkeypatch):
    fake_reviewer(
        sup,
        monkeypatch,
        verdict("rebuild", replacement_plan=[track_plan()]),
        during=lambda: review.configure(sup.service, dict(enabled=False)),
    )
    assert not sup.global_review_tick(now=origin(sup) + 3600, background=False)
    assert not sup.service.global_plan()
    assert "disabled" in sup.service.global_review_status()["last_error"]


def test_single_pending_review_and_overrun_keeps_original_time_axis(sup, monkeypatch):
    pending = Future()

    class Executor:
        def submit(self, call, *args):
            self.args = args
            return pending

        def shutdown(self, **kwargs):
            pass

    executor = Executor()
    sup._global_review_executor = executor
    t0 = origin(sup)
    calls = fake_reviewer(sup, monkeypatch, verdict())
    sup.global_review_tick(now=t0 + 3600)
    directory = sup._global_review_pending["directory"]
    assert not sup.global_review_tick(now=t0 + 7200)
    assert sup._global_review_pending["directory"] == directory
    rc = sup.launch_global_reviewer(*executor.args)
    pending.set_result(rc)
    monkeypatch.setattr("conjecture_solver.global_review_supervision.time.time", lambda: t0 + 7400)
    sup.global_review_tick(now=t0 + 7400)
    status = sup.service.global_review_status()
    assert status["next_review_at"] == t0 + 10800
    assert status["skipped_slots"] == 1
    assert len(calls) == 1


def test_recover_interrupted_slot_once(sup, monkeypatch):
    t0 = origin(sup)
    directory = sup.directory / "global-review-00001-interrupted"
    directory.mkdir()
    path = review.folder(sup.service) / "state.json"
    state = review.read(path)
    state.update(last_slot=1, pending=dict(directory=str(directory), slot=1, policy_revision=1))
    put(path, state)
    sup.recover_global_review()
    assert sup.service.global_review_status()["last_slot"] == 0
    fake_reviewer(sup, monkeypatch, verdict())
    assert sup.global_review_tick(now=t0 + 3800, background=False)
    assert not sup.global_review_tick(now=t0 + 3801, background=False)


def test_rebuild_stops_real_protected_job_and_blocks_stale_worker(sup, monkeypatch):
    s = sup.service
    (s.work / "old.py").write_text("import time\ntime.sleep(20)\nprint('old')\n")
    exp = s.run("old.py", outputs=["old.txt"], stage="exploration", timeout=30)
    until = time.monotonic() + 5
    while time.monotonic() < until:
        current = s._read("experiments", exp["id"])
        if current.get("worker_identity") and current["status"] == "running":
            break
        time.sleep(0.02)
    with pytest.raises(ValueError, match="protected"):
        s.cancel(exp["id"], reason="Ordinary worker prefers a different experiment.")
    with pytest.raises(ValueError, match="global"):
        s.cancel(
            exp["id"],
            reason="A forged global decision cannot stop this run.",
            global_review="global_" + "a" * 24,
        )
    fake_reviewer(
        sup,
        monkeypatch,
        verdict(
            "rebuild",
            replacement_plan=[track_plan()],
            stop_experiments=[
                dict(
                    track="root",
                    experiment=exp["id"],
                    reason="The proxy cannot measure the original goal trajectory.",
                )
            ],
            resource_decisions=[
                dict(
                    track="root",
                    kind="file",
                    resource="old.py",
                    action="abandon",
                    reason="The proxy lacks the original target geometry.",
                )
            ],
        ),
    )
    assert sup.global_review_tick(now=origin(sup) + 3600, background=False)
    until = time.monotonic() + 5
    while time.monotonic() < until:
        result = review.apply_actions(s)
        if not result or result["status"] == "applied":
            break
        time.sleep(0.02)
    assert s._read("experiments", exp["id"])["status"] == "cancelled"
    assert s.global_plan()["status"] == "ready"
    assert sup.global_plan_checkpoint()
    (s.work / "new.py").write_text("import json\njson.dump({'x': 2},open('new.json','w'))\n")
    with pytest.raises(ValueError, match="global_review_ack"):
        s.run("new.py", outputs=["new.json"], stage="exploration")
    note = s.note(
        "Implement the replacement trajectory test and its observation rule.", kind="next_test"
    )
    s.global_review_ack(s.global_plan()["id"], plan=note["id"])
    monkeypatch.setenv("SIMJECTURE_GLOBAL_PLAN_ID", "none")
    with pytest.raises(ValueError, match="stale worker"):
        s.run("new.py", outputs=["new.json"], stage="exploration")
    monkeypatch.setenv("SIMJECTURE_GLOBAL_PLAN_ID", s.global_plan()["id"])
    with pytest.raises(ValueError, match="abandoned"):
        s.run("old.py", outputs=["x.txt"], stage="exploration")
    new = s.run("new.py", outputs=["new.json"], stage="exploration")
    assert new["id"] != exp["id"]
    assert new["global_plan_id"] == s.global_plan()["id"]
    assert (s.work / "old.py").exists()  # Abandonment preserves provenance.


def test_whole_agenda_replacement_has_no_lineage_requirement(tmp_path):
    s = goal_study.__wrapped__(tmp_path)
    initialize(s)
    from tests.test_goal_exploration import scientific_run

    direction, experiment, _ = scientific_run(s)
    from conjecture_solver.research_service import sha

    receipt_hash = sha(s.root / "experiments" / (experiment + ".json"))
    review.configure(s, dict(require_full_read=False), now=time.time())
    d = s.root / "global-review-test"
    d.mkdir()
    path = review.folder(s) / "state.json"
    state = review.read(path)
    state["pending"] = dict(directory=str(d))
    put(path, state)
    body = review.packet(s, d, 1, state["policy_revision"])
    decomposition = dict(
        operation="reorganize",
        rationale="Replace both old scientific routes.",
        subproblems=[problem("direct_target")],
    )
    result = review.submit(
        s, body, verdict("rebuild", replacement_plan=[track_plan(decomposition=decomposition)])
    )
    assert review.apply_actions(s)["status"] == "applied"
    tree = s.explore()
    assert direction not in {n["id"] for n in tree["nodes"]}
    assert len(tree["free_exploration"]["decomposition"]["subproblems"]) == 1
    assert (review.folder(s) / "archives" / (result["id"] + ".json")).is_file()
    assert not s.status()["scientific_completed"]
    assert len(s._all("experiments")) == 1
    assert sha(s.root / "experiments" / (experiment + ".json")) == receipt_hash
    assert tree["free_exploration"]["budget"]["admitted_experiments"] == 1


def test_preserve_fixed_original_goal_criteria(tmp_path):
    s = goal_study.__wrapped__(tmp_path)
    initialize(s)
    plan = review.TrackPlan.model_validate(
        track_plan(
            decomposition=dict(
                operation="reorganize",
                rationale="Rebuild within the original research question.",
                main_proposition="A substituted, easier goal.",
                subproblems=[problem("replacement_a"), problem("replacement_b")],
            )
        )
    )
    with pytest.raises(ValueError, match="original main_proposition"):
        review.validate_plan(s, plan, rebuilding=True)


def test_all_tracks_share_one_review_and_storage_cannot_grow(sup, monkeypatch):
    root = sup.service
    child = ResearchService.create(
        root.proof_root(),
        root.manifest["hypothesis"],
        wall_seconds=12000,
        execution_backend="process-cooperative",
    )
    manifest = dict(child.manifest)
    manifest["proof_parent"] = dict(root=str(root.root))
    put(child.root / "research.json", manifest)
    child_limits, root_limits = child.storage_limits(), root.storage_limits()
    move = 1024**2
    plans = [
        track_plan("root", max_total_bytes=root_limits["max_total_bytes"] + move),
        track_plan("proof", max_total_bytes=child_limits["max_total_bytes"] - move),
    ]
    calls = fake_reviewer(sup, monkeypatch, verdict("rebuild", replacement_plan=plans))
    assert sup.global_review_tick(now=origin(sup) + 3600, background=False)
    body = json.loads((calls[0][1] / "packet.json").read_text())
    assert set(body["tracks"]) == {"root", "proof"}
    assert child.global_review_status()["managed_by_parent"]
    assert child.global_plan()["id"] == root.global_plan()["id"]
    assert root.storage_limits()["max_total_bytes"] == root_limits["max_total_bytes"] + move
    assert child.storage_limits()["max_total_bytes"] == child_limits["max_total_bytes"] - move
    # A second application does not duplicate allocations or actions.
    assert review.apply_actions(root) is None
    assert len(root._all("storage_adjustments")) == 1


def test_stale_structure_rejected_before_any_action(sup, monkeypatch):
    calls = fake_reviewer(
        sup,
        monkeypatch,
        verdict("rebuild", replacement_plan=[track_plan()]),
        during=lambda: put(review.folder(sup.service) / "active-plan.json", dict(id="newer-plan")),
    )
    assert not sup.global_review_tick(now=origin(sup) + 3600, background=False)
    assert len(calls) == 1
    assert sup.service.global_plan()["id"] == "newer-plan"
    assert "stale" in sup.service.global_review_status()["last_error"]


@pytest.mark.parametrize("changed_source", ["structure", "evidence"])
def test_stale_global_review_retries_fresh_packet_with_bounded_attempts(
    sup, monkeypatch, changed_source,
):
    clock = [origin(sup) + 3600]
    monkeypatch.setattr("conjecture_solver.global_review_supervision.time.time", lambda: clock[0])
    changes = [0]
    response = verdict()
    observation = sup.service.work / "observation.txt"
    if changed_source == "evidence":
        observation.write_text("Original measured response")
        response["goal_assessment"][0]["evidence_refs"] = ["root:file:observation.txt"]

    def change_structure():
        changes[0] += 1
        if changed_source == "structure":
            put(review.folder(sup.service) / "active-plan.json", dict(id=f"plan-{changes[0]}"))
        else:
            observation.write_text(f"New measured response {changes[0]}")

    calls = fake_reviewer(sup, monkeypatch, response, during=change_structure)
    for attempt in range(3):
        assert not sup.global_review_tick(now=clock[0], background=False)
        state = review.read(review.folder(sup.service) / "state.json")
        assert not sup.service._all("director")
        if changed_source == "evidence":
            assert state["last_error"] == "Cited evidence changed during global review"
        assert not sup.global_review_tick(now=clock[0] + 1, background=False)
        if attempt < 2:
            assert state["stale_retry"]["attempt"] == attempt + 1
        else:
            assert "stale_retry" not in state
        clock[0] += 31
    assert len(calls) == 3
    assert not sup.global_review_tick(now=clock[0] + 60, background=False)
    # A fresh hour still runs on the original clock and can complete normally.
    successful = fake_reviewer(sup, monkeypatch, verdict())
    clock[0] = origin(sup) + 7200
    assert sup.global_review_tick(now=clock[0], background=False)
    assert len(successful) == 1
    assert sup.service.global_review_status()["next_review_at"] == origin(sup) + 10800


def test_old_director_cannot_override_new_global_plan(sup):
    put(review.folder(sup.service) / "active-plan.json", dict(id="current-global-plan"))
    packet = sup.director_packet()
    assert packet["snapshot"]["global_plan_id"] == "current-global-plan"
    directory = sup.directory / "director-stale"
    directory.mkdir()
    put(review.folder(sup.service) / "active-plan.json", dict(id="new-global-plan"))
    assert not sup.finish_director(directory, packet, "old-signature", 0)
    assert sup.service._all("director") == []


def test_current_director_can_finish_after_global_plan(sup):
    from conjecture_solver.research_director import DirectorVerdict

    put(review.folder(sup.service) / "active-plan.json", dict(id="current-global-plan"))
    packet = sup.director_packet()
    directory = sup.directory / "director-current"
    directory.mkdir()
    result = DirectorVerdict.model_validate(dict(
        decision="continue",
        rationale="The current plan still requires the next recorded test.",
        scientific_feasibility="limited",
        budget_feasibility="feasible",
        wake_worker=True,
        next_action="Execute the current plan with its declared numerical controls.",
    )).model_dump()
    (directory / "response.json").write_text(
        json.dumps(dict(
            type="item.completed", item=dict(type="agent_message", text=json.dumps(result))
        ))
        + "\n" + json.dumps(dict(type="turn.completed", usage={})) + "\n"
    )
    assert sup.finish_director(directory, packet, "current-signature", 0)
    assert len(sup.service._all("director")) == 1
    assert sup.state["director_wake_worker"]
    assert sup.state.get("last_director_error") is None


def test_no_false_completion_and_launch_disable():
    with pytest.raises(ValueError, match="gaps"):
        GlobalVerdict.model_validate(verdict("goal_evidence_sufficient"))
    launch = dict(hypothesis="Goal", model="test", campaign_id="test", output_directory="/tmp/test")
    assert not NativeStudyRequest(**launch).global_goal_review.enabled
    assert not NativeStudyRequest(**launch).global_goal_review.require_full_read
    request = NativeStudyRequest(**launch, global_goal_review=dict(enabled=True))
    assert request.global_goal_review.enabled
    original = verdict()
    malformed = deepcopy(original)
    malformed["scientific_correctness"] = dict(status="error_found", findings=[])
    with pytest.raises(ValueError, match="concrete scientific"):
        GlobalVerdict.model_validate(malformed)


def test_material_error_requires_correction():
    data = verdict()
    data["scientific_correctness"] = dict(
        status="error_found", findings=["The observable has inconsistent dimensions."]
    )
    with pytest.raises(ValueError, match="corrective"):
        GlobalVerdict.model_validate(data)


def test_failed_stop_blocks_execution_until_recovery(sup, monkeypatch):
    s = sup.service
    (s.work / "queued.py").write_text("print(1)\n")
    monkeypatch.setattr(s, "_spawn_experiment", lambda record: None)
    exp = s.run("queued.py", outputs=["x.json"], stage="exploration")
    original_cancel = ResearchService.cancel

    def unavailable(self, *args, **kwargs):
        raise OSError("Temporary control transport failure")

    monkeypatch.setattr(ResearchService, "cancel", unavailable)
    fake_reviewer(
        sup,
        monkeypatch,
        verdict(
            "rebuild",
            replacement_plan=[track_plan()],
            stop_experiments=[
                dict(
                    track="root",
                    experiment=exp["id"],
                    reason="The queued proxy cannot constrain the original target quantity.",
                )
            ],
        ),
    )
    assert sup.global_review_tick(now=origin(sup) + 3600, background=False)
    assert s.global_review_status()["latest"]["status"] == "applying"
    with pytest.raises(ValueError, match="applying"):
        review.check_admission(s)
    pending_decision = s.global_plan()["id"]
    calls = fake_reviewer(sup, monkeypatch, verdict())
    assert sup.global_review_tick(now=origin(sup) + 7200, background=False)
    assert len(calls) == 1  # An unfinished control does not suspend the hourly clock.
    assert review.read(review.folder(s) / "state.json")["applying_decision"] == pending_decision
    assert s.global_review_status()["latest"]["decision"] == "continue"
    monkeypatch.setattr(ResearchService, "cancel", original_cancel)
    assert review.apply_actions(s)["status"] == "applied"
    assert s._read("experiments", exp["id"])["status"] == "cancelled"
    assert s.global_plan()["status"] == "ready"


def test_recover_intent_before_any_local_plan_was_installed(sup):
    s = sup.service
    directory = sup.directory / "global-review-crash-window"
    directory.mkdir()
    path = review.folder(s) / "state.json"
    state = review.read(path)
    state["pending"] = dict(
        directory=str(directory), slot=1, policy_revision=state["policy_revision"]
    )
    put(path, state)
    body = review.packet(s, directory, 1, state["policy_revision"])
    result = review.submit(s, body, verdict("rebuild", replacement_plan=[track_plan()]))
    assert not s.global_plan()
    with pytest.raises(ValueError, match="applying"):
        review.check_admission(s)
    restored = ResearchService(s.root)
    assert review.apply_actions(restored)["status"] == "applied"
    assert restored.global_plan()["id"] == result["id"]
    assert review.apply_actions(restored) is None


def test_resource_budget_growth_rejected_before_mutation(sup, monkeypatch):
    old = sup.service.storage_limits()
    fake_reviewer(
        sup,
        monkeypatch,
        verdict(
            "rebuild", replacement_plan=[track_plan(max_total_bytes=old["max_total_bytes"] + 1)]
        ),
    )
    assert not sup.global_review_tick(now=origin(sup) + 3600, background=False)
    assert "increase" in sup.service.global_review_status()["last_error"]
    assert not sup.service.global_plan()
    assert sup.service.storage_limits() == old


def test_real_native_reviewer_transport_is_isolated(sup, tmp_path):
    cli = tmp_path / "review-cli"
    data = verdict()
    cli.write_text(
        "#!" + sys.executable + "\nimport json, sys\nfrom pathlib import Path\n"
        "Path('received-argv.json').write_text(json.dumps(sys.argv[1:]))\n"
        "print(json.dumps({'type':'thread.started','thread_id':'isolated-global'}))\n"
        "print(json.dumps({'type':'item.completed','item':{'type':'agent_message','text':"
        + repr(json.dumps(data))
        + "}}))\n"
        "print(json.dumps({'type':'turn.completed','usage':{'input_tokens':10,'output_tokens':5}}))\n"
    )
    cli.chmod(0o755)
    sup.args.executable = str(cli)
    sup.state["worker_cursor"] = "must-not-resume-this-worker"
    t0 = origin(sup)
    sup.global_review_tick(now=t0 + 3600)
    directory = sup._global_review_pending["directory"]
    until = time.monotonic() + 10
    while time.monotonic() < until and getattr(sup, "_global_review_pending", None):
        sup.global_review_tick(now=t0 + 3601)
        time.sleep(0.02)
    assert sup.service.global_review_status()["latest"]["decision"] == "continue"
    argv = json.loads((directory / "received-argv.json").read_text())
    assert "--ephemeral" in argv and argv[argv.index("--sandbox") + 1] == "read-only"
    assert "resume" not in argv
    assert sup.state["worker_cursor"] == "must-not-resume-this-worker"
    assert "global_reviewer" in sup.state["usage_roles_by_thread"].values()


def test_existing_scientific_support_is_held_then_independently_recovered(tmp_path):
    from conjecture_solver.scientific_cognition import _reviewed
    from tests.test_research_service import approve, completed, service

    s = service(tmp_path)
    experiment = completed(s)
    request = s.review([experiment["id"]], "The recorded arithmetic result is four.")
    assert approve(s, request)["scientific_completed"]
    review.configure(s, dict(require_full_read=False))
    invocation = s.root / "test-global-invocation"
    invocation.mkdir()
    path = review.folder(s) / "state.json"
    state = review.read(path)
    state["pending"] = dict(directory=str(invocation))
    put(path, state)
    body = review.packet(s, invocation, 1, state["policy_revision"])
    evidence = body["tracks"]["root"]["records"]["experiments"][0]
    from conjecture_solver.review_assets import read_asset

    payload = read_asset(s.root, evidence["evidence_packet"]["sha256"])["content"]
    assert "result.json" in payload and "sources" in payload
    data = verdict("targeted_check", replacement_plan=[track_plan()])
    data["scientific_correctness"] = dict(
        status="unresolved_material_issue",
        findings=["Verify the result's physical interpretation."],
        affected_evidence=["root:" + experiment["id"]],
    )
    review.submit(s, body, data)
    assert review.apply_actions(s)["status"] == "applied"
    assert not s.status()["scientific_completed"]
    assert not _reviewed(
        s, {r["id"]: r for r in s._all("reviews")}, {r["id"]: r for r in s._all("experiments")}
    )[0]
    fresh = s.review([experiment["id"]], "The recorded arithmetic result is four.")
    assert fresh["id"] != request["id"]
    assert "global_review_challenges" in fresh
    assert approve(s, fresh)["scientific_completed"]
    assert s._read("reviews", request["id"])["superseded_by"] == fresh["id"]
    assert (
        fresh["id"]
        in _reviewed(
            s, {r["id"]: r for r in s._all("reviews")}, {r["id"]: r for r in s._all("experiments")}
        )[0]
    )


def test_native_launch_resume_keeps_operator_off_setting(tmp_path):
    from conjecture_solver.study_launch import materialize_native, resume_native

    request = NativeStudyRequest(
        hypothesis="Test the original physical goal",
        model="fixture",
        backend="codex",
        campaign_id="global-review",
        output_directory=str(tmp_path / "native-study"),
        agent_executable=sys.executable,
        capability_directory=None,
        execution_backend="process-cooperative",
        max_wall_seconds=7200,
        global_goal_review={"enabled": True},
    )
    result = materialize_native(request)
    s = ResearchService(result.output_directory)
    assert s.global_review_status()["enabled"]
    assert s.global_review_status()["interval_seconds"] == 3600
    review.configure(s, dict(enabled=False))
    resume_native(s.root)
    assert not ResearchService(s.root).global_review_status()["enabled"]


def test_retiring_proof_stops_its_jobs_and_pauses_its_controller(sup, monkeypatch):
    root = sup.service
    child = ResearchService.create(
        root.proof_root(),
        root.manifest["hypothesis"],
        wall_seconds=12000,
        execution_backend="process-cooperative",
    )
    manifest = dict(child.manifest)
    manifest["proof_parent"] = dict(root=str(root.root))
    put(child.root / "research.json", manifest)
    (child.work / "old.py").write_text("print(1)\n")
    child.freeze_protocol(sup.args.instructions_file.read_text())
    monkeypatch.setattr(child, "_spawn_experiment", lambda record: None)
    job = child.run("old.py", outputs=["old.json"], stage="exploration")
    retired = track_plan("proof", action="retire", experiments=[])
    fake_reviewer(sup, monkeypatch, verdict("rebuild", replacement_plan=[track_plan(), retired]))
    assert sup.global_review_tick(now=origin(sup) + 3600, background=False)
    assert child._read("experiments", job["id"])["status"] == "cancelled"
    assert child.global_plan()["status"] == "retired"
    with pytest.raises(ValueError, match="retired"):
        review.check_admission(child)
    args = copy.copy(sup.args)
    args.campaign, args.state_dir = child.root, child.root / "supervisor"
    controller = ResearchSupervisor(args)
    assert controller.boundary() == "paused"
    assert not (review.folder(child) / "decisions").exists()


def test_completed_proof_can_reopen_without_resetting_its_deadline(sup):
    root = sup.service
    child = ResearchService.create(
        root.proof_root(),
        root.manifest["hypothesis"],
        wall_seconds=12000,
        execution_backend="process-cooperative",
    )
    manifest = dict(child.manifest)
    manifest["proof_parent"] = dict(root=str(root.root))
    put(child.root / "research.json", manifest)
    review.folder(child).mkdir()
    decision = "global_" + "a" * 24
    put(
        review.folder(child) / "active-plan.json",
        dict(id=decision, status="ready", action="execute", acknowledged_at=None),
    )
    state_path = child.root / "supervisor" / "state.json"
    state_path.parent.mkdir()
    put(state_path, dict(status="completed", worker_cursor="old-proof-context"))
    put(child.root / "campaign_closeout.json", dict(status="closed", report_id="old-report"))
    put(child.root / "finalization.json", dict(report_status="accepted"))
    deadline = child.manifest["deadline"]
    assert review.reopen_completed_track(child)
    assert review.read(state_path)["status"] == "paused"
    assert not (child.root / "campaign_closeout.json").exists()
    assert (review.folder(child) / "archives" / (decision + "-campaign_closeout.json")).is_file()
    assert child.manifest["deadline"] == deadline
    assert not review.reopen_completed_track(child)
    put(state_path, dict(status="cancelled"))
    assert not review.reopen_completed_track(child)  # Explicit cancellation remains authoritative.


def test_preexisting_approval_does_not_skip_new_global_work(tmp_path):
    from tests.test_research_service import approve, completed, service

    s = service(tmp_path)
    experiment = completed(s)
    request = s.review([experiment["id"]], "The arithmetic result is four.")
    assert approve(s, request)["completed"]
    review.configure(s, dict(require_full_read=False))
    invocation = s.root / "new-global-work"
    invocation.mkdir()
    path = review.folder(s) / "state.json"
    state = review.read(path)
    state["pending"] = dict(directory=str(invocation))
    put(path, state)
    body = review.packet(s, invocation, 1, state["policy_revision"])
    review.submit(s, body, verdict("targeted_check", replacement_plan=[track_plan()]))
    review.apply_actions(s)
    assert s.status()["scientific_completed"] and not s.status()["completed"]
    fresh = s.review([experiment["id"]], "The arithmetic result is four.")
    assert fresh["id"] != request["id"]
    assert approve(s, fresh)["completed"]
