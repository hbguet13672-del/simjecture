"""Behavioral tests for advisory state, prospective search and the existing execution loop."""

import argparse
import copy
import importlib.util
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from pydantic import ValidationError

from conjecture_solver.research_oversight import durable_signature
from conjecture_solver.research_service import Lab, ResearchService, fingerprint, put
from conjecture_solver.research_supervisor import ResearchSupervisor
from conjecture_solver.research_taste import TasteConfig, taste_guidance
from conjecture_solver.research_taste_evaluation import evaluate
from conjecture_solver.scientific_contracts import Candidate, Prediction, Score

spec = importlib.util.spec_from_file_location(
    "taste_demo",
    Path(__file__).resolve().parents[1] / "development/harness/fixtures/scientific_taste/demo.py",
)
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


@pytest.fixture
def service(tmp_path):
    s = ResearchService.create(
        tmp_path / "study",
        "Finite diffusion claim",
        wall_seconds=300,
        execution_backend="process-cooperative",
        scientific_taste={"mode": "active"},
        workflow_policy="reviewed",
    )
    s.freeze_protocol("Preserve physical equations and convergence controls")
    (s.work / "diffusion.py").write_text(demo.CALCULATION)
    return s


def register(s, *, target=None):
    if target is None:
        s.taste("issue", dict(issue=demo.issue(), reason="Initial core issue"))
        target = "issue_decay"
    for row in demo.mechanisms(target):
        s.taste("mechanism", row)
    return target


def search(s, *, identifier="search_first", target="issue_decay", candidates=None, **kwargs):
    return s.taste(
        "search",
        dict(
            search_id=identifier,
            trigger="initial",
            target=target,
            budget_seconds=60.0,
            candidates=candidates
            or [
                demo.candidate(target=target),
                demo.candidate("candidate_calibration", target=target, k=1, seconds=1.0),
            ],
            **kwargs,
        ),
    )


def selected(s):
    register(s)
    row = search(s)
    return s.taste(
        "select", dict(search=row["search_id"], reason="Distinguish two analytic models")
    )


def finish(s, choice):
    receipt = s.run(**choice["run_arguments"])
    until = time.monotonic() + 10
    while time.monotonic() < until:
        receipt = s._read("experiments", receipt["id"])
        if receipt["status"] not in {"queued", "running"}:
            break
        time.sleep(0.02)
    assert receipt["status"] == "succeeded", receipt
    return receipt


def feedback(s, r, **kwargs):
    request_key = kwargs.pop("key", None)
    return s.taste(
        "feedback",
        dict(
            search="search_first",
            experiment=r["id"],
            metrics={"amplitude": ["result.json", "amplitude"]},
            interpretation="Compare frozen prospective ranges with actual recorded result",
            **kwargs,
        ),
        key=request_key,
    )


def test_issue_versions_recovery_and_no_worker_closure(service):
    s = service
    first = s.taste("issue", dict(issue=demo.issue(), reason="Initial core issue"), key="initial")
    updated = demo.issue() | dict(status="provisional", evidence_gap="Need independent review")
    changed = s.taste("issue", dict(issue=updated, reason="Tentative interpretation"), key="update")
    assert len(changed["revision_history"]) == 2
    again = ResearchService(s.root)
    assert again.taste("state")["revision"] == 2
    assert (
        again.taste("issue", dict(issue=demo.issue(), reason="Initial core issue"), key="initial")
        == first
    )
    with pytest.raises(ValueError, match="independent approved review"):
        s.taste("issue", dict(issue=updated | dict(status="resolved"), reason="Worker thinks done"))
    assert not s.status()["scientific_completed"]


@pytest.mark.parametrize(
    "change,match",
    [
        ({"question": "A different scientific question"}, "immutable"),
        ({"priority": "P2"}, "lower"),
        ({"resolution_criteria": ["An easier condition"]}, "Cannot remove"),
        ({"claim_id": "commit_missing"}, "Unknown commitments"),
        ({"evidence_refs": ["exp_missing"]}, "Unknown experiments"),
        ({"review_refs": ["review_missing"]}, "Unknown reviews"),
        ({"related_hypotheses": ["mechanism_missing"]}, "Unknown mechanism"),
        ({"candidate_plans": ["candidate_missing"]}, "Unknown candidate"),
        ({"dependencies": ["issue_missing"]}, "Unknown issue dependency"),
        ({"dependencies": ["issue_decay"]}, "Cyclic"),
    ],
)
def test_issue_rejects_missing_references_and_weakened_requirements(service, change, match):
    service.taste("issue", dict(issue=demo.issue(), reason="Initial core issue"))
    with pytest.raises(ValueError, match=match):
        service.taste("issue", dict(issue=demo.issue() | change, reason="Invalid change"))
    assert service.taste("state")["revision"] == 1


def test_issue_dependency_cycles_and_priority_order(service):
    s = service
    first = demo.issue()
    s.taste("issue", dict(issue=first, reason="Core issue"))
    second = first | dict(
        issue_id="issue_followup", question="Followup", priority="P1", dependencies=["issue_decay"]
    )
    s.taste("issue", dict(issue=second, reason="Dependent issue"))
    third = first | dict(issue_id="issue_optional", question="Optional boundary", priority="P2")
    s.taste("issue", dict(issue=third, reason="Optional issue"))
    assert s.taste("state")["ready"] == ["issue_decay", "issue_optional"]
    with pytest.raises(ValueError, match="Cyclic"):
        s.taste("issue", dict(issue=first | dict(dependencies=["issue_followup"]), reason="Cycle"))
    assert s.taste("state")["revision"] == 3


def test_matrix_is_prospective_immutable_and_mechanisms_may_coexist(service):
    s = service
    register(s)
    row = search(s)
    assert row["prediction_version"] == 1
    assert row["recommended"] == "candidate_modes"
    assert len(s.taste("state")["mechanisms"]) == 2
    payload = {
        k: row[k]
        for k in (
            "search_id",
            "trigger",
            "target",
            "candidates",
            "single_candidate_reason",
            "budget_seconds",
        )
    }
    payload["candidates"][0]["predictions"][0]["upper"] = 1.0
    with pytest.raises(ValueError, match="Duplicate search ID"):
        s.taste("search", payload, key="overwrite_prediction")
    saved = s.taste("get", dict(kind="searches", id=row["search_id"]))
    assert saved["candidates"][0]["predictions"][0]["upper"] < 0.74
    mechanism = demo.mechanisms()[0] | dict(explanation="A different physical mechanism")
    with pytest.raises(ValueError, match="immutable"):
        s.taste("mechanism", mechanism, key="new_meaning")


def test_rank_budget_and_tie_use_cost_instead_of_scores_overriding_constraints(service):
    register(service)
    expensive = demo.candidate(seconds=90.0)
    expensive["score"].update(D=1.0, I=1.0, U=1.0, F=1.0)
    cheap = demo.candidate("candidate_other", k=1, seconds=1.0)
    row = search(service, candidates=[expensive, cheap])
    assert row["recommended"] == "candidate_other"
    assert not next(r for r in row["ranking"] if r["candidate"] == "candidate_modes")["eligible"]
    # Independent second study for near-tie cost ordering, no stale state assumptions.
    candidates = [
        demo.candidate("candidate_tie_a", seconds=3.0),
        demo.candidate("candidate_tie_b", k=1, seconds=1.0),
    ]
    candidates[1]["score"] = copy.deepcopy(candidates[0]["score"])
    tied = search(service, identifier="search_tie", candidates=candidates)
    assert tied["recommended"] == "candidate_tie_b"
    assert tied["ranking"][0]["score"] == pytest.approx(0.955)


@pytest.mark.parametrize(
    "field", ["estimated_seconds", "estimated_cost", "estimated_storage_bytes"]
)
def test_unknown_cost_is_explicit_and_never_assumed_zero(service, field):
    register(service)
    c = demo.candidate()
    c[field] = None
    with pytest.raises(ValidationError, match="Unknown cost"):
        Candidate.model_validate(c)
    c["unknown_cost_reason"] = "No measured pilot for this requirement"
    row = search(
        service,
        candidates=[c],
        single_candidate_reason="Only physically feasible bounded operation",
    )
    assert row["recommended"] is None
    with pytest.raises(ValueError, match="No eligible candidate"):
        service.taste("select", dict(search=row["search_id"], reason="Try despite unknown budget"))


def test_unknown_prediction_and_score_are_not_fabricated(service):
    register(service)
    c = demo.candidate()
    c["predictions"] = []
    with pytest.raises(ValidationError, match="Missing predictions"):
        Candidate.model_validate(c)
    c["missing_predictions_reason"] = "No reliable prediction theory"
    c["score"]["D"] = None
    c["score"]["unknown_reason"] = "No predictive basis"
    row = search(
        service,
        candidates=[c],
        single_candidate_reason="Qualification is the only reasonable first step",
    )
    assert row["ranking"][0]["score"] is None
    assert row["recommended"] is None


@pytest.mark.parametrize(
    "model,payload",
    [
        (TasteConfig, {"mode": "invalid"}),
        (TasteConfig, {"weights": {"D": 1.0, "I": 0.0, "U": 0.0, "F": float("nan")}}),
        (TasteConfig, {"weights": {"D": 0.5, "I": 0.5, "U": 0.5, "F": 0.5}}),
        (TasteConfig, {"mode": "active", "ledger": False, "search": False}),
        (Score, {"D": 2.0, "reasons": {}}),
        (
            Prediction,
            {
                "mechanism": "m",
                "observable": "x",
                "expected": None,
                "conditions": "c",
                "numerical_controls": ["refine"],
                "discriminator": "d",
            },
        ),
    ],
)
def test_illegal_parameters_are_rejected(model, payload):
    with pytest.raises(ValidationError):
        model.model_validate(payload)


def test_bad_matrix_reference_and_missing_cells_are_rejected(service):
    register(service)
    c = demo.candidate()
    c["predictions"][0]["mechanism"] = "mechanism_missing"
    with pytest.raises(ValueError, match="Unknown prediction mechanism"):
        search(service, candidates=[c], single_candidate_reason="Only feasible operation")
    c = demo.candidate()
    c["predictions"].pop()
    with pytest.raises(ValueError, match="omits active mechanisms"):
        search(service, candidates=[c], single_candidate_reason="Only feasible operation")


def test_tools_resources_controls_and_method_qualification_are_hard_filters(service):
    register(service)
    c = demo.candidate()
    c["execution"]["resources"] = {"cpus": 8, "memory_mb": 1024, "gpus": 0}
    row = search(
        service, candidates=[c], single_candidate_reason="One scientifically useful command"
    )
    assert row["recommended"] is None
    assert any("execution pool" in reason for reason in row["ranking"][0]["reasons"])
    c = demo.candidate("candidate_method")
    service.freeze_requirements(dict(require_method_review=True))
    row = search(
        service,
        identifier="search_method",
        candidates=[c],
        single_candidate_reason="One scientific operation",
    )
    assert row["recommended"] is None
    c = demo.candidate("candidate_validate")
    c["execution"]["stage"] = "exploration"
    row = search(
        service,
        identifier="search_validation",
        candidates=[c],
        single_candidate_reason="Validate the method first",
    )
    assert row["recommended"] == "candidate_validate"
    choice = service.taste("select", dict(search=row["search_id"], reason="Method validation only"))
    receipt = finish(service, choice)
    result = service.taste(
        "feedback",
        dict(
            search=row["search_id"],
            experiment=receipt["id"],
            metrics={"amplitude": ["result.json", "amplitude"]},
            interpretation="Exploration, never claim evidence",
        ),
    )
    assert not result["scientific_evidence_eligible"]
    assert all(p["outcome"] == "unknown" for p in result["outcomes"])


def test_selected_plan_and_real_hashed_receipt_update_issue_without_closing_it(service):
    choice = selected(service)
    assert choice["plan"]["kind"] == "next_test"
    receipt = finish(service, choice)
    assert receipt["plan"] == choice["plan"]["id"]
    assert receipt["scientific_taste"]["current_at_admission"]
    result = feedback(service, receipt)
    assert result["matched_plan"] and result["adopted"]
    assert [p["outcome"] for p in result["outcomes"]] == ["consistent", "conflicting"]
    assert service.taste("state")["issues"][0]["status"] == "partial"
    assert not service.status()["completed"]
    unselected = service.taste("get", dict(kind="searches", id="search_first"))["candidates"][1]
    assert "actual_results" not in unselected
    with pytest.raises(ValueError, match="Outcome already recorded"):
        feedback(service, receipt, key="overwrite_outcome")


def test_changed_artifact_cannot_update_scientific_judgment(service):
    choice = selected(service)
    receipt = finish(service, choice)
    (service.root / "experiments" / receipt["id"] / "workspace/result.json").write_text(
        '{"amplitude":1}'
    )
    with pytest.raises(ValueError, match="artifact changed"):
        feedback(service, receipt)
    assert all(r["status"] == "untested" for r in service.taste("state")["mechanisms"])


def test_failed_simulation_cannot_falsify_physics(service):
    # Failure is real; do not construct a fake successful receipt.
    (service.work / "diffusion.py").write_text("raise RuntimeError('numerical solver failed')\n")
    choice = selected(service)
    r = service.run(**choice["run_arguments"])
    until = time.monotonic() + 10
    while time.monotonic() < until:
        r = service._read("experiments", r["id"])
        if r["status"] not in {"queued", "running"}:
            break
        time.sleep(0.02)
    assert r["status"] == "failed"
    result = feedback(service, r)
    assert not result["scientific_evidence_eligible"]
    assert all(p["outcome"] == "unknown" for p in result["outcomes"])
    assert all(r["status"] == "untested" for r in service.taste("state")["mechanisms"])
    m = demo.mechanisms()[0] | dict(status="excluded", evidence_refs=[r["id"]])
    with pytest.raises(ValueError, match="not a successful"):
        service.taste("mechanism", m, key="exclude")


def test_deviation_requires_reason_and_never_borrows_original_predictions(service):
    choice = selected(service)
    changed = copy.deepcopy(choice)
    changed["run_arguments"]["args"] = ["1"]
    r = finish(service, changed)
    with pytest.raises(ValueError, match="deviates"):
        feedback(service, r)
    result = feedback(service, r, deviation_reason="Performed calibration first")
    assert not result["adopted"]
    assert all(p["outcome"] == "unknown" for p in result["outcomes"])
    assert evaluate(service)["recommendation_adoption"]["value"] == 0


def test_source_and_budget_changes_invalidate_recommendations(service):
    register(service)
    row = search(service)
    (service.work / "diffusion.py").write_text(demo.CALCULATION + "\n# source changed\n")
    assert not service.taste("get", dict(kind="searches", id=row["search_id"]))["current"]
    with pytest.raises(ValueError, match="Stale"):
        service.taste("select", dict(search=row["search_id"], reason="Use old advice"))
    (service.work / "diffusion.py").write_text(demo.CALCULATION)
    m = service.manifest
    m["deadline"] += 1
    put(service.root / "research.json", m)
    assert not service.taste("get", dict(kind="searches", id=row["search_id"]))["current"]


def test_state_changes_expiry_at_admission_and_no_baseline_gate(service):
    choice = selected(service)
    service.note("New evidence gap", kind="question")
    receipt = finish(service, choice)
    assert not receipt["scientific_taste"]["current_at_admission"]
    assert not receipt["scientific_taste"]["adopted"]
    # Original lab.run keeps its own admission/acceptance rules even with stale advice.
    assert receipt["status"] == "succeeded"


def test_idempotency_cas_and_parallel_writes_survive_restart(service):
    payload = dict(issue=demo.issue(), reason="Core issue")
    before = service.taste("issue", payload, key="same", expected_revision=0)
    assert service.taste("issue", payload, key="same", expected_revision=0) == before
    with pytest.raises(ValueError, match="reused"):
        service.taste("issue", dict(issue=demo.issue(), reason="Changed request"), key="same")
    with pytest.raises(ValueError, match="Concurrent"):
        service.taste("issue", dict(issue=demo.issue(), reason="New revision"), expected_revision=0)

    def create(i):
        s = ResearchService(service.root)
        row = demo.issue() | dict(
            issue_id=f"issue_{i}", question=f"Independent scientific uncertainty {i}"
        )
        return s.taste(
            "issue", dict(issue=row, reason="Parallel registration"), key=f"parallel-{i}"
        )

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(create, range(8)))
    state = ResearchService(service.root).taste("state")
    assert state["revision"] == 9 and state["counts"]["issues"] == 9
    paths = sorted((service.root / "scientific_taste/versions").glob("*.json"))
    assert len(paths) == 9
    for prev, current in zip(paths, paths[1:], strict=False):
        assert json.loads(current.read_text())["previous"] == prev.name


def test_corrupt_optional_state_falls_back_without_destroying_primary_receipts(service):
    selected(service)
    path = sorted((service.root / "scientific_taste/versions").glob("*.json"))[-1]
    path.write_text("invalid JSON")
    assert service.taste_context() is None
    assert service.taste_checkpoint() is None
    assert service.status()["hypothesis"] == "Finite diffusion claim"
    assert "scientific_taste" not in service.brief()
    assert list((service.root / "taste_errors").glob("*.json"))


@pytest.mark.parametrize("mode", ["off", "shadow"])
def test_off_and_shadow_preserve_prompts_briefs_and_progress_signatures(tmp_path, mode):
    s = ResearchService.create(
        tmp_path / "study", "Baseline physical task", scientific_taste={"mode": mode}
    )
    s.freeze_protocol("Original operator task")
    before = durable_signature(s)
    baseline_brief = s.brief()
    if mode == "shadow":
        s.taste("issue", dict(issue=demo.issue(), reason="Isolated evaluation"))
    assert taste_guidance(s) == ""
    assert taste_guidance(s, director=True) == ""
    assert s.taste_context() is None
    assert s.taste_signature() is None
    assert durable_signature(s) == before
    assert "scientific_taste" not in baseline_brief and "scientific_taste" not in s.brief()
    assert not (s.root / "notebook").exists()
    assert not s.status()["completed"]


def test_shadow_selection_never_registers_baseline_plan_or_launches_model(tmp_path):
    s = ResearchService.create(
        tmp_path / "study", "Shadow task", scientific_taste={"mode": "shadow"}
    )
    (s.work / "diffusion.py").write_text(demo.CALCULATION)
    register(s)
    row = search(s)
    before = durable_signature(s)
    choice = s.taste("select", dict(search=row["search_id"], reason="Shadow-only advice"))
    assert choice["plan"]["id"] is None
    assert choice["mode"] == "shadow"
    assert not (s.root / "notebook").exists()
    assert durable_signature(s) == before
    assert not s._all("experiments")


def test_search_only_uses_original_question_note_without_ledger(tmp_path):
    s = ResearchService.create(
        tmp_path / "study", "Search-only task", scientific_taste={"mode": "active", "ledger": False}
    )
    (s.work / "diffusion.py").write_text(demo.CALCULATION)
    note = s.note("Which mechanism explains decay?", kind="question")
    register(s, target=note["id"])
    row = search(s, target=note["id"])
    assert row["recommended"] == "candidate_modes"
    assert s.taste("state")["counts"]["issues"] == 0
    with pytest.raises(ValueError, match="disabled"):
        s.taste("issue", dict(issue=demo.issue(), reason="Disabled ledger"))


def test_ledger_only_cannot_invoke_experiment_search(tmp_path):
    s = ResearchService.create(
        tmp_path / "study", "Ledger-only task", scientific_taste={"mode": "active", "search": False}
    )
    s.taste("issue", dict(issue=demo.issue(), reason="Core issue"))
    with pytest.raises(ValueError, match="disabled"):
        s.taste("mechanism", demo.mechanisms()[0])


def test_cli_lab_and_generated_client_share_the_same_api(service, tmp_path):
    s = service
    args = argparse.Namespace(
        campaign=s.root,
        state_dir=s.root / "supervisor",
        wall_seconds=300,
        instructions_file=tmp_path / "instructions.txt",
        backend="codex",
        model="mock-worker",
        judge_model="mock-reviewer",
        director_enabled=False,
    )
    args.instructions_file.write_text(s.manifest["operator_protocol"])
    sup = ResearchSupervisor(args)
    code = "import json\nfrom lab import lab\nprint(json.dumps(lab.taste('state')))"
    env = __import__("os").environ | {
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")
    }
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=s.work, env=env, text=True, capture_output=True
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["mode"] == "active"
    assert Lab(s.root).taste()["revision"] == 0
    assert "lab.taste" in sup._full_prompt()
    assert "scientific_taste" in sup.context_brief()


def test_director_sees_metadata_without_churn_and_reacts_to_native_work(service, tmp_path):
    args = argparse.Namespace(
        campaign=service.root,
        state_dir=service.root / "supervisor",
        wall_seconds=300,
        instructions_file=tmp_path / "instructions.txt",
        backend="codex",
        model="mock-worker",
        judge_model="mock-reviewer",
        director_enabled=True,
    )
    args.instructions_file.write_text(service.manifest["operator_protocol"])
    sup = ResearchSupervisor(args)
    initial = sup.director_packet()
    old = sup.director_strategy_signature(initial)
    sup.state["director_seen_records"] = initial["record_index"]
    service.taste("issue", dict(issue=demo.issue(), reason="Core issue"))
    changed = sup.director_packet()
    # Bookkeeping stays visible without causing another costly strategy call.
    # This is the event-driven policy: only new work/evidence/steering wakes it.
    assert sup.director_strategy_signature(changed) == old
    assert changed["evidence_changes"]["scientific_taste/versions"]
    assert "not Bayesian" in sup.director_prompt(changed)
    assert service.manifest["director_policy"]["interval_seconds"] == 300
    sup.state["director_seen_records"] = changed["record_index"]
    assert sup.director_packet()["evidence_changes"]["scientific_taste/versions"] == []
    run = service.analyze("diffusion.py", args=["2"], outputs=["result.json"], timeout=10)
    until = time.monotonic() + 10
    while time.monotonic() < until:
        actual = service.compare([run["id"]], {"amplitude": ["result.json", "amplitude"]})["rows"][
            0
        ]
        if actual["execution"] not in {"queued", "running"}:
            assert actual["execution"] == "succeeded"
            break
        time.sleep(0.025)
    else:
        pytest.fail("Native calculation did not finish")
    assert sup.director_strategy_signature(sup.director_packet()) != old


def test_bounded_context_prioritizes_unresolved_core_and_sync_is_idempotent(service):
    for i in range(10):
        row = demo.issue() | dict(
            issue_id=f"issue_{i}", question=f"Question {i}", priority="P2" if i else "P0"
        )
        service.taste("issue", dict(issue=row, reason="Initial registration"))
    brief = service.brief(max_bytes=4096)
    assert len(json.dumps(brief, ensure_ascii=False).encode()) <= 4096
    context = brief["scientific_taste"]
    assert context["issues"][0]["priority"] == "P0"
    assert context["omitted_issues"] > 0
    assert service.taste("sync")["changes"] == []
    assert service.taste("sync")["revision"] == 10


def test_independent_evaluation_has_explicit_denominators_and_unknowns(service):
    r = finish(service, selected(service))
    feedback(service, r)
    result = evaluate(service)
    assert result["explicit_competing_prediction_rate"]["value"] == 1
    assert result["effective_discrimination_rate"]["value"] is None
    assert result["effective_discrimination_rate"]["unknown"] == 1
    assert result["recommendation_adoption"]["value"] == 1
    assert result["gpt"]["additional_dedicated_calls"] == 0
    independent = evaluate(
        service,
        [
            dict(
                experiment=r["id"],
                evaluator="Separate human inspector",
                authority="independent_human",
                rationale="Inspected actual source, controls and both prospective amplitude ranges",
                effective_discrimination=True,
                necessary_controls_covered=True,
            )
        ],
    )
    assert independent["effective_discrimination_rate"]["value"] == 1
    assert independent["numerical_control_coverage"]["denominator"] == 1


def test_complete_end_to_end_with_explicit_mock_independent_review(tmp_path):
    result = demo.run_demo(tmp_path / "demo", mock_review=True)
    assert result["mock_review"]
    s = ResearchService(tmp_path / "demo")
    assert s.taste("state")["issues"][0]["status"] == "resolved"
    assert s.status()["scientific_completed"]
    assert result["evaluation"]["independent_review_pass_rate"]["value"] == 1


def test_resolution_uses_review_then_new_conflicting_review_reopens_core(tmp_path):

    demo.run_demo(tmp_path / "demo", mock_review=True)
    s = ResearchService(tmp_path / "demo")
    core = s.taste("get", dict(kind="issues", id="issue_decay"))
    assert core["status"] == "resolved"
    followup = demo.issue() | dict(
        issue_id="issue_followup",
        question="What is the applicability boundary?",
        priority="P1",
        dependencies=["issue_decay"],
    )
    s.taste("issue", dict(issue=followup, reason="Followup after independent closure"))
    assert "issue_followup" in s.taste("state")["ready"]
    experiment = s._all("experiments")[0]
    request = s.review(
        [experiment["id"]],
        "A later independent review finds a missing boundary control",
        disposition="unresolved",
    )
    s.record_verdict(
        request["id"],
        dict(
            claim_id="root",
            decision="needs_revision",
            disposition="unresolved",
            rationale="MOCK REVIEW ONLY: new independent evidence gap requires reopening",
            evidence_gaps=["Missing controlled boundary case"],
            next_test="Run the boundary case",
        ),
        packet_sha256=fingerprint(s.packet(s.review_body(request))),
    )
    before = s.taste("state")["revision"]
    s.taste("sync")
    reopened = s.taste("get", dict(kind="issues", id="issue_decay"))
    assert reopened["status"] == "open"
    assert request["id"] in reopened["review_refs"]
    assert len(reopened["revision_history"]) > len(core["revision_history"])
    assert "issue_followup" not in s.taste("state")["ready"]
    assert s.taste("sync")["changes"] == []
    assert s.taste("state")["revision"] == before + 1


def test_native_launch_and_resume_preserve_frozen_taste_configuration(tmp_path, monkeypatch):
    from conjecture_solver.study import configure_parser
    from conjecture_solver.study_launch import NativeStudyRequest, materialize_native, resume_native

    monkeypatch.setattr(
        "conjecture_solver.execution.require_execution_backend", lambda _: {"available": True}
    )
    request = NativeStudyRequest(
        hypothesis="Finite claim",
        campaign_id="taste-test",
        output_directory=str(tmp_path / "study"),
        backend="codex",
        model="mock",
        agent_executable=sys.executable,
        capability_directory="none",
        max_wall_seconds=300,
        scientific_taste={"mode": "active", "search": False},
    )
    plan = materialize_native(request)
    assert "--scientific-taste-config" in plan.argv
    path = Path(plan.argv[plan.argv.index("--scientific-taste-config") + 1])
    assert json.loads(path.read_text())["search"] is False
    assert resume_native(tmp_path / "study").request.scientific_taste.mode == "active"
    omitted = NativeStudyRequest.model_validate(
        {k: v for k, v in request.model_dump(mode="json").items() if k != "scientific_taste"}
    )
    assert materialize_native(omitted, resume=True).request.scientific_taste.search is False
    changed = request.model_copy(update={"scientific_taste": TasteConfig(mode="shadow")})
    with pytest.raises(ValueError, match="differs"):
        materialize_native(changed, resume=True)
    parser = argparse.ArgumentParser()
    configure_parser(parser)
    parsed = parser.parse_args(["--campaign", "test", "--scientific-taste-config", str(path)])
    assert parsed.scientific_taste_config == path
    with pytest.raises(ValueError, match="immutable"):
        ResearchService.create(tmp_path / "study", "Finite claim", scientific_taste={"mode": "off"})


def test_active_continuation_copies_only_historical_context_and_no_approval(service, tmp_path):
    from conjecture_solver.research_continuation import attach

    service.taste("issue", dict(issue=demo.issue(), reason="Core parent question"))
    child = ResearchService.create(
        tmp_path / "child", "Finite diffusion claim", scientific_taste={"mode": "active"}
    )
    attach(child, service.root)
    frozen = json.loads((child.root / "continuation_input/brief.json").read_text())
    assert frozen["scientific_taste_history"]["context"]["issues"][0]["issue_id"] == "issue_decay"
    assert child.taste("state")["counts"]["issues"] == 0
    assert not child.status()["completed"]


def test_duplicate_execution_is_filtered_unless_a_replication_is_justified(service):
    first = finish(service, selected(service))
    feedback(service, first)
    c = demo.candidate("candidate_replica")
    blocked = search(
        service,
        identifier="search_duplicate",
        candidates=[c],
        single_candidate_reason="One candidate",
    )
    assert blocked["recommended"] is None
    assert any("Duplicate completed" in reason for reason in blocked["ranking"][0]["reasons"])
    c["candidate_id"] = "candidate_replica_justified"
    c["replication_reason"] = (
        "Independent repeat measures execution and reproducibility variability"
    )
    permitted = search(
        service,
        identifier="search_replication",
        candidates=[c],
        single_candidate_reason="Repeat the controlled case",
    )
    assert permitted["recommended"] == c["candidate_id"]


def test_shadow_leaves_full_and_resumed_worker_prompts_byte_identical(tmp_path, monkeypatch):
    s = ResearchService.create(tmp_path / "study", "Original finite question")
    instructions = tmp_path / "instructions.txt"
    instructions.write_text("Original protocol")
    args = argparse.Namespace(
        campaign=s.root,
        state_dir=s.root / "supervisor",
        wall_seconds=300,
        instructions_file=instructions,
        backend="codex",
        model="mock",
        judge_model="mock-reviewer",
        director_enabled=False,
    )
    sup = ResearchSupervisor(args)
    monkeypatch.setattr("time.time", lambda: 100.0)
    baseline = sup.prompt()
    monkeypatch.setattr(sup.service, "taste_config", lambda: TasteConfig(mode="shadow"))
    sup.service.taste("issue", dict(issue=demo.issue(), reason="Isolated evaluation"))
    assert sup.prompt() == baseline
    sup.state["worker_cursor"] = "resumed-session"
    shadow = sup.prompt()
    monkeypatch.setattr(sup.service, "taste_config", lambda: TasteConfig(mode="off"))
    assert sup.prompt() == shadow


def test_evaluation_deduplicates_native_tokens_and_reports_terminal_duration(service):
    directory = service.root / "supervisor"
    directory.mkdir()
    put(
        directory / "state.json",
        dict(
            status="completed",
            started_at=100.0,
            updated_at=125.0,
            usage_by_thread={"native-thread": {"input_tokens": 40, "output_tokens": 10}},
        ),
    )
    metrics = evaluate(service)
    assert metrics["gpt"]["known_tokens"]["input_tokens"] == 40
    assert metrics["study_elapsed_seconds"] == 25
    assert metrics["gpt"]["incremental_worker_tokens"] is None


def test_baseline_competing_notes_and_fixed_independent_core_catalog_can_be_evaluated(tmp_path):
    s = ResearchService.create(
        tmp_path / "baseline",
        "Finite decay claim",
        execution_backend="process-cooperative",
        wall_seconds=120,
    )
    (s.work / "diffusion.py").write_text(demo.CALCULATION)
    plan = s.note(
        "Distinguish two decay mechanisms",
        kind="next_test",
        alternatives={
            "diffusion": "wave number squared decay",
            "damping": "wave number independent decay",
        },
    )
    choice = dict(
        run_arguments=dict(
            source="diffusion.py", args=["2"], outputs=["result.json"], plan=plan["id"]
        )
    )
    r = finish(s, choice)
    metrics = evaluate(
        s,
        dict(
            experiments=[],
            core_issues=[
                dict(
                    issue_id="original_core",
                    criterion="Answer the original finite decay question",
                    evaluator="Separate evaluator",
                    authority="independent_human",
                    resolved=False,
                )
            ],
        ),
    )
    assert metrics["explicit_competing_prediction_rate"]["value"] == 1
    assert metrics["core_issue_resolution_rate"]["denominator"] == 1
    assert metrics["core_issue_resolution_rate"]["value"] == 0
    assert not metrics["missing_ledger_warning"]
    assert r["status"] == "succeeded"


def test_shadow_feedback_is_observational_and_cannot_claim_adoption(tmp_path):
    s = ResearchService.create(
        tmp_path / "study",
        "Shadow comparison",
        execution_backend="process-cooperative",
        scientific_taste={"mode": "shadow"},
    )
    (s.work / "diffusion.py").write_text(demo.CALCULATION)
    register(s)
    row = search(s)
    choice = s.taste(
        "select", dict(search=row["search_id"], reason="Isolated prediction evaluation")
    )
    actual = finish(s, choice)
    before = durable_signature(s)
    result = feedback(s, actual)
    assert result["observational_shadow_match"]
    assert result["adopted"] is None
    assert [r["outcome"] for r in result["outcomes"]] == ["consistent", "conflicting"]
    assert durable_signature(s) == before
    metrics = evaluate(s)["recommendation_adoption"]
    assert metrics["denominator"] == 0 and metrics["unknown"] == 1
    assert not (s.root / "notebook").exists()


def test_time_flow_alone_can_expire_a_recommendation(service, monkeypatch):
    register(service)
    row = search(service)
    monkeypatch.setattr("time.time", lambda: service.manifest["deadline"] - 1)
    assert not service.taste("get", dict(kind="searches", id=row["search_id"]))["current"]
    with pytest.raises(ValueError, match="Stale"):
        service.taste("select", dict(search=row["search_id"], reason="Try expired time allowance"))


@pytest.mark.parametrize("configuration", [[], False, "active"])
def test_invalid_configuration_is_rejected_before_materializing_a_study(tmp_path, configuration):
    with pytest.raises(ValidationError):
        ResearchService.create(tmp_path / "bad", "Finite claim", scientific_taste=configuration)
    assert not (tmp_path / "bad").exists()


def test_reopening_a_prerequisite_invalidates_resolved_dependent_conclusions(tmp_path):
    demo.run_demo(tmp_path / "demo", mock_review=True)
    s = ResearchService(tmp_path / "demo")
    core = s.taste("get", dict(kind="issues", id="issue_decay"))
    dependent = {k: v for k, v in core.items() if k != "revision_history"}
    dependent.update(
        issue_id="issue_dependent",
        question="A conclusion requiring the original result",
        dependencies=["issue_decay"],
        related_hypotheses=[],
        candidate_plans=[],
    )
    s.taste(
        "issue", dict(issue=dependent, reason="Explicit dependent conclusion with review evidence")
    )
    assert s.taste("get", dict(kind="issues", id="issue_dependent"))["status"] == "resolved"
    core.pop("revision_history")
    core["status"] = "open"
    s.taste("issue", dict(issue=core, reason="New counterexample needs independent reassessment"))
    assert s.taste("get", dict(kind="issues", id="issue_dependent"))["status"] == "provisional"


def test_gpt_request_time_counts_reported_duration_once_and_preserves_unknowns(service):
    directory = service.root / "supervisor/turn-00001"
    directory.mkdir(parents=True)
    events = [
        dict(type="provider_request", request_id="request_1", status="started"),
        dict(
            type="provider_request",
            request_id="request_1",
            status="succeeded",
            seconds=2.5,
            usage={"input_tokens": 10, "output_tokens": 2},
        ),
        dict(type="provider_request", request_id="request_2", status="started"),
    ]
    (directory / "response.json").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    result = evaluate(service)["gpt"]
    assert result["measured_request_seconds"] == 2.5
    assert result["requests_without_duration"] == 1
    assert result["calls"] == 2
    assert result["requests_without_usage"] == 1
