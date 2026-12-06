"""Real numerical receipts; reviewer responses are explicit scheduling test doubles."""

import argparse
import json
import time

import pytest

from conjecture_solver.local_advisor import WorkerAdvisor
from conjecture_solver.research_finalization import (
    ReportAssessment,
    ReportSnapshotChanged,
    default_report_reserve,
)
from conjecture_solver.research_policy import science_first
from conjecture_solver.research_report_requirements import REPORT_REVIEW_REQUIREMENTS
from conjecture_solver.research_service import ResearchService, put
from conjecture_solver.research_supervisor import ResearchSupervisor
from conjecture_solver.scientific_exploration import validate_goal_assessment
from conjecture_solver.scientific_workflow import ScientificWorkflow
from conjecture_solver.study_launch import materialize_native, resume_native
from tests.test_artifact_policy_launch import request

DIFFUSION = """import json, math
from pathlib import Path
n, steps, duration, diffusivity = 64, 4096, 0.2, 0.1
dx, dt = 1/n, duration/steps
mode = [math.sin(2*math.pi*j/n) for j in range(n)]
u = mode[:]
for _ in range(steps):
    u = [u[j] + diffusivity*dt/dx**2*(u[(j+1)%n]-2*u[j]+u[j-1]) for j in range(n)]
amplitude = 2/n*sum(x*y for x,y in zip(u, mode))
exact = math.exp(-diffusivity*(2*math.pi)**2*duration)
Path('result.json').write_text(json.dumps({'amplitude':amplitude,'exact':exact,
    'absolute_error':abs(amplitude-exact),'duration_s':duration}))
"""


def supervisor(tmp_path, **options):
    service = ResearchService.create(
        tmp_path / "study",
        "Determine periodic diffusion mode decay over 0.2 seconds",
        completion_policy="explore",
        wall_seconds=600,
        report_reserve_seconds=60,
        execution_backend="process-cooperative",
        free_exploration={"hypothesis_scope": {"diffusion": "Periodic diffusion"}},
        **options,
    )
    instruction = tmp_path / "instructions.txt"
    instruction.write_text("Use numerical results to assess mode decay and state the error.")
    sup = ResearchSupervisor(
        argparse.Namespace(
            campaign=service.root,
            state_dir=service.root / "supervisor",
            wall_seconds=600,
            instructions_file=instruction,
            backend="codex",
            model="test-worker",
            judge_model="test-reviewer",
            director_enabled=True,
            turn_seconds=60,
        )
    )
    (service.work / "diffusion.py").write_text(DIFFUSION)
    return sup


def complete(service, **options):
    row = service.run(
        "diffusion.py",
        outputs=["result.json"],
        timeout=15,
        measurements={"amplitude": ["result.json", "amplitude"]},
        **options,
    )
    until = time.monotonic() + 20
    while time.monotonic() < until:
        row = service._read("experiments", row["id"])
        if row["status"] not in {"queued", "running"}:
            assert row["status"] == "succeeded", row
            result = json.loads(
                (service.root / "experiments" / row["id"] / "workspace/result.json").read_text()
            )
            assert result["absolute_error"] < 0.001
            return row
        time.sleep(0.025)
    pytest.fail("The recorded diffusion experiment did not finish")


def assessment(experiment=None, *, answered=True):
    return ReportAssessment(
        decision="accepted",
        summary="The bounded diffusion result is reproducible.",
        issues=[],
        goal_assessment=dict(
            answered=answered,
            answer="Mode amplitude agrees with the periodic decay solution.",
            coverage={"root": [experiment]} if answered else {},
            unresolved_questions=[]
            if answered
            else ["The diffusivity of another material is unknown"],
            next_decomposition=[],
        ),
    )


def test_new_native_launch_prioritizes_science_and_freezes_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "conjecture_solver.execution.require_execution_backend", lambda _: {"available": True}
    )
    plan = materialize_native(
        request(tmp_path, completion_policy="explore", director_enabled=False)
    )
    service = ResearchService(plan.output_directory)
    assert science_first(service)
    config = service.manifest["free_exploration"]
    assert config["initial_breadth"] == 1
    assert config["goal_execution_policy"] == "legacy"
    assert config["allocation_policy"] == "legacy"
    assert not any(
        (
            config["goal_scoring"],
            config["jump"]["enabled"],
            config["parallel_proof"]["enabled"],
            service.manifest["global_goal_review"]["enabled"],
        )
    )
    assert default_report_reserve(1200, streamlined=True) == 120
    assert default_report_reserve(14400, streamlined=True) == 300
    assert resume_native(service.root).request.workflow_policy == "science_first"
    with pytest.raises(ValueError, match="immutable"):
        ResearchService.create(
            service.root, service.manifest["hypothesis"], workflow_policy="reviewed"
        )


def test_simulation_runs_without_tree_method_or_jump_audit(tmp_path):
    sup = supervisor(tmp_path)
    service = sup.service
    service.manifest.update(methods_required=True, method_review_scope="study")
    put(service.root / "research.json", service.manifest)
    row = complete(service)
    assert row.get("plan") is None and "jump_execution" not in row
    tree = service.explore()
    assert not tree["free_exploration"]["decomposition_history"]
    assert row["id"] in tree["nodes"][0]["evidence_refs"]
    assert tree["phase"] == "investigate"
    assert service._all("methods") == []
    assert service._all("director") == []


def test_one_report_review_can_finish_without_branch_claim_approvals(tmp_path, monkeypatch):
    sup = supervisor(tmp_path)
    service = sup.service
    experiment = complete(service, stage="exploration")["id"]
    (service.work / "RESULTS.md").write_text(
        "The periodic diffusion mode decays over 0.2 s. "
        f"Numerical amplitude differs from the analytic value by less than 0.001 ({experiment}). "
        "This is an exploratory check in the tested regime, without a new empirical material claim."
    )
    row = service.assess_report(reason="Check the numerical result and its scientific scope")
    assert service.explore()["handoff_request"] is None
    assert service.explore()["delivery"]["results"][0]["experiment"] == experiment
    calls = []

    def launch(directory, prompt, **kwargs):
        calls.append((directory, kwargs))
        assert REPORT_REVIEW_REQUIREMENTS in prompt
        verdict = assessment(experiment).model_dump(mode="json")
        (directory / "response.json").write_text(
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {"type": "agent_message", "text": json.dumps(verdict)},
                }
            )
            + "\n"
            + json.dumps({"type": "turn.completed", "usage": {}})
            + "\n"
        )
        return 0

    monkeypatch.setattr(sup, "launch", launch)
    sup.process_report_requests()
    reviewed = service.report_assessment_status(row["id"])
    assert reviewed["status"] == "resolved", reviewed
    assert reviewed["assessment"]["decision"] == "accepted"
    assert sup.publish_completion(service.status())
    assert len(calls) == 1
    assert service.campaign_closeout()["status"] == "closed"
    assert service._all("reviews") == []  # Report review never fabricates formal claim verdicts.
    assert service._all("director") == []
    assert service._read("experiments", experiment)["stage"] == "exploration"


def test_coverage_reuses_real_results_across_subproblems_but_rejects_invented_refs(tmp_path):
    sup = supervisor(tmp_path)
    experiment = complete(sup.service)["id"]
    goal = assessment(experiment).goal_assessment.model_dump(mode="json")
    goal["coverage"] = {"spatial": [experiment], "temporal": [experiment]}
    assert validate_goal_assessment(
        sup.service, {}, dict(decision="accept", goal_assessment=goal)
    ).answered
    goal["coverage"]["temporal"] = ["exp_nonexistent"]
    with pytest.raises(ValueError, match="actual results"):
        validate_goal_assessment(sup.service, {}, dict(decision="accept", goal_assessment=goal))


def test_actual_exploratory_results_can_be_adjudicated_without_a_procedural_rerun(tmp_path):
    sup = supervisor(tmp_path)
    row = complete(sup.service, stage="exploration")
    request = sup.service.review(
        [row["id"]],
        "The bounded numerical decay matches the specified equation.",
        disposition="supported",
        challenge={
            "strategy": "Compare with the exact periodic solution",
            "experiments": [row["id"]],
            "outcome": "The computed amplitude error is below the stated tolerance",
        },
    )
    packet = sup.service.packet(sup.service.review_body(request))
    assert packet["workflow_policy"] == "science_first"
    assert packet["experiments"][0]["record"]["stage"] == "exploration"
    assert len(sup.service._all("experiments")) == 1


def test_unresolved_report_does_not_force_redecomposition_or_consume_the_remaining_budget(tmp_path):
    sup = supervisor(tmp_path)
    assert (
        validate_goal_assessment(
            sup.service,
            {},
            dict(
                decision="accept",
                goal_assessment=assessment(answered=False).goal_assessment.model_dump(mode="json"),
            ),
        ).answered
        is False
    )
    complete(sup.service)
    (sup.service.work / "RESULTS.md").write_text(
        "Bounded numerical findings; material parameters remain unknown."
    )
    sup.service.freeze_report()
    assert not sup.finalization_due()
    complete(sup.service, key="followup_after_report_feedback")


def test_tree_bookkeeping_does_not_invalidate_review_but_new_results_do(tmp_path, monkeypatch):
    sup = supervisor(tmp_path)
    experiment = complete(sup.service)["id"]
    (sup.service.work / "RESULTS.md").write_text(
        "The computed decay agrees within the recorded error."
    )
    _, packet = sup.service.freeze_report()
    monkeypatch.setattr(sup.service, "explore_revision", lambda: 999)
    sup._validate_goal_report_assessment(assessment(experiment), packet)
    assert sup.service.exploration_report_current(packet)
    complete(sup.service, key="new_scientific_evidence")
    with pytest.raises(ReportSnapshotChanged, match="Scientific results changed"):
        sup._validate_goal_report_assessment(assessment(experiment), packet)
    assert not sup.service.exploration_report_current(packet)


def test_planning_calls_are_absent_and_explicit_local_advisor_remains_available(
    tmp_path, monkeypatch,
):
    sup = supervisor(
        tmp_path,
        scientific_taste={
            "mode": "active",
            "local_advisor": "active",
            "extensions": {"context": "active"},
        },
    )
    assert (
        ScientificWorkflow.native(
            sup.service.work, {}, "test", time.time() + 60, lambda *a, **k: None
        )
        is None
    )
    advisor = WorkerAdvisor.for_study(sup.service.work, time.time() + 60, lambda *a, **k: None)
    assert advisor is not None and advisor.mode == "active"
    monkeypatch.setattr(
        sup, "launch", lambda *a, **k: pytest.fail("Unexpected administrative model call")
    )
    for index in range(3):
        complete(sup.service, key=str(index))
    sup.maintain_journal()
    assert len(list((sup.service.root / "journal/attempts").glob("*.json"))) == 3
    assert not sup.state.get("journal_summary_count")
    sup.state["last_director_at"] = 0
    assert not sup.run_director()
    assert (
        "Planning trees, portfolios, forecasts, scores and reflection records are optional"
        in sup.prompt()
    )


def test_director_still_responds_to_requested_scientific_help(tmp_path, monkeypatch):
    from tests.test_research_helpers import director_response

    sup = supervisor(tmp_path)
    item = sup.service.request_help(
        "Which numerical error could change this decay conclusion?",
        success_criteria="Identify a useful calculation or an explicit scientific limit",
        context="The next test should resolve a material uncertainty in the decay estimate.",
        files=["diffusion.py"],
    )
    calls = []

    def launch(directory, prompt, **kwargs):
        calls.append(prompt)
        assert "on-demand" in prompt
        return director_response(
            directory,
            {
                "help_replies": [
                    {
                        "request": item["id"],
                        "advice": "Compare a second grid when its amplitude error "
                        "could change the conclusion.",
                    }
                ]
            },
        )

    monkeypatch.setattr(sup, "launch", launch)
    sup.run_director()
    assert len(calls) == 1
    assert sup.service.help_status(item["id"])["status"] == "resolved"
    sup.state["last_director_at"] = 0
    assert not sup.run_director()
    assert len(calls) == 1


def test_native_tool_runs_a_standalone_simulation_with_no_direction(tmp_path):
    pytest.importorskip("smolagents")
    from conjecture_solver.workspace_agent import agent_tools

    sup = supervisor(tmp_path)
    tools = {tool.name: tool for tool in agent_tools(sup.service.work, time.time() + 60)}
    receipt = json.loads(
        tools["run_direction_probe"].forward(
            None,
            "diffusion.py",
            [],
            ["result.json"],
            15.0,
        )
    )
    assert receipt.get("plan") is None and receipt.get("commitment") is None
    until = time.monotonic() + 20
    while time.monotonic() < until:
        row = sup.service._read("experiments", receipt["id"])
        if row["status"] not in {"queued", "running"}:
            assert row["status"] == "succeeded", row
            return
        time.sleep(0.025)
    pytest.fail("Standalone native simulation did not finish")


def test_scientific_commitments_and_explicit_operator_method_requirements_still_apply(tmp_path):
    sup = supervisor(tmp_path)
    service = sup.service
    commitment = service.commit(
        "Periodic diffusion obeys the tested amplitude tolerance",
        source="diffusion.py",
        cases=[[]],
        acceptance="Absolute amplitude error is below 0.001",
        rationale="Check the mode-decay approximation with a fresh numerical trajectory",
    )
    with pytest.raises(ValueError, match="prospective commitment"):
        service.run(
            "diffusion.py", args=["changed"], outputs=["result.json"], commitment=commitment["id"]
        )
    service.freeze_requirements({"require_method_review": True})
    with pytest.raises(ValueError, match="Submit lab.method"):
        service.run("diffusion.py", outputs=["result.json"])


def test_historical_studies_keep_their_saved_reviewed_contract(tmp_path):
    sup = supervisor(tmp_path, workflow_policy="reviewed")
    manifest = dict(sup.service.manifest)
    manifest.pop("workflow_policy")
    put(sup.service.root / "research.json", manifest)
    restored = ResearchService(sup.service.root)
    assert not science_first(restored)
    with pytest.raises(ValueError, match="Decompose"):
        restored.run("diffusion.py", outputs=["result.json"])
