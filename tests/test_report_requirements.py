"""Upstream wording and actual report routing; reviewer replies are scripted test doubles."""

import argparse
import ast
import json
import time
import zipfile
from pathlib import Path

import pytest

from conjecture_solver.research_finalization import ReportAssessment, ReportSnapshotChanged
from conjecture_solver.research_report_requirements import (
    OFFICIAL_REPORT_REVIEW,
    OFFICIAL_REPORT_WRITING,
    REPORT_ADDITIONS,
    REPORT_REVIEW_REQUIREMENTS,
    REPORT_WRITING_REQUIREMENTS,
)
from conjecture_solver.research_service import ResearchService
from conjecture_solver.research_supervisor import ResearchSupervisor
from tests.test_goal_exploration import problem


def normalized(text):
    return " ".join(text.split())


def test_official_requirements_match_the_pinned_v08_source():
    import conjecture_solver.research_finalization as module

    archive = Path(module.__file__).with_name("original_workflow") / "v0.8.0.zip"
    with zipfile.ZipFile(archive) as bundle:
        source = bundle.read("src/conjecture_solver/research_finalization.py").decode()
    tree = ast.parse(source)
    literals = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    draft = next(
        text for text in literals if text.startswith("Stop launching numerical simulations.")
    )
    start = draft.index("Include the question, actual findings,")
    end_marker = "Do not change the original question or invent a verdict to obtain completion."
    writing = draft[start : draft.index(end_marker) + len(end_marker)]
    review = next(
        text for text in literals if text.startswith("Independently assess this scientific REPORT")
    )
    review = review[: review.index("Return only JSON matching this schema:")]
    assert normalized(OFFICIAL_REPORT_WRITING) == normalized(writing)
    assert normalized(OFFICIAL_REPORT_REVIEW) == normalized(review)


def make_supervisor(tmp_path, policy):
    service = ResearchService.create(
        tmp_path / "study",
        "What does the bounded transport model establish?",
        completion_policy="explore",
        workflow_policy=policy,
        wall_seconds=600,
        report_reserve_seconds=120,
        execution_backend="process-cooperative",
        free_exploration={"hypothesis_scope": {"goal": "Periodic transport"}, "goal_scoring": True},
    )
    instruction = tmp_path / "instructions.txt"
    instruction.write_text(
        "Explain the model's conclusions and its limits using available evidence."
    )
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
    service = sup.service
    service.explore(
        "decompose",
        dict(
            operation="initial",
            main_proposition="Periodic transport explains the measured decay",
            rationale="Keep a bounded question separate from unrestricted causal attribution",
            subproblems=[problem("bounded", scope_refs=["goal"])],
            goal_criteria={
                "answer": dict(
                    description="Resolve the original transport question",
                    weight=1.0,
                    complete_when="A discriminating quantitative result "
                    "establishes the stated scope",
                )
            },
        ),
    )
    (service.work / "RESULTS.md").write_text(
        "The current material does not establish device-level causal attribution. "
        "The model assumes periodic geometry and known diffusivity, while the observed device "
        "does not supply those conditions. A matched mode-decay comparison would separate "
        "spatial transport from uniform damping; no result of that test is claimed here."
    )
    return sup


@pytest.mark.parametrize("policy", ["science_first", "reviewed"])
def test_upstream_three_field_review_accepts_bounded_report_without_goal_scoring(
    tmp_path, monkeypatch, policy
):
    sup = make_supervisor(tmp_path, policy)
    service = sup.service
    request = service.assess_report(
        reason="Assess the stated scientific limits and next discriminating test"
    )
    calls = []

    def launch(directory, prompt, **kwargs):
        calls.append(prompt)
        assert prompt.count(REPORT_REVIEW_REQUIREMENTS) == 1
        schema = json.loads(
            prompt.split("Return only JSON matching this schema:\n", 1)[1].split(
                "\nRead the frozen packet at:", 1
            )[0]
        )
        assert set(schema["properties"]) == {"decision", "summary", "issues"}
        assert "$defs" not in schema
        answer = {
            "decision": "accepted",
            "summary": "The bounded limitations are stated honestly.",
            "issues": [],
        }
        (directory / "response.json").write_text(
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {"type": "agent_message", "text": json.dumps(answer)},
                }
            )
            + "\n"
            + json.dumps({"type": "turn.completed", "usage": {}})
            + "\n"
        )
        return 0

    monkeypatch.setattr(sup, "launch", launch)
    sup.process_report_requests()
    row = service.report_assessment_status(request["id"])
    assert row["status"] == "resolved", row
    assert row["assessment"]["decision"] == "accepted"
    assert row["assessment"]["goal_assessment"] is None
    assert len(calls) == 1
    assert service.manifest["finalization_policy"]["compute_deadline"] > time.time()
    assert not service._all("reviews")
    assert not service.status()["scientific_completed"]


@pytest.mark.parametrize("policy", ["science_first", "reviewed"])
def test_report_author_has_one_policy_and_does_not_inherit_the_planner(
    tmp_path, monkeypatch, policy
):
    from tests.test_research_finalization import answer

    sup = make_supervisor(tmp_path, policy)
    guide = sup._full_prompt()
    assert guide.count(REPORT_WRITING_REQUIREMENTS) == 1
    monkeypatch.setattr(
        sup, "prompt", lambda: pytest.fail("Report drafting called the research planner")
    )
    prompt = sup._report_writing_prompt()
    assert prompt.count(REPORT_WRITING_REQUIREMENTS) == 1
    assert prompt.count(REPORT_ADDITIONS) == 1
    assert sup.service.manifest["hypothesis"] in prompt
    assert "macro decomposition ->" not in prompt
    assert "main_support, main_refutation" not in prompt

    def launch(directory, prompt, judge=False):
        if judge:
            assert REPORT_REVIEW_REQUIREMENTS in prompt
            answer(directory)
        else:
            assert prompt.count(REPORT_WRITING_REQUIREMENTS) == 1
        return 0

    monkeypatch.setattr(sup, "launch", launch)
    sup.finalize_report()
    assert sup.service.status()["finalization"]["report_status"] == "reviewed"


@pytest.mark.parametrize("policy", ["science_first", "reviewed"])
def test_report_review_binds_real_records_and_scope_without_requiring_optional_fields(
    tmp_path, monkeypatch, policy
):
    sup = make_supervisor(tmp_path, policy)
    _, packet = sup.service.freeze_report()
    verdict = ReportAssessment(decision="accepted", summary="Honest bounded findings", issues=[])
    monkeypatch.setattr(sup.service, "explore_revision", lambda: 999)
    sup._validate_goal_report_assessment(verdict, packet)
    original = sup.service.report_record_identity()
    monkeypatch.setattr(
        sup.service, "report_record_identity", lambda: {**original, "new_results": []}
    )
    with pytest.raises(ReportSnapshotChanged, match="Scientific results changed"):
        sup._validate_goal_report_assessment(verdict, packet)


def test_optional_goal_metadata_cannot_promote_a_scoped_report_to_a_root_answer(tmp_path):
    sup = make_supervisor(tmp_path, "science_first")
    _, packet = sup.service.freeze_report(target="bounded")
    verdict = ReportAssessment.from_response(dict(
        decision="accepted", summary="Bounded report", issues=[],
        goal_assessment=dict(
            answered=True,
            answer="The entire original goal is answered",
            coverage={"root": ["exp_invented"]},
            unresolved_questions=[],
            next_decomposition=[],
        ),
    ))
    sup._validate_goal_report_assessment(verdict, packet)
    assert verdict.goal_assessment is None
    assert not sup.service.exploration_report_current(packet)
    assert not sup.service.status()["completed"]
