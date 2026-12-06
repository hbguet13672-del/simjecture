import argparse
import json
from pathlib import Path

import pytest

from conjecture_solver.research_service import ResearchService
from conjecture_solver.study import configure_parser
from conjecture_solver.study_launch import materialize_native, resume_native
from tests.test_artifact_policy_launch import request


def test_explicit_reviewed_exploration_retains_the_goal_constrained_planning_contract(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "conjecture_solver.execution.require_execution_backend", lambda _: {"available": True}
    )
    plan = materialize_native(request(
        tmp_path, completion_policy="explore", workflow_policy="reviewed"
    ))
    service = ResearchService(plan.output_directory)
    assert service.manifest["free_exploration"]["hypothesis_scope"]
    assert service.manifest["free_exploration"]["goal_execution_policy"] == "linked"
    assert service.manifest["free_exploration"]["allocation_policy"] == "discrimination_cycle"
    assert service.manifest["free_exploration"]["goal_scoring"]
    assert service.manifest["free_exploration"]["jump"]["enabled"]
    assert service.manifest["free_exploration"]["parallel_proof"]["enabled"]
    assert service.explore()["phase"] == "macro_decomposition"
    assert "--free-exploration-config" in plan.argv
    path = plan.argv[plan.argv.index("--free-exploration-config") + 1]
    assert json.loads(Path(path).read_text()) == service.manifest["free_exploration"]
    assert resume_native(service.root).request.free_exploration == plan.request.free_exploration
    inherited = materialize_native(
        request(tmp_path, completion_policy="explore", workflow_policy="reviewed"), resume=True
    )
    assert inherited.request.free_exploration == plan.request.free_exploration
    parser = argparse.ArgumentParser()
    configure_parser(parser)
    args = parser.parse_args(["--campaign", str(service.root), "--free-exploration-config", path])
    assert str(args.free_exploration_config) == path


def test_explicit_hypothesis_range_and_search_budgets_freeze_on_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "conjecture_solver.execution.require_execution_backend", lambda _: {"available": True}
    )
    config = dict(
        hypothesis_scope={"transport": "Periodic two-fluid model"},
        excluded=["Unknown instrument calibration"],
        max_experiments=7,
    )
    plan = materialize_native(
        request(tmp_path, completion_policy="explore", free_exploration=config)
    )
    assert plan.request.free_exploration.max_experiments == 7
    assert plan.request.free_exploration.excluded == ["Unknown instrument calibration"]
    with pytest.raises(ValueError, match="differs"):
        materialize_native(
            request(
                tmp_path,
                completion_policy="explore",
                free_exploration={**config, "max_experiments": 8},
            ),
            resume=True,
        )


def test_goal_exploration_cannot_disable_independent_scientific_director(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "conjecture_solver.execution.require_execution_backend", lambda _: {"available": True}
    )
    with pytest.raises(ValueError, match="independent Director"):
        materialize_native(request(
            tmp_path, completion_policy="explore", director_enabled=False,
            workflow_policy="reviewed",
        ))


def test_explicit_legacy_goal_policy_is_preserved_for_new_launch_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "conjecture_solver.execution.require_execution_backend", lambda _: {"available": True}
    )
    plan = materialize_native(
        request(
            tmp_path,
            completion_policy="explore",
            free_exploration=dict(
                hypothesis_scope={"goal": "The original question"}, goal_execution_policy="legacy"
            ),
        )
    )
    assert plan.request.free_exploration.goal_execution_policy == "legacy"
    assert (
        resume_native(plan.output_directory).request.free_exploration.goal_execution_policy
        == "legacy"
    )
