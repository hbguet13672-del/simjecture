"""Interrupted work and independent reviews continue from durable, scoped state."""

import json

import pytest

from conjecture_solver import workspace_agent as wa
from conjecture_solver.research_service import put
from conjecture_solver.review_assets import freeze_file
from conjecture_solver.review_sessions import ReviewSession, review_binding
from conjecture_solver.workspace_sessions import load_session
from tests.test_research_finalization import answer, fixture
from tests.test_workspace_protocol import api as protocol_api
from tests.test_workspace_protocol import response


@pytest.fixture
def api():
    yield from protocol_api.__wrapped__()


def test_completed_tool_is_saved_before_next_provider_request(tmp_path, api, monkeypatch):
    url, requests, responses = api
    config = dict(model="local", base_url=url)
    session = tmp_path / "session"
    responses.extend([
        response(("write-result", "write_file", {"path": "result.txt", "content": "measured"})),
        response(("finish", "final_answer", {"answer": "done"})),
    ])
    original = wa.model_for
    observed = []

    def model_for(*args, **kwargs):
        model = original(*args, **kwargs)
        generate = model.generate

        def checkpoint_checked(*a, **kw):
            if requests:
                saved = load_session(session, config)
                assert (tmp_path / "result.txt").read_text() == "measured"
                assert any(m.get("tool_call_id") == "write-result" for m in saved["history"])
                assert saved["checkpoint"]["completed_tool_calls"] == 1
                observed.append(True)
            return generate(*a, **kw)

        model.generate = checkpoint_checked
        return model

    monkeypatch.setattr(wa, "model_for", model_for)
    assert wa.run_agent(
        "Save the result", tmp_path, config, session_dir=session, wall_seconds=30
    ) == "done"
    assert observed == [True]


def test_session_is_saved_before_interruptible_workflow_settlement(tmp_path, api, monkeypatch):
    from conjecture_solver.scientific_workflow import ScientificWorkflow

    url, _, responses = api
    config = dict(model="local", base_url=url)
    session = tmp_path / "session"
    responses.append(response(("finish", "final_answer", {"answer": "bounded result"})))

    class Workflow:
        def visibility(self, request):
            return request

        def observe_call(self, arguments):
            pass

        def settle(self):
            assert load_session(session, config)["history"]
            raise RuntimeError("housekeeping interrupted after the durable checkpoint")

    monkeypatch.setattr(ScientificWorkflow, "native", lambda *a, **kw: Workflow())
    with pytest.raises(RuntimeError, match="housekeeping interrupted"):
        wa.run_agent("Deliver", tmp_path, config, session_dir=session, wall_seconds=30)
    assert load_session(session, config)["history"]


def test_independent_report_reader_resumes_completed_asset_reads(tmp_path, api, monkeypatch):
    url, requests, responses = api
    config = dict(model="local", base_url=url)
    frozen = tmp_path / "report_reviews" / "immutable"
    frozen.mkdir(parents=True)
    (frozen / "packet.json").write_text('{"report_sha256":"fixed"}')
    source = tmp_path / "raw.txt"
    source.write_text("actual evidence")
    digest = freeze_file(tmp_path, source)["sha256"]
    turns = [tmp_path / "first", tmp_path / "retry"]
    for turn in turns:
        turn.mkdir()
        put(turn / "purpose.json", {"role": "report_reviewer", **review_binding(tmp_path, frozen)})
    responses.extend([
        response(("read-evidence", "read_review_asset", {"sha256": digest})),
        response(text='{"decision":"accepted"}'),
    ])
    original = wa.model_for

    def model_for(*args, **kwargs):
        model = original(*args, **kwargs)
        generate = model.generate

        def interrupted(*a, **kw):
            if requests:
                raise TimeoutError("simulated reviewer interruption")
            return generate(*a, **kw)

        model.generate = interrupted
        return model

    monkeypatch.setattr(wa, "model_for", model_for)
    with pytest.raises(TimeoutError, match="simulated reviewer interruption"):
        wa.run_agent("Assess the frozen report", tmp_path, config, judge=True,
                     review_root=tmp_path, turn_dir=turns[0], wall_seconds=30)
    monkeypatch.setattr(wa, "model_for", original)
    result = wa.run_agent("Assess the same report; updated time allowance", tmp_path, config,
                          judge=True, review_root=tmp_path, turn_dir=turns[1], wall_seconds=30)
    assert json.loads(result) == {"decision": "accepted"}
    assert len(requests) == 2
    assert requests[1]["messages"][-1]["tool_call_id"] == "read-evidence"
    assert "actual evidence" in requests[1]["messages"][-1]["content"]
    assert requests[1]["messages"][0]["content"].startswith("Assess the same report")


def test_review_checkpoint_rejects_changed_packet_and_other_provider(tmp_path):
    frozen = tmp_path / "report_reviews" / "same"
    frozen.mkdir(parents=True)
    put(frozen / "packet.json", {"identity": 1})
    turn = tmp_path / "turn"
    turn.mkdir()
    put(turn / "purpose.json", review_binding(tmp_path, frozen))
    config = dict(model="one", base_url="http://one.example")
    ReviewSession(tmp_path, turn, config).save([{"role": "user", "content": "private review"}])
    assert ReviewSession(tmp_path, turn, config).messages
    assert not ReviewSession(tmp_path, turn, config | {"model": "two"}).messages
    put(frozen / "packet.json", {"identity": 2})
    with pytest.raises(ValueError, match="packet changed"):
        ReviewSession(tmp_path, turn, config)


def test_report_review_uses_reserved_budget_and_shared_packet_identity(tmp_path, monkeypatch):
    sup = fixture(tmp_path)
    (sup.service.work / "RESULTS.md").write_text("A bounded report.")
    requested = sup.service.assess_report()
    allowances = []

    def launch(directory, prompt, judge=False):
        allowances.append(sup.launch_deadline)
        purpose = json.loads((directory / "purpose.json").read_text())
        assert purpose["review_packet"] == requested["packet"]
        assert purpose["review_packet_sha256"] == requested["packet_sha256"]
        answer(directory)
        return 0

    monkeypatch.setattr(sup, "launch", launch)
    import time

    started = time.time()
    sup.process_report_requests()
    assert allowances[0] - started > 180
    assert sup.service.report_assessment_status(requested["id"])["status"] == "resolved"


def test_goal_node_has_scoped_report_route_without_retrospective_commitment(tmp_path):
    from tests.test_goal_exploration import initialize, study

    service = study.__wrapped__(tmp_path)
    initialize(service)
    (service.work / "RESULTS.md").write_text("Conditional spatial finding with explicit limits.")
    scoped = service.assess_report(target="spatial")
    whole = service.assess_report()
    assert scoped["id"] != whole["id"]
    packet = json.loads((service.root / scoped["packet"]).read_text())
    assert packet["review_target"]["node"]["id"] == "spatial"
    assert not service.exploration_report_current(packet)
    assert not service._all("commitments")
    with pytest.raises(ValueError, match="goal node.*lab.assess_report"):
        service.review(["exp_example"], "Evaluate the bounded finding", claim="spatial",
                       disposition="unresolved")
    assert not service._all("reviews")


def test_diagnostic_replanning_requires_accumulation_and_elapsed_work(tmp_path):
    import time

    from conjecture_solver.scientific_exploration import FAMILY, _basis, _reframe_reasons
    from conjecture_solver.scientific_state import Journal
    from tests.test_goal_exploration import change_config, initialize, study

    service = study.__wrapped__(tmp_path)
    change_config(service, reframe_interval=3)
    initialize(service)
    state = Journal(service, "active").snapshot(FAMILY)[1]
    for i in range(3):
        state["evidence"][f"exp_diagnostic_{i}"] = {"status": "checked_diagnostic"}
    assert not _reframe_reasons(service, state)
    current = state["goal_search"]["decompositions"][-1]
    current["at"] = time.time() - 901
    assert any("goal bridge" in reason for reason in _reframe_reasons(service, state))
    assert _basis(state, ["exp_diagnostic_0"])
    current["diagnostics_at_revision"] = 3
    assert not _reframe_reasons(service, state)


def test_python_driver_dependency_failure_precedes_user_code(tmp_path):
    import subprocess
    import sys

    from conjecture_solver.python_preflight import checked_python_argv

    program = tmp_path / "driver.py"
    program.write_text(
        "from pathlib import Path\n"
        "Path('should-not-start').write_text('solver started')\n"
        "import simjecture_missing_dependency_for_test\n"
    )
    command = [sys.executable, *checked_python_argv(sys.executable, (str(program),))]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=10)
    assert result.returncode != 0 and "SIMJECTURE_RUNTIME_PREFLIGHT" in result.stderr
    assert not (tmp_path / "should-not-start").exists()


def test_python_preflight_preserves_optional_imports_local_modules_and_arguments(tmp_path):
    import subprocess
    import sys

    from conjecture_solver.python_preflight import checked_python_argv

    (tmp_path / "local_value.py").write_text("VALUE = 7\n")
    program = tmp_path / "driver.py"
    program.write_text(
        "import json, sys\nfrom local_value import VALUE\n"
        "try:\n    import simjecture_missing_optional_dependency\n"
        "except ImportError:\n    pass\n"
        "print(json.dumps([__name__, __file__, sys.argv, VALUE]))\n"
    )
    args = (str(program), "input with spaces")
    result = subprocess.run(
        [sys.executable, *checked_python_argv(sys.executable, args)],
        cwd=tmp_path, capture_output=True, text=True, timeout=10, check=True,
    )
    assert json.loads(result.stdout) == ["__main__", str(program), list(args), 7]
    assert checked_python_argv("/runtime/bin/athena", args) == args


def test_capability_checks_dependencies_in_the_selected_sandbox(tmp_path):
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from conjecture_solver.mvp_agent import BubblewrapSandbox, MVPAgentConfig

    sandbox = BubblewrapSandbox(
        tmp_path, MVPAgentConfig(execution_backend="process-cooperative", max_command_seconds=10)
    )
    runtime = Path(sys.base_prefix).resolve()
    python = Path(sys.executable).resolve()
    destination = "/opt/acs-capabilities/test-python"
    installed = SimpleNamespace(
        executable=python, runtime_root=runtime, container_root=destination,
        container_executable=destination + "/" + python.relative_to(runtime).as_posix(),
        read_only_mounts=(), device_paths=(), environment={}, assert_runtime_identity=lambda: None,
    )
    sandbox.capabilities = SimpleNamespace(get=lambda name: installed)
    source = tmp_path / "driver.py"
    source.write_text(
        "from pathlib import Path\nPath('solver-started').write_text('started')\n"
        "import simjecture_missing_selected_runtime_dependency\n"
    )
    result = sandbox.run_capability(
        "test-python", ("driver.py",), input_artifacts=(),
        program_path="driver.py", program_sha256=sandbox._file_sha256(source),
        timeout_seconds=10,
    )
    assert result.returncode != 0 and "SIMJECTURE_RUNTIME_PREFLIGHT" in result.stderr
    assert not (tmp_path / "solver-started").exists()
