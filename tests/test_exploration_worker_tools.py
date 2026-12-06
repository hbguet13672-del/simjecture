import json
import time

import pytest

from conjecture_solver.research_service import ResearchService
from conjecture_solver.workspace_agent import agent_tools


def test_native_worker_tools_share_plan_receipt_and_measured_output(tmp_path):
    pytest.importorskip("smolagents")
    from development.harness.fixtures.scientific_taste.directed_exploration import (
        GOAL,
        PROTOCOL,
        direction,
    )

    service = ResearchService.create(
        tmp_path,
        GOAL,
        wall_seconds=60,
        completion_policy="explore",
        execution_backend="process-cooperative",
    )
    service.freeze_protocol(PROTOCOL)
    tools = {tool.name: tool for tool in agent_tools(service.work, time.time() + 60)}
    act = tools["research_direction"].forward
    run = tools["run_direction_probe"].forward
    proposal = direction(
        "direction_test",
        "root",
        "Check measurement sensitivity",
        5,
        "Compare a low-amplitude control with the measurement resolution",
        0.0005,
        0.6,
        [],
    )
    assert (
        "goal_link"
        in json.loads(act("schema", {"action": "propose"}))["$defs"]["Direction"]["properties"]
    )
    act("propose", {"directions": [proposal]})
    with pytest.raises(ValueError, match="Select"):
        run("direction_test", "calc.py", [], ["result.json"], 4.0)
    selected = json.loads(act("select", {"direction": "direction_test", "reason": "Control"}))
    (service.work / "measurement.json").write_text('{"amplitude": 4}')
    (service.work / "calc.py").write_text(
        "import json, math\nfrom pathlib import Path\n"
        "value = json.loads(Path('measurement.json').read_text())['amplitude']\n"
        "Path('result.json').write_text(json.dumps({'ratio':math.sqrt(value)/4}))\n"
    )
    receipt = json.loads(
        run("direction_test", "calc.py", [], ["result.json"], 4.0, inputs=["measurement.json"])
    )
    assert receipt["plan"] == selected["plan"]
    assert receipt.get("stage", "evidence") == "evidence"
    with pytest.raises(ValueError, match="stage must"):
        run(
            "direction_test",
            "calc.py",
            [],
            ["result.json"],
            4.0,
            inputs=["measurement.json"],
            stage="invalid",
        )
    end = time.monotonic() + 8
    while True:
        result = json.loads(
            act(
                "measure",
                {
                    "experiment": receipt["id"],
                    "metrics": {"ratio": ["result.json", "ratio"]},
                },
            )
        )["rows"][0]
        if result["execution"] not in {"running", "queued"}:
            break
        if time.monotonic() >= end:
            pytest.fail("Worker experiment did not finish in time")
        time.sleep(0.05)
    assert result["metrics"]["ratio"]["value"] == 0.5
    tree = json.loads(act("observe", {"direction": "direction_test", "experiment": receipt["id"]}))
    assert tree["nodes"][-1]["evidence_refs"] == [receipt["id"]]
    restarted = ResearchService(tmp_path)
    assert restarted.measurement_context()[0]["values"]["ratio"] == 0.5
    assert tree["nodes"][-1]["observations"][0]["observed_metrics"]["ratio"] == 0.5
    (restarted.work / "RESULTS.md").write_text("Measured ratio 0.5.")
    frozen, packet = restarted.freeze_report()
    cell = packet["recorded_measurements"][0]["metrics"]["ratio"]
    assert cell["value"] == 0.5 and cell["registration"] == "post_execution"
    assert cell["sha256"] == result["metrics"]["ratio"]["sha256"]
    output = tmp_path / "experiments" / receipt["id"] / "workspace" / "result.json"
    output.write_text('{"ratio": 12}')
    current, changed = restarted.freeze_report()
    assert current != frozen
    assert changed["recorded_measurements"][0]["status"] == "unavailable"


def test_diagnostic_python_survives_context_reset_and_report_freeze(tmp_path):
    pytest.importorskip("smolagents")
    from .test_autonomous_exploration import direction

    service = ResearchService.create(
        tmp_path,
        "Measure a coordinate drift",
        workflow_policy="reviewed",
        wall_seconds=90,
        completion_policy="explore",
        execution_backend="process-cooperative",
    )
    service.freeze_protocol("Compare matched-time positions and report diagnostic limits.")
    tools = {tool.name: tool for tool in agent_tools(service.work, time.time() + 60)}
    analyze = tools["analyze_research_data"].forward
    act = tools["research_direction"].forward
    (service.work / "positions.json").write_text("[-2, 0, 5]")
    (service.work / "fit.py").write_text(
        "import json, statistics\nfrom pathlib import Path\n"
        "x = json.loads(Path('positions.json').read_text())\n"
        "Path('result.json').write_text(json.dumps({'mean': statistics.mean(x)}))\n"
    )
    params = dict(
        source="fit.py",
        inputs=["positions.json"],
        outputs=["result.json"],
        measurements={"mean_mm": ["result.json", "mean"]},
    )
    with pytest.raises(ValueError, match="Select"):
        analyze(**params, direction="fit")
    act("propose", {"directions": [direction("fit")]})
    selected = json.loads(act("select", {"direction": "fit", "reason": "Compare positions"}))
    receipt = json.loads(analyze(**params, direction="fit"))
    assert receipt["id"] == json.loads(analyze(**params, direction="fit"))["id"]
    assert receipt["plan"] == selected["plan"]
    assert receipt["stage"] == "exploration" and receipt["purpose"] == "diagnostic"
    until = time.monotonic() + 8
    while service._read("experiments", receipt["id"])["status"] in {"queued", "running"}:
        if time.monotonic() >= until:
            pytest.fail("Python postprocessing did not finish")
        time.sleep(0.05)
    restarted = ResearchService(tmp_path)
    tree = restarted.explore("checkpoint")
    (observation,) = tree["nodes"][1]["observations"]
    assert observation["status"] == "checked_diagnostic"
    assert observation["observed_metrics"] == {"mean_mm": 1}
    assert restarted.measurement_context() == [
        {"experiment": receipt["id"], "stage": "exploration", "values": {"mean_mm": 1}}
    ]
    from conjecture_solver.scientific_cognition import _knowledge_state

    state = _knowledge_state(restarted, {})
    (observed,) = state["observations"].values()
    assert observed["value"] == 1 and observed["qualification"] == "diagnostic"
    assert state["verified"] == state["splits"] == {}
    with pytest.raises(ValueError):
        restarted._taste_evidence([receipt["id"]], qualified=True)
    (service.work / "RESULTS.md").write_text("Diagnostic mean 1 mm. Cause unresolved.")
    _, packet = restarted.freeze_report()
    cell = packet["recorded_measurements"][0]["metrics"]["mean_mm"]
    assert cell["value"] == 1 and cell["path"] == "mean" and cell["sha256"]
    experiment = service.root / "experiments" / receipt["id"] / "workspace"
    (experiment / "result.json").write_text('{"mean": -10}')
    assert restarted.measurement_context() == []
    assert (
        restarted.explore("checkpoint")["nodes"][1]["observations"][0]["status"] == "inconclusive"
    )


def test_native_direction_schema_and_invalid_field_recovery(tmp_path):
    pytest.importorskip("smolagents")
    from smolagents.models import get_tool_json_schema

    from development.harness.fixtures.scientific_taste.directed_exploration import (
        GOAL,
        PROTOCOL,
        direction,
    )

    s = ResearchService.create(
        tmp_path, GOAL, completion_policy="explore", execution_backend="process-cooperative"
    )
    s.freeze_protocol(PROTOCOL)
    t = {tool.name: tool for tool in agent_tools(s.work, time.time() + 60)}
    tool = t["propose_research_direction"]
    schema = get_tool_json_schema(tool)["function"]["parameters"]["properties"]["direction"]
    assert set(schema["required"]) <= schema["properties"].keys()
    assert "outcomes" in schema["required"] and "decision_target" in schema["required"]
    outcomes = next(iter(schema["properties"]["outcomes"]["patternProperties"].values()))
    assert set(outcomes["required"]) == {"probability", "knowledge_value", "prediction", "decision"}
    assert "$ref" not in json.dumps(schema)
    candidate = direction("typed", "root", "Resolve amplitude", 10, "Compare timing", 0.03, 0.9, [])
    outcome = next(iter(candidate["outcomes"]))
    candidate["outcomes"][outcome]["probability"] = 1.5
    errors = json.loads(tool.forward(candidate))
    assert not errors["ok"] and errors["fields"][0]["field"] == f"outcomes.{outcome}.probability"
    assert [node["id"] for node in s.explore()["nodes"]] == ["root"]
    candidate["outcomes"][outcome]["probability"] = 0.5
    candidate["evidence_refs"] = ["pendulum_small_angle_theory", "pendulum_nonlinear_dynamics"]
    invalid_refs = json.loads(tool.forward(candidate))
    assert [e["field"] for e in invalid_refs["fields"]] == ["evidence_refs.0", "evidence_refs.1"]
    assert all("omit evidence_refs" in e["reason"] for e in invalid_refs["fields"])
    assert [node["id"] for node in s.explore()["nodes"]] == ["root"]
    del candidate["evidence_refs"]
    registered = json.loads(tool.forward(candidate))
    assert registered["ok"] and registered["direction"] == "typed"
    assert s.explore()["nodes"][1]["id"] == "typed"


@pytest.mark.parametrize("search_first", [True, False])
def test_direction_search_and_predictions_share_one_real_diffusion_receipt(tmp_path, search_first):
    from conjecture_solver.scientific_cognition import _knowledge_state

    from .test_autonomous_exploration import direction
    from .test_research_taste import demo, feedback, finish, register, search

    s = ResearchService.create(
        tmp_path,
        "Distinguish diffusion from damping",
        wall_seconds=180,
        completion_policy="explore",
        execution_backend="process-cooperative",
        scientific_taste={"mode": "active"},
    )
    s.freeze_protocol("Keep physical parameters fixed.")
    (s.work / "diffusion.py").write_text(demo.CALCULATION)
    register(s)
    candidate = demo.candidate()
    metrics = {"amplitude": ["result.json", "amplitude"], "alias": ["result.json", "amplitude"]}
    if search_first:
        search(s)
    s.explore(
        "propose",
        {
            "directions": [
                direction(
                    "modes",
                    test=candidate["operation"],
                    metrics=metrics,
                    issue_id="issue_decay",
                )
            ]
        },
    )
    selected = s.explore("select", {"direction": "modes", "reason": "Resolve wave-number scaling"})
    plan = selected["nodes"][1]["plan"]
    if not search_first:
        search(s)
        s.taste("select", {"search": "search_first", "reason": "Resolve wave-number scaling"})
    search_row = s._taste_load()["searches"]["search_first"]
    assert search_row["plan"] == plan
    assert search_row["selected"] == candidate["candidate_id"]
    receipt = finish(s, {"run_arguments": {**candidate["execution"], "plan": plan}})
    assert receipt["measurements"] == metrics
    # Older receipts predate the explicit measurements member. Recover the frozen
    # registration from the original selected direction on restart.
    if not search_first:
        from conjecture_solver.research_service import put

        receipt.pop("measurements")
        put(s.root / "experiments" / (receipt["id"] + ".json"), receipt)
        assert s.measurement_context()[0]["values"]["amplitude"] == pytest.approx(0.725892638682465)
    s.taste_checkpoint()
    assert receipt["id"] in s._taste_load()["issues"]["issue_decay"]["evidence_refs"]
    restarted = ResearchService(tmp_path)
    store = {}
    state = _knowledge_state(restarted, store)
    from conjecture_solver.scientific_cognition import director_frontier

    director = director_frontier(restarted, store, {"progress"})
    assert director["observation_count"] == director["prediction_splits"] == 1
    assert director["observations"][0]["value"] == pytest.approx(0.725892638682465)
    (observed,) = state["observations"].values()
    assert observed["value"] == pytest.approx(0.725892638682465)
    (split,) = state["splits"].values()
    assert split["matches"] == "mechanism_diffusion" and split["experiments"] == [receipt["id"]]
    assert state["verified"] == {}
    feedback(restarted, receipt)
    replay = _knowledge_state(restarted, {})
    assert replay["splits"] == state["splits"]
    assert len(replay["observations"]) == 1
    (tmp_path / "experiments" / receipt["id"] / "workspace" / "result.json").write_text("{}")
    changed = _knowledge_state(restarted, {})
    assert changed["splits"] == changed["observations"] == {}
