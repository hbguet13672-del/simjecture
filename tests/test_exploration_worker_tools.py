import json
import time

import pytest

from conjecture_solver.research_service import ResearchService
from conjecture_solver.workspace_agent import agent_tools


def test_native_worker_tools_share_plan_receipt_and_measured_output(tmp_path):
    pytest.importorskip("smolagents")
    from demos.scientific_taste.directed_exploration import GOAL, PROTOCOL, direction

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


def test_native_direction_schema_and_invalid_field_recovery(tmp_path):
    pytest.importorskip("smolagents")
    from smolagents.models import get_tool_json_schema

    from demos.scientific_taste.directed_exploration import GOAL, PROTOCOL, direction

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
