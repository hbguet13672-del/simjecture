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
    (service.work / "calc.py").write_text(
        "import json, math\nfrom pathlib import Path\n"
        "Path('result.json').write_text(json.dumps({'ratio':math.sqrt(4)/4}))\n"
    )
    receipt = json.loads(run("direction_test", "calc.py", [], ["result.json"], 4.0))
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
