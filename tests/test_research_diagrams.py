"""Research maps group real receipts while preserving ownership and execution identity."""

import json
import time

import pytest

from conjecture_solver.claim_exploration import claim_explorations
from conjecture_solver.research_diagrams import configure_structure
from conjecture_solver.workspace_agent import agent_tools
from tests.test_claim_exploration import claims


def test_agent_chooses_brief_or_macro_and_groups_actual_receipts(tmp_path):
    s, repair, original, repaired, analysis = claims(tmp_path)
    before = {p: p.read_bytes() for p in (s.root / "experiments").glob("*.json")}
    first = s.exploration_map(
        mode="brief", claim=repair["id"], rationale="One case and its diagnostic analysis",
        nodes=[dict(id="compare", title="Check the repaired case",
                    experiments=[repaired["id"], analysis["id"]])],
    )
    view = claim_explorations(s)[repair["id"]]
    assert view["structure"] == dict(preference="auto", mode="brief", pending=False)
    assert len(view["nodes"]) == 2
    step = view["nodes"][1]
    assert step["evidence_refs"] == [repaired["id"], analysis["id"]]
    assert step["title"] == "Check the repaired case" and step["status"] == "succeeded"
    assert original["id"] not in str(view)
    nodes = [dict(id="mechanism", title="Resolve the arithmetic mechanism", kind="subproblem"),
             dict(id="compare", parent="mechanism", title="Check the repaired case",
                  experiments=[repaired["id"], analysis["id"]])]
    macro = s.exploration_map(mode="macro", claim=repair["id"], rationale="Two research levels",
                              nodes=nodes)
    assert macro["previous"] == first["id"]
    assert claim_explorations(s)[repair["id"]]["structure"]["mode"] == "macro"
    assert s.exploration_map(mode="macro", claim=repair["id"], rationale="Two research levels",
                             nodes=nodes)["id"] == macro["id"]
    assert all(p.read_bytes() == body for p, body in before.items())


def test_operator_choice_persists_and_takes_priority_over_agent(tmp_path):
    s, repair, _, repaired, _ = claims(tmp_path)
    configure_structure(s, "macro")
    assert s.exploration_map()["structure"] == "macro"
    with pytest.raises(ValueError, match="operator selected macro"):
        s.exploration_map(mode="brief", rationale="Simple", nodes=[dict(id="test", title="Test")])
    assert claim_explorations(s)["root"]["structure"]["pending"]
    s.exploration_map(
        mode="macro", claim=repair["id"], rationale="Requested decomposition",
        nodes=[dict(id="target", kind="subproblem", title="Test the repaired claim"),
               dict(id="test", parent="target", title="Run the specified case",
                    experiments=[repaired["id"]])],
    )
    configure_structure(s, "brief")
    view = claim_explorations(s)[repair["id"]]
    assert view["structure"] == dict(preference="brief", mode="brief", pending=False)
    assert len(view["nodes"]) == 2
    assert view["nodes"][1]["evidence_refs"] == [repaired["id"]]
    configure_structure(s, "auto")
    assert claim_explorations(s)[repair["id"]]["structure"]["mode"] == "macro"
    with pytest.raises(ValueError, match="Choose auto"):
        configure_structure(s, "invalid")


def test_map_rejects_cross_claim_evidence_missing_ids_and_cycles(tmp_path):
    s, repair, original, repaired, _ = claims(tmp_path)
    invalid = [
        [dict(id="test", title="Cross-claim", experiments=[original["id"]])],
        [dict(id="test", title="Missing receipt", experiments=["exp_missing"])],
        [dict(id="a", parent="b", title="A"), dict(id="b", parent="a", title="B")],
        [dict(id="a", parent="missing", title="Missing parent")],
        [dict(id="a", title="A"), dict(id="a", title="Duplicate")],
    ]
    for nodes in invalid:
        with pytest.raises(ValueError):
            s.exploration_map(mode="brief", claim=repair["id"], rationale="Invalid", nodes=nodes)
    assert s._all("exploration_diagrams") == []
    assert s._read("experiments", repaired["id"])["status"] == "succeeded"


def test_macro_override_retains_the_original_tree_over_an_older_brief_map(tmp_path):
    s, _, original, _, _ = claims(tmp_path)
    s.exploration_map(mode="brief", rationale="An earlier short view", nodes=[
        dict(id="summary", title="Original case", experiments=[original["id"]]),
    ])
    source = dict(nodes=[dict(id="root", kind="root", title="Goal"),
                         dict(id="macro:physics", parent="root", kind="subproblem",
                              title="Identify the mechanism")])
    configure_structure(s, "macro")
    view = claim_explorations(s, source)["root"]
    assert view["structure"] == dict(preference="macro", mode="macro", pending=False)
    assert any(n["id"] == "macro:physics" for n in view["nodes"])


@pytest.mark.parametrize("policy", ["answer", "explore"])
def test_native_worker_can_author_a_map_and_keeps_receipt_titles(tmp_path, policy):
    s, _, original, _, _ = claims(tmp_path, completion_policy=policy)
    tools = {tool.name: tool for tool in agent_tools(s.work, time.time() + 60)}
    if policy == "explore":
        assert "title" in tools["run_direction_probe"].inputs
        assert "title" in tools["analyze_research_data"].inputs
    result = json.loads(tools["record_exploration_map"](
        mode="brief", rationale="One original test",
        nodes=[dict(id="test", title="Check the original arithmetic claim",
                    experiments=[original["id"]])],
    ))
    assert result["mode"] == "brief"
    assert s.exploration_map()["diagram"]["id"] == result["id"]
