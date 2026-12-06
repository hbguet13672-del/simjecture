"""Check the offline decision fork against its retained experiment receipts."""

import json

from development.harness.fixtures.scientific_taste.directed_exploration import run


def test_example_ranks_two_distinct_children_and_records_only_the_chosen_one(tmp_path):
    report = run(tmp_path)
    fork = report["decision_at_fork"]
    tree = report["delivery"]
    children = {n["id"]: n for n in tree["nodes"] if n["parent"] == fork["parent"]}
    before = fork["candidate_ranking_before_selection"]
    assert len(tree["nodes"]) == 4
    assert {r["direction"] for r in before} == children.keys()
    assert len(children) == 2 and all(r["eligible"] for r in before)
    assert before[0]["direction"] == fork["selected"]
    assert before[0]["detectability_ratio"] >= 1
    assert before[1]["detectability_status"] == "unknown"
    assert before[1]["marginal_value"] is None
    selected, deferred = children[fork["selected"]], children[fork["deferred"]]
    assert selected["basis_refs"] == deferred["basis_refs"] == [fork["parent_receipt"]]
    assert selected["evidence_refs"] == [fork["result_receipt"]]
    assert deferred["evidence_refs"] == [] and deferred["plan"] is None
    assert selected["mechanism"] != deferred["mechanism"]
    assert deferred["status"] == "open" and fork["deferred_status"] == "not_executed"
    receipts = [json.loads(p.read_text()) for p in (tmp_path / "experiments").glob("*.json")]
    assert len(receipts) == 2 and all(r["status"] == "succeeded" for r in receipts)
    assert {tuple(r["binding"]["args"]) for r in receipts} == {("5",), ("32",)}
    assert not list((tmp_path / "reviews").glob("*.json"))
