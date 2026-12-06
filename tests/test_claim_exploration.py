"""Claim-specific views preserve recorded ownership without rewriting research history."""

from copy import deepcopy

from conjecture_solver.claim_exploration import claim_explorations
from conjecture_solver.research_service import ResearchService, fingerprint
from tests.test_research_service import completed


def claims(tmp_path, *, completion_policy="explore"):
    s = ResearchService.create(
        tmp_path / "study",
        "Every recorded arithmetic result equals five.",
        wall_seconds=300,
        completion_policy=completion_policy,
        execution_backend="process-cooperative",
    )
    (s.work / "calc.py").write_text(
        "from pathlib import Path\nPath('result.json').write_text('{\"value\":4}')\n"
    )
    original = completed(s)
    repair = s.commit(
        "The prospectively specified arithmetic case equals four.",
        source="calc.py",
        cases=[[]],
        acceptance="The recorded value equals four.",
        rationale="Restrict the statement to the explicitly tested case.",
    )
    repaired = completed(s, commitment=repair["id"])
    analysis = completed(
        s,
        args=["analyze"],
        parent_experiment=repaired["id"],
        purpose="diagnostic",
        stage="exploration",
    )
    return s, repair, original, repaired, analysis


def test_standalone_receipts_and_analyses_stay_with_their_committed_claim(tmp_path):
    s, repair, original, repaired, analysis = claims(tmp_path, completion_policy="answer")
    before = {
        p: p.read_bytes()
        for category in ("experiments", "commitments", "reviews")
        for p in (s.root / category).glob("*.json")
    }
    views = claim_explorations(s)
    assert set(views) == {"root", repair["id"]}
    assert views["root"]["nodes"][0]["evidence_refs"] == [original["id"]]
    child = views[repair["id"]]
    assert set(child["nodes"][0]["evidence_refs"]) == {repaired["id"], analysis["id"]}
    assert child["claim"]["parent"] == "root"
    nodes = {n["id"]: n for n in child["nodes"]}
    assert nodes["experiment:" + analysis["id"]]["parent"] == "experiment:" + repaired["id"]
    assert nodes["experiment:" + repaired["id"]]["title"] == "Numerical experiment 2"
    assert nodes["experiment:" + analysis["id"]]["title"] == "Data analysis 3"
    assert nodes["experiment:" + analysis["id"]]["program"]["source"] == "calc.py"
    assert original["id"] not in str(child)
    assert all(p.read_bytes() == body for p, body in before.items())


def test_directions_feedback_and_terminal_phase_are_scoped_without_mutating_source(tmp_path):
    s, repair, original, repaired, _ = claims(tmp_path)
    requests = [
        s.review(
            [record["id"]],
            "The finite test returns four.",
            claim=claim,
            challenge={
                "strategy": "Exhaustive arithmetic test",
                "experiments": [record["id"]],
                "outcome": "The specified case returns four",
            },
        )
        for claim, record in [("root", original), (repair["id"], repaired)]
    ]
    request = requests[1]
    s.record_verdict(
        requests[0]["id"],
        dict(
            claim_id="root",
            decision="approved",
            disposition="falsified",
            rationale="The recorded value four contradicts the original value five.",
            evidence_gaps=[],
            next_test=None,
        ),
        packet_sha256=fingerprint(s.packet(s.review_body(requests[0]))),
    )
    s.record_verdict(
        request["id"],
        dict(
            claim_id=repair["id"],
            decision="approved",
            disposition="supported",
            rationale="The fresh finite calculation matches the prospective commitment.",
            evidence_gaps=[],
            next_test=None,
        ),
        packet_sha256=fingerprint(s.packet(s.review_body(request))),
    )
    source = dict(
        phase="handoff",
        active="child-direction",
        plan="child-plan",
        delivery={"results": []},
        free_exploration={"goal": "Overall research objective"},
        nodes=[
            dict(id="root", kind="root", title="Original goal"),
            dict(id="macro:group", kind="subproblem", parent="root", title="Shared geometry"),
            dict(id="macro:unused", kind="subproblem", parent="root", title="Open question"),
            dict(
                id="original-direction",
                kind="direction",
                claim_id=None,
                parent="macro:group",
                title="Original test",
            ),
            dict(
                id="child-direction",
                kind="direction",
                claim_id=repair["id"],
                parent="macro:group",
                title="Prospective repair",
                evidence_refs=[original["id"], repaired["id"]],
                observations=[dict(experiment=r["id"]) for r in [original, repaired]],
                reviews=[dict(review=r["id"]) for r in requests],
                review_refs=[r["id"] for r in requests],
            ),
        ],
        review_feedback=[
            dict(review=r["id"], direction=d)
            for r, d in zip(requests, ["original-direction", "child-direction"], strict=True)
        ],
        events=[dict(record_id=r["id"], kind="experiment") for r in [original, repaired]],
    )
    before = deepcopy(source)
    views = claim_explorations(s, source)
    root, child = views["root"], views[repair["id"]]
    assert root["phase"] == "handoff" and root["plan"] is None
    assert {n["id"] for n in root["nodes"]} >= {"original-direction", "macro:unused"}
    assert "child-direction" not in {n["id"] for n in root["nodes"]}
    assert "macro:unused" not in {n["id"] for n in child["nodes"]}
    branch = next(n for n in child["nodes"] if n["id"] == "child-direction")
    assert branch["evidence_refs"] == [repaired["id"]]
    assert branch["observations"] == [dict(experiment=repaired["id"])]
    assert branch["review_refs"] == [request["id"]]
    assert child["review_feedback"] == [source["review_feedback"][1]]
    assert child["events"] == [source["events"][1]]
    assert child["disposition"] == "supported"
    assert "delivery" not in child and "free_exploration" not in child
    assert source == before


def test_experiment_names_use_explicit_intent_then_the_exact_linked_test_plan(tmp_path):
    s, repair, _, repaired, _ = claims(tmp_path)
    plan = s.note("Compare the arithmetic response to the changed input.", kind="next_test")
    unrelated = s.note("A plan for a different claim.", kind="next_test", claim=repair["id"])
    titled = completed(s, args=["titled"], key="internal-retry-04",
                       title="Test the response under changed inputs", plan=plan["id"])
    planned = completed(s, args=["planned"], key="internal-retry-05", plan=plan["id"])
    legacy = completed(s, args=["legacy"], purpose="comparison", plan=unrelated["id"])
    before = {p: p.read_bytes() for p in (s.root / "experiments").glob("*.json")}
    views = claim_explorations(s)
    nodes = {n["id"]: n for n in views["root"]["nodes"]}
    explicit = nodes["experiment:" + titled["id"]]
    assert explicit["title"] == titled["title"] and explicit["title_source"] == "record"
    assert explicit["program"] == dict(source="calc.py", args=["titled"], key="internal-retry-04")
    assert nodes["experiment:" + planned["id"]]["title"] == plan["statement"]
    assert nodes["experiment:" + planned["id"]]["title_source"] == "plan"
    assert nodes["experiment:" + legacy["id"]]["title"] == "Comparison experiment 6"
    assert repaired["id"] not in str(views["root"])
    assert all(p.read_bytes() == body for p, body in before.items())
