"""Real local execution with synthetic reviewer decisions; no scientific-benefit claim."""

import time
from copy import deepcopy

import pytest

from conjecture_solver.research_service import ResearchService, fingerprint, put
from conjecture_solver.scientific_workflow import ScientificWorkflow
from tests.test_goal_exploration import problem, proposal


@pytest.fixture
def jump_study(tmp_path):
    s = ResearchService.create(
        tmp_path / "jump",
        "Identify the periodic transport mechanism",
        workflow_policy="reviewed",
        completion_policy="explore",
        wall_seconds=360,
        execution_backend="process-cooperative",
        free_exploration=dict(
            hypothesis_scope={"transport": "Periodic transport"},
            goal_scoring=True,
            goal_execution_policy="linked",
            widening_constant=4.0,
            jump=dict(enabled=True, contribution_threshold=0.75, success_probability_threshold=0.8),
        ),
        scientific_taste=dict(mode="active"),
    )
    s.freeze_protocol("Use the original physical domain and record actual amplitudes")
    s.freeze_requirements(dict(require_method_review=True))
    (s.work / "solver.py").write_text(
        "from pathlib import Path\nPath('result.json').write_text('{\"amplitude\":0.725}')\n"
    )
    s.explore(
        "decompose",
        dict(
            operation="initial",
            main_proposition="Diffusion governs the periodic mode decay in the tested domain",
            rationale="Separate observations from causes",
            subproblems=[problem("spatial"), problem("limits")],
            target_observables={"amplitude": dict(unit="1", definition="Mode amplitude")},
            goal_criteria={
                "observable": dict(
                    description="Measure the original observable",
                    weight=0.5,
                    complete_when="A controlled original-domain amplitude is measured",
                ),
                "cause": dict(
                    description="Discriminate the rival causes",
                    weight=0.5,
                    complete_when="One mechanism has a tested discriminating prediction",
                ),
            },
        ),
    )
    return s


def candidate(name="best", success=0.9, contribution=0.9, **kwargs):
    return proposal(
        name,
        contribution_kind="direct",
        jump_forecast=dict(
            goal_contribution=contribution,
            success_probability=success,
            criterion_refs=["observable", "cause"],
        ),
        **kwargs,
    )


def launch(s):
    s.explore("propose", {"directions": [candidate()]})
    chosen = s.explore("select", {"reason": "Execute the high-contribution experiment directly"})
    args = dict(outputs=["result.json"], plan=chosen["plan"], timeout=10.0)
    r = s.run("solver.py", **args)
    until = time.monotonic() + 10
    while time.monotonic() < until:
        record = s._read("experiments", r["id"])
        if record["status"] not in {"queued", "running"}:
            assert record["status"] == "succeeded", record
            s.queue_jump_reviews()
            return record, args
        time.sleep(0.025)
    pytest.fail("Jump execution did not finish")


def method_verdict(s, record, approved):
    audit = s.jump_review_status(record)
    m = s._read("methods", audit["method"])
    m.update(
        status="resolved",
        reviewed_at=time.time(),
        packet_sha256="test-double",
        verdict=dict(
            decision="continue" if approved else "revise",
            prerequisites=[] if approved else ["Resolve an actual numerical control gap"],
            evidence_requests=[],
            rationale="Synthetic independent method decision",
            next_action="Inspect the discriminating observation",
        ),
    )
    put(s.root / "methods" / (m["id"] + ".json"), m)


def test_real_jump_skips_pre_method_review_but_queues_exact_retrospective_evidence(jump_study):
    s = jump_study
    assert not s._all("methods")
    r, args = launch(s)
    assert (
        r.get("stage", "evidence") == "evidence"
        and r["jump_execution"]["forecast"]["success_probability"] == 0.9
    )
    assert s.run("solver.py", **args)["id"] == r["id"]  # retry never repeats the calculation
    assert len(s._all("experiments")) == len(s._all("methods")) == 1
    method = s._all("methods")[0]
    assert method["created_at"] >= r["finished_at"]
    assert method["retrospective_experiment"] == r["id"]
    assert method["binding"]["inputs"] == r["binding"]["inputs"]
    pending = s.explore("checkpoint")
    assert pending["free_exploration"]["jump"]["experiments"][0]["audit"]["status"] == "pending"
    from conjecture_solver.scientific_state import Journal

    state = Journal(s, "active").snapshot("autonomous_exploration")[1]
    assert state["evidence"][r["id"]]["status"] == "checked_diagnostic"
    with pytest.raises(ValueError, match="retrospective method review"):
        s.packet(
            dict(
                claim="root",
                experiments=[r["id"]],
                disposition="unresolved",
                conclusion="Inspect the actual observation",
            )
        )
    # Approval changes eligibility of the original receipt, never its stage or ID.
    s.explore(
        "score_goal",
        {
            "criterion_scores": {
                "observable": dict(
                    completion=0.5,
                    evidence_refs=[r["id"]],
                    finding="A measured scalar remains the same after method approval",
                )
            }
        },
    )
    method_verdict(s, r, True)
    after = s.explore("checkpoint")
    assert after["free_exploration"]["completion"]["provisional_score"] == 25.0
    packet = s.packet(
        dict(
            claim="root",
            experiments=[r["id"]],
            disposition="unresolved",
            conclusion="Inspect the actual observation",
        )
    )
    assert len(packet["experiments"]) == 1
    assert s._read("experiments", r["id"]).get("stage", "evidence") == "evidence"
    assert len(s._all("experiments")) == 1


def test_low_success_candidate_does_not_bypass_review_and_best_jump_skips_portfolio(jump_study):
    s = jump_study
    s.explore("propose", {"directions": [candidate(success=0.79)]})
    chosen = s.explore("select", {"reason": "Try the candidate below the jump threshold"})
    assert not next(r for r in chosen["ranking"] if r["direction"] == "best")["jump_eligible"]
    with pytest.raises(ValueError, match="Submit lab.method"):
        s.run("solver.py", outputs=["result.json"], plan=chosen["plan"])
    assert not s._all("experiments")


def test_best_qualifying_jump_is_selected_without_a_planning_model_call(jump_study):
    s = jump_study
    first = candidate()
    other = candidate(
        "other",
        success=0.81,
        contribution=0.95,
        mechanism="Boundary transport discriminates the competing causes",
        observable="Boundary response",
        test="Compare a domain-topology perturbation at matched physical time",
    )
    tree = s.explore("propose", {"directions": [other, first]})
    assert tree["recommended"] == "best"
    assert tree["free_exploration"]["jump"]["recommended"] == "best"
    flow = ScientificWorkflow(
        s, lambda *args: pytest.fail("No pre-jump planning call permitted"), time.time() + 30
    )
    assert flow.prepare_selection("best", novelty=True)["jump_ready"]
    assert not s._all("methods")


def test_goal_score_uses_actual_evidence_and_withdraws_rejected_jump(jump_study):
    s = jump_study
    zero = s.explore()["free_exploration"]["completion"]
    assert zero["provisional_score"] == zero["reviewed_score"] == 0
    with pytest.raises(ValueError, match="receipt-backed"):
        s.explore(
            "score_goal",
            {
                "criterion_scores": {
                    "observable": dict(
                        completion=1.0, evidence_refs=["exp_invented"], finding="No actual evidence"
                    )
                }
            },
        )
    r, _ = launch(s)
    rating = dict(
        completion=0.5,
        evidence_refs=[r["id"]],
        finding="One controlled scalar measured",
        remaining=["The competing cause still needs a matched contrast"],
    )
    tree = s.explore("score_goal", {"criterion_scores": {"observable": rating}})
    assert tree["free_exploration"]["completion"]["provisional_score"] == 25.0
    assert tree["free_exploration"]["completion"]["reviewed_score"] == 0
    method_verdict(s, r, False)
    tree = s.explore("checkpoint")
    assert tree["free_exploration"]["completion"]["provisional_score"] == 0
    assert tree["free_exploration"]["jump"]["experiments"][0]["audit"]["status"] == "rejected"


def test_independent_scores_are_separate_and_artifact_mutation_removes_credit(jump_study):
    s = jump_study
    r, _ = launch(s)
    method_verdict(s, r, True)
    s.explore("checkpoint")
    request = s.review(
        [r["id"]], "A synthetic review result for software testing", disposition="falsified"
    )
    packet = s.packet(s.review_body(request))
    s.record_verdict(
        request["id"],
        dict(
            claim_id="root",
            decision="approved",
            disposition="falsified",
            rationale="Synthetic reviewer confirms a limited original-goal observation",
            evidence_gaps=[],
            next_test=None,
            criterion_scores={
                "observable": dict(
                    completion=0.5,
                    evidence_refs=[r["id"]],
                    finding="Limited measured coverage, not full goal resolution",
                )
            },
        ),
        packet_sha256=fingerprint(packet),
    )
    tree = s.explore("checkpoint")
    assert tree["free_exploration"]["completion"]["reviewed_score"] == 25.0
    assert not tree["free_exploration"]["goal_answered"]
    (s.root / "experiments" / r["id"] / "workspace/result.json").write_text('{"amplitude":99}')
    assert s.explore("checkpoint")["free_exploration"]["completion"]["reviewed_score"] == 0


def test_macro_redecomposition_cannot_inflate_original_goal_weights(jump_study):
    s = jump_study
    original = deepcopy(s.explore()["free_exploration"]["decomposition"])
    payload = {
        k: original[k]
        for k in ["operation", "rationale", "subproblems", "target_observables", "goal_criteria"]
    }
    payload["operation"] = "reprioritize"
    payload["goal_criteria"]["observable"]["weight"] = 0.9
    payload["goal_criteria"]["cause"]["weight"] = 0.1
    with pytest.raises(ValueError, match="cannot change the original completion criteria"):
        s.explore("decompose", payload)


def test_failed_jump_still_gets_post_execution_review_and_no_completion_credit(jump_study):
    s = jump_study
    (s.work / "solver.py").write_text("raise RuntimeError('Actual instrument failure')\n")
    s.explore("propose", {"directions": [candidate()]})
    selected = s.explore("select", {"reason": "Try the high-impact experiment"})
    r = s.run("solver.py", outputs=["result.json"], plan=selected["plan"], timeout=5.0)
    until = time.monotonic() + 10
    while time.monotonic() < until:
        r = s._read("experiments", r["id"])
        if r["status"] not in {"queued", "running"}:
            break
        time.sleep(0.025)
    assert r["status"] == "failed"
    s.queue_jump_reviews()
    assert s._all("methods")[0]["retrospective_experiment"] == r["id"]
    assert s.explore("checkpoint")["free_exploration"]["completion"]["provisional_score"] == 0


def support_profile(experiment):
    def item(statement, rating):
        return dict(
            statement=statement,
            support=rating,
            argument="A result from the controlled execution",
            evidence_refs=[experiment],
            scope="The recorded periodic-domain calculation",
            limitations=["This fixture validates software, not scientific value"],
        )

    return dict(
        main_support=item("Limited support for the main mechanism", 0.2),
        main_refutation=item("A competing signature challenges the main mechanism", 0.7),
        comparable_goals=[
            dict(
                **item("A separately established scientific constraint", 0.8),
                comparable_value_reason="It answers an equally substantive transport question",
            )
        ],
        strongest_conclusion="A concrete constrained mechanism is the strongest result",
        evidence_adequacy=0.75,
    )


def test_three_evidence_lines_use_real_results_and_distinguish_comparable_goals(jump_study):
    s = jump_study
    r, _ = launch(s)
    profile = support_profile(r["id"])
    result = s.explore("score_goal", {"research_support": profile})
    support = result["free_exploration"]["completion"]["research_support"]
    assert support["main_proposition"].startswith("Diffusion governs")
    assert support["provisional"]["main_support"]["support"] == pytest.approx(0.2 / 0.9)
    assert support["provisional"]["main_refutation"]["support"] == pytest.approx(0.7 / 0.9)
    assert support["provisional"]["comparable_goals"][0]["support"] == 0.8
    assert support["reviewed"] is None
    assert not result["free_exploration"]["goal_answered"]
    forged = support_profile("exp_invented")
    with pytest.raises(ValueError, match="receipt-backed"):
        s.explore("score_goal", {"research_support": forged})
    method_verdict(s, r, False)
    support = s.explore("checkpoint")["free_exploration"]["completion"]["research_support"]
    assert support["provisional"] is None


def test_main_proposition_cannot_change_during_redecomposition(jump_study):
    s = jump_study
    original = s.explore()["free_exploration"]["decomposition"]
    from conjecture_solver.scientific_contracts import Decompose

    proposal = {k: original[k] for k in Decompose.model_fields if k in original}
    proposal.update(operation="reorganize", main_proposition="A different easier claim")
    with pytest.raises(ValueError, match="cannot change the original main proposition"):
        s.explore("decompose", proposal)


def test_support_and_refutation_are_complementary_and_missing_evidence_is_neutral():
    from conjecture_solver.scientific_contracts import ResearchSupport

    body = support_profile("exp_actual")
    one = ResearchSupport.model_validate(body)
    assert one.main_support.support + one.main_refutation.support == pytest.approx(1.0)
    body["main_support"]["support"] = 0.9
    stronger = ResearchSupport.model_validate(body)
    assert stronger.main_support.support > one.main_support.support
    assert stronger.main_refutation.support < one.main_refutation.support
    body["main_support"]["evidence_refs"] = []
    body["main_refutation"]["evidence_refs"] = []
    empty = ResearchSupport.model_validate(body)
    assert empty.main_support.support == empty.main_refutation.support == 0.5
    assert empty.evidence_adequacy == 0


def test_incomplete_review_keeps_empty_optional_evidence_and_comparable_goals(jump_study):
    s = jump_study
    r, _ = launch(s)
    method_verdict(s, r, True)
    request = s.review(
        [r["id"]], "A limited measured result requiring more evidence", disposition="falsified"
    )
    packet = s.packet(s.review_body(request))
    profile = support_profile(r["id"])
    profile["comparable_goals"] = []
    s.record_verdict(
        request["id"],
        dict(
            claim_id="root", decision="needs_revision", disposition="unresolved",
            rationale="The measured result does not yet resolve the original mechanism",
            evidence_gaps=["A decisive controlled contrast remains unmeasured"],
            next_test="Complete the controlled contrast",
            research_support=profile,
            criterion_scores={"cause": dict(completion=0.0, finding="No causal measurement yet")},
        ),
        packet_sha256=fingerprint(packet),
    )
    recorded = s._read("reviews", request["id"])
    assert recorded["status"] == "resolved"
    assert recorded["verdict"]["decision"] == "needs_revision"
    assert recorded["verdict"]["criterion_scores"]["cause"]["completion"] == 0
