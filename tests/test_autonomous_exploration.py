"""Autonomous directions use the actual Lab, local experiment, and immutable study records."""

import time

import pytest

from conjecture_solver.autonomous_exploration import (
    exploration_checkpoint,
    exploration_command,
    exploration_tree,
    pending_exploration_interventions,
)
from conjecture_solver.research_continuation import deliver, submit
from conjecture_solver.research_service import Lab, ResearchService, fingerprint, put
from tests.test_research_taste import demo


@pytest.fixture
def study(tmp_path):
    service = ResearchService.create(
        tmp_path / "study",
        "Find experimentally accessible diffusion signatures",
        completion_policy="explore",
        wall_seconds=360,
        execution_backend="process-cooperative",
    )
    service.freeze_protocol("Use periodic boundary conditions and preserve the two-grid check.")
    (service.work / "solver.py").write_text(demo.CALCULATION)
    return service


def direction(name, **updates):
    row = dict(
        id=name,
        title="Mode decay at k=2",
        question="Can the instrument distinguish diffusion from damping?",
        mechanism="The diffusion decay rate scales with the square of the wave number",
        observable="Normalized mode amplitude",
        test="Compare k=2 amplitudes on two periodic grids",
        controls=["Fixed diffusivity and final time", "Repeat on two grids"],
        estimated_seconds=2.0,
        decision_target="Choose a spatial wave number for the next bench measurement",
        goal_link="The discriminating amplitude determines a measurable transport signature.",
        decision_relevance=0.8,
        distinctness="Vary the mode to distinguish two calibrated explanations",
        outcomes={
            "separated": dict(
                probability=0.5,
                knowledge_value=0.9,
                prediction="Amplitude below threshold",
                decision="Measure the second mode in the laboratory",
            ),
            "overlap": dict(
                probability=0.5,
                knowledge_value=0.4,
                prediction="Amplitude above threshold",
                decision="Improve amplitude resolution before selecting the next mode",
            ),
        },
    )
    return dict(row, **updates)


def invoke(s, action, **data):
    return exploration_command(s, action, data)


def receipt(s, plan):
    lab = Lab(s.root)
    started = lab.run("solver.py", args=["2"], outputs=["result.json"], plan=plan)
    until = time.monotonic() + 15
    while time.monotonic() < until:
        row = lab.compare([started["id"]], {"amplitude": ["result.json", "amplitude"]})["rows"][0]
        if row["execution"] == "succeeded":
            assert row["metrics"]["amplitude"]["value"] == pytest.approx(0.72589264, abs=1e-7)
            return started["id"]
        if row["execution"] not in {"queued", "running"}:
            pytest.fail(str(row))
        time.sleep(0.025)
    pytest.fail("Local diffusion experiment did not finish")


def handoff():
    return dict(
        summary="An amplitude observation and unresolved specificity remain.",
        open_questions=["Will laboratory noise obscure this signature?"],
        limitations=["This is a controlled simulation."],
    )


def test_fallback_handoff_identifies_an_unexecuted_human_test_without_claiming_a_result(study):
    from types import SimpleNamespace

    from conjecture_solver.research_finalization import ResearchFinalization

    trial = direction("measure_decay")
    invoke(study, "propose", directions=[trial])
    ResearchFinalization.retain_exploration_handoff(SimpleNamespace(service=study))
    delivered = exploration_tree(study)["delivery"]
    assert delivered["status"] == "no_verified_evidence"
    assert "Unexecuted proposal (measure_decay)" in delivered["summary"]
    assert trial["decision_target"] in delivered["summary"]
    assert delivered["results"] == []


def test_predictive_choice_bound_to_research_decision_and_budget(study):
    weak = direction(
        "tiny",
        resolution=dict(predicted_difference=0.01, measurement_resolution=0.4, unit="amplitude"),
    )
    good = direction(
        "observable",
        mechanism="An impulse perturbation broadens in time",
        observable="Impulse width",
        test="Measure the width response",
        resolution=dict(predicted_difference=0.4, measurement_resolution=0.1, unit="width"),
    )
    infeasible = direction(
        "expensive",
        mechanism="Alternative drift mechanism",
        observable="Drift",
        test="Track drift over a day",
        estimated_seconds=90000.0,
    )
    t = invoke(study, "propose", directions=[weak, good, infeasible])
    assert t["recommended"] == "observable" and t["stop_recommended"] is False
    rank = {r["direction"]: r for r in t["ranking"]}
    assert rank["tiny"]["detectability_ratio"] == pytest.approx(0.025)
    assert not rank["expensive"]["eligible"]
    chosen = invoke(study, "select", reason="Choose the observable alternative")
    assert chosen["active"] == "observable" and chosen["plan"].startswith("note_")
    assert exploration_tree(ResearchService(study.root))["plan"] == chosen["plan"]


def test_grounded_pivots_half_time_and_declared_limits(study):
    d = direction("initial", metrics={"mode_amplitude": ["result.json", "amplitude"]})
    invoke(study, "propose", directions=[d])
    with pytest.raises(ValueError, match="Additional root"):
        invoke(study, "propose", directions=[direction("out_of_scope")])
    t = invoke(study, "select", direction="initial", reason="Test an observable signature")
    with pytest.raises(ValueError, match="terminal receipt"):
        invoke(study, "observe", direction="initial", experiment="imaginary")
    eid = receipt(study, t["plan"])
    t = exploration_checkpoint(study)
    assert not t["stop_recommended"] and t["phase"] == "reflect_or_deliver"
    record = t["nodes"][1]["observations"][0]
    assert record["status"] == "checked_observation"
    assert record["observed_metrics"]["mode_amplitude"] == pytest.approx(0.72589264, abs=1e-7)
    invoke(
        study,
        "reflect",
        direction="initial",
        decision="pivot",
        finding="The modeled effect is narrower than measurement precision",
        next_question="Can an impulse width transducer resolve the change?",
        evidence_refs=[eid],
    )
    with pytest.raises(ValueError, match="Already reflected"):
        invoke(
            study,
            "reflect",
            direction="initial",
            finding="Same state in other words",
            next_question="What next?",
        )
    with pytest.raises(ValueError, match="parent"):
        invoke(study, "propose", directions=[direction("unsupported", parent="initial")])
    with pytest.raises(ValueError, match="Parameter variants"):
        invoke(
            study,
            "propose",
            directions=[
                direction(
                    "number_only",
                    parent="initial",
                    evidence_refs=[eid],
                    test="Compare k=3 amplitudes on two periodic grids",
                )
            ],
        )
    second = direction(
        "width",
        parent="initial",
        mechanism="Perturbation undergoes spatial broadening",
        observable="Peak response width",
        test="Fit a broadening kernel",
        evidence_refs=[eid],
    )
    invoke(study, "propose", directions=[second])
    moved = invoke(
        study,
        "select",
        direction="width",
        reason="Address precision constraints on the scalar mode",
    )
    assert any(
        e["kind"] == "pivot" and e["source"] == "initial" and e["target"] == "width"
        for e in moved["events"]
    )
    theory = dict(
        title="A provisional broadening law",
        mechanism="Diffusion separates spatial decay scales",
        domain="Periodic transport at fixed diffusivity",
        explained_observations={eid: "Mode decay is consistent"},
        rival_explanation="Uniform damping",
        discriminating_prediction="Rate scales as k squared",
        rival_prediction="Rate independent of k",
        falsifier="Precision-corrected rate stays fixed",
        validation_conditions=["Independent sensor with sufficient precision"],
    )
    final = invoke(study, "deliver", **handoff(), theory_candidate=theory)["delivery"]
    assert final["status"] == "intermediate_evidence" and final["results"][0]["experiment"] == eid
    assert final["theory_candidate"]["status"] == "candidate_requires_independent_prediction_test"
    assert final["report_review"]["status"] == "pending"
    with pytest.raises(ValueError, match="immutable"):
        invoke(study, "deliver", **dict(handoff(), summary="Everything is proven"))
    (study.root / "experiments" / eid / "workspace/result.json").write_text('{"amplitude":100}')
    changed = exploration_checkpoint(study)["delivery"]
    assert (
        changed["status"] == "no_verified_evidence"
        and changed["theory_candidate"]["status"] == "evidence_changed"
    )


def test_real_review_eligibility_and_an_unverified_claim_remains_an_observation(study):
    invoke(study, "propose", directions=[direction("test_decay")])
    plan = invoke(study, "select", reason="Prospectively test decay")["plan"]
    exp = receipt(study, plan)
    review = Lab(study.root).review(
        [exp],
        "Amplitude meets the specified analytic bound",
        challenge=dict(
            strategy="Try two grids",
            outcome="No convergence discrepancy exceeds tolerance",
            experiments=[exp],
        ),
    )
    assert not exploration_checkpoint(study)["nodes"][1]["review_refs"]
    # This unit test exercises the actual host adjudication path with a test verdict.
    study.record_verdict(
        review["id"],
        dict(
            claim_id="root",
            decision="approved",
            disposition="supported",
            rationale="TEST HOST ADJUDICATION: packet and opposing test were verified",
            evidence_gaps=[],
            next_test=None,
        ),
        packet_sha256=fingerprint(study.packet(study.review_body(review))),
    )
    current = invoke(study, "observe", direction="test_decay", experiment=exp, review=review["id"])
    assert current["nodes"][1]["review_refs"] == [review["id"]]
    result = invoke(study, "deliver", **handoff())["delivery"]
    assert (
        result["status"] == "independently_reviewed"
        and result["theory_status"] == "no_theory_claimed"
    )
    assert {r["kind"] for r in result["results"]} == {"intermediate_result", "supported_claim"}


def test_honest_empty_handoff_and_idempotency(study):
    payload = dict(
        summary="No feasible observational test is currently available",
        open_questions=["Improve sensor sensitivity"],
        limitations=["No admissible experiment receipt"],
    )
    a = exploration_command(study, "deliver", payload, key="finish", expected_revision=0)
    b = exploration_command(study, "deliver", payload, key="finish", expected_revision=0)
    assert (
        a == b
        and not b["delivery"]["results"]
        and b["delivery"]["status"] == "no_verified_evidence"
    )
    assert b["stop_recommended"]
    with pytest.raises(ValueError, match="different inputs"):
        exploration_command(study, "deliver", {**payload, "summary": "Different"}, key="finish")


def test_operator_guidance_links_but_does_not_approve_or_change_the_goal(study):
    invoke(study, "propose", directions=[direction("one")])
    msg = submit(
        study.root, "Investigate the impulse response too; retain the original periodic controls."
    )
    later = direction(
        "refocus",
        mechanism="Impulsive broadening",
        observable="Impulse width",
        test="Fit width in space",
        guidance_refs=[msg["id"]],
        scope_relation="contested_pivot",
    )
    t = invoke(study, "propose", directions=[later])
    assert t["director_review_needed"] == ["refocus"]
    assert any(e["kind"] == "operator_steer" and e["record_id"] == msg["id"] for e in t["events"])
    with pytest.raises(ValueError):
        invoke(study, "select", direction="refocus", reason="Try to approve my own redirection")
    rec = dict(
        id="director_test",
        decision="replan",
        created_at=time.time(),
        rationale="Replan to refocus within the original objective",
    )
    (study.root / "director").mkdir(exist_ok=True)
    put(study.root / "director" / "director_test.json", rec)
    final = invoke(
        study,
        "select",
        direction="refocus",
        reason="Follow independent strategy",
        director_ref=rec["id"],
    )
    assert final["active"] == "refocus" and final["goal"] == study.manifest["hypothesis"]


def test_prespecified_resolution_contrast_is_not_an_unbounded_parameter_sweep(study):
    first = direction("low")
    invoke(study, "propose", directions=[first])
    plan = invoke(study, "select", reason="Estimate the baseline signal")["plan"]
    eid = receipt(study, plan)
    comparison = dict(
        parameter="wave number: from 2 to 3",
        threshold="Amplitude change > 0.04",
        opposite_decisions="Schedule the k=3 response test or recalibrate the sensor",
    )
    new = dict(
        first,
        id="higher",
        parent="low",
        evidence_refs=[eid],
        discrimination_test=comparison,
        test=first["test"].replace("k=2", "k=3"),
    )
    tree = invoke(study, "propose", directions=[new])
    assert tree["recommended"] == "higher"
    with pytest.raises(ValueError, match="Existing direction|Repeated thresholds"):
        invoke(study, "propose", directions=[dict(new, id="duplicate")])
    repeated = dict(
        first,
        id="replicate",
        parent="low",
        replication_of=eid,
        replication_rationale="Repeat with an independently prepared solver build",
        evidence_refs=[eid],
    )
    tree = invoke(study, "propose", directions=[repeated])
    candidates = {row["direction"]: row for row in tree["ranking"]}
    assert candidates["replicate"]["eligible"]
    with pytest.raises(ValueError, match="without an existing replicate"):
        invoke(study, "propose", directions=[dict(repeated, id="again")])
    plan2 = invoke(study, "select", direction="replicate", reason="Check reproducibility")["plan"]
    second_receipt = receipt(study, plan2)
    with pytest.raises(ValueError, match="original parent receipt"):
        invoke(
            study,
            "propose",
            directions=[
                dict(
                    repeated,
                    id="chained",
                    parent="replicate",
                    replication_of=second_receipt,
                    evidence_refs=[second_receipt],
                )
            ],
        )


def test_report_approval_binds_current_handoff_and_can_become_stale(study):
    tree = invoke(study, "deliver", **handoff())
    assert tree["delivery"]["report_review"]["status"] == "pending"
    (study.work / "RESULTS.md").write_text(
        "No experiment met the criteria; retain the open measurement question."
    )
    request = Lab(study.root).assess_report()
    # Test-only host adjudication, following the native immutable packet path.
    request = study._read("report_requests", request["id"])
    request.update(
        status="resolved",
        resolved_at=time.time(),
        assessment=dict(
            decision="accepted", summary="Bounded report discloses its limits", issues=[]
        ),
    )
    put(study.root / "report_requests" / (request["id"] + ".json"), request)
    final = exploration_tree(study)["delivery"]
    assert (
        final["report_review"]["status"] == "accepted"
        and not final["pending_independent_report_review"]
    )
    assert (
        final["status"] == "no_verified_evidence" and final["theory_status"] == "no_theory_claimed"
    )
    (study.work / "RESULTS.md").write_text("Different report")
    assert exploration_tree(study)["delivery"]["report_review"]["status"] == "changed_since_review"


@pytest.mark.parametrize(
    ("decision", "next_action"),
    [
        ("adopt", "Add a fixed-damping comparison to the next experimental design."),
        ("clarify", "Which of the two available sensors should set the detection threshold?"),
        ("defer", "Reconsider when a calibration trace resolves the proposed amplitude change."),
    ],
)
def test_directed_guidance_has_an_immutable_decision_after_restart(study, decision, next_action):
    initial = invoke(study, "propose", directions=[direction("wave")])
    ordinary = submit(study.root, "[wave] This is a nonblocking planning suggestion.")
    assert not pending_exploration_interventions(study)
    message = submit(study.root, "Check sensor resolution.", mode="intervention", direction="wave")
    mid = exploration_tree(ResearchService(study.root))
    assert mid["revision"] == initial["revision"]
    assert mid["phase"] == "await_intervention_response" and not mid["stop_recommended"]
    assert mid["pending_interventions"] == [message["id"]]
    assert mid["interventions"][0]["direction"] == "wave"
    assert mid["interventions"][0]["delivered_at"] is None
    for action, payload in (
        ("select", {"reason": "Use the suggested test"}),
        ("deliver", handoff()),
    ):
        with pytest.raises(ValueError, match="pending operator intervention"):
            invoke(study, action, **payload)
    with pytest.raises(ValueError, match="existing directed"):
        invoke(
            study,
            "respond_intervention",
            intervention=ordinary["id"],
            decision=decision,
            reason="The sensor has finite resolution.",
            next_action=next_action,
        )
    deliver(study)
    current = exploration_tree(study)
    assert current["interventions"][0]["delivered_at"] and current["pending_interventions"]
    response = dict(
        intervention=message["id"],
        decision=decision,
        reason="The sensor has finite resolution.",
        next_action=next_action,
    )
    with pytest.raises(ValueError):
        invoke(study, "respond_intervention", **dict(response, reason=" "))
    replied = Lab(study.root).explore("respond_intervention", response)
    assert not replied["pending_interventions"]
    assert replied["interventions"][0]["response"]["next_action"] == next_action
    assert replied["interventions"][0]["status"] == decision
    assert not replied["nodes"][1]["evidence_refs"]
    assert (
        len(
            [
                e
                for e in replied["events"]
                if e["kind"] == "intervention_response"
                and e["record_id"] == message["id"]
                and e["node_id"] == "wave"
            ]
        )
        == 1
    )
    restarted = ResearchService(study.root)
    assert invoke(restarted, "respond_intervention", **response)["revision"] == replied["revision"]
    with pytest.raises(ValueError, match="immutable"):
        invoke(
            restarted,
            "respond_intervention",
            **dict(response, reason="Changed after observing results."),
        )
    assert invoke(restarted, "select", reason="Use the resolved design")["active"] == "wave"


def test_operator_intervention_blocks_new_runs_and_preserves_existing_receipt(study):
    lab = Lab(study.root)
    invoke(study, "propose", directions=[direction("wave")])
    choice = exploration_command(study, "select", {"reason": "Use the baseline"}, key="s1")
    kwargs = dict(args=["2"], outputs=["result.json"], plan=choice["plan"], key="experiment-one")
    existing = lab.run("solver.py", **kwargs)
    m = submit(study.root, "Review the next run's controls.", mode="intervention", direction="wave")
    assert lab.run("solver.py", **kwargs)["id"] == existing["id"]
    assert exploration_command(study, "select", {"reason": "Use the baseline"}, key="s1") == choice
    with pytest.raises(ValueError, match="operator intervention"):
        lab.run("solver.py", **dict(kwargs, key="experiment-two"))
    assert len(study._all("experiments")) == 1
    invoke(
        study,
        "respond_intervention",
        intervention=m["id"],
        decision="defer",
        reason="Use the existing two-grid calibration first.",
        next_action="Revisit after the control trace.",
    )
    receipt(study, choice["plan"])


def test_deadline_allows_honest_handoff_with_unresolved_intervention(study):
    msg = submit(
        study.root, "Request a fresh two-grid control.", mode="intervention", direction="root"
    )
    with pytest.raises(ValueError, match="pending operator intervention"):
        invoke(study, "deliver", **handoff())
    manifest = study.manifest
    manifest["finalization_policy"]["compute_deadline"] = time.time() - 1
    put(study.root / "research.json", manifest)
    late = invoke(study, "deliver", **handoff())
    assert late["stop_recommended"]
    assert late["delivery"]["status"] == "no_verified_evidence"
    assert late["delivery"]["unresolved_interventions"] == [msg["id"]]
    assert late["delivery"]["unresolved_at_handoff"] == [msg["id"]]
    replied = invoke(
        study,
        "respond_intervention",
        intervention=msg["id"],
        decision="defer",
        reason="The compute budget ended.",
        next_action="Repeat when a new budget is available.",
    )
    assert not replied["delivery"]["unresolved_interventions"]
    assert replied["delivery"]["unresolved_at_handoff"] == [msg["id"]]
