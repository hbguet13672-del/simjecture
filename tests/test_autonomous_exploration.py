"""Autonomous directions use the actual Lab, local experiment, and immutable study records."""

import time

import pytest

from conjecture_solver.research_continuation import deliver, submit
from conjecture_solver.research_service import Lab, ResearchService, fingerprint, put
from conjecture_solver.scientific_exploration import (
    apply_handoff_assessment,
    exploration_checkpoint,
    exploration_command,
    exploration_tree,
    pending_exploration_interventions,
)
from tests.test_research_taste import demo


@pytest.fixture
def study(tmp_path):
    service = ResearchService.create(
        tmp_path / "study",
        "Find experimentally accessible diffusion signatures",
        completion_policy="explore",
        workflow_policy="reviewed",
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
    manifest = study.manifest
    manifest["finalization_policy"]["compute_deadline"] = time.time() - 1
    put(study.root / "research.json", manifest)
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


def test_rank_prefers_decisive_science_and_keeps_unknown_resolution_explicit(study):
    from conjecture_solver.scientific_contracts import rank_candidates

    candidates = [
        direction("critical", decision_relevance=.95, estimated_seconds=100),
        direction("cheap", mechanism="Trigger offset", observable="Timing bias",
                  test="Read the oscillator clock", decision_relevance=.20, estimated_seconds=1),
    ]
    for item in candidates:
        for outcome in item["outcomes"].values():
            outcome["knowledge_value"] = 1.0
    lower = {"candidate_id": "cheap", "score": {"D": .20}, "estimated_seconds": 1,
             "estimated_cost": 0}
    higher = dict(lower, candidate_id="critical", score={"D": .95}, estimated_seconds=100)
    _, old_choice = rank_candidates([lower, higher], {"cheap": [], "critical": []}, {"D": 1}, .03)
    tree = invoke(study, "propose", directions=candidates)
    assert tree["recommended"] == old_choice == "critical"
    assert tree["ranking"][0]["marginal_value"] is None
    assert tree["ranking"][0]["marginal_value_bounds"] == [0, .95]
    # Truly comparable values with quantified detectability use time to break the tie.
    close = direction(
        "resolved", mechanism="Spatial transfer", observable="Width of pulse",
        test="Compare transverse width", estimated_seconds=20, decision_relevance=.94,
        outcomes=candidates[0]["outcomes"],
        resolution=dict(predicted_difference=2, measurement_resolution=1, unit="mm"),
    )
    almost = dict(close, id="resolved_slow", mechanism="Amplitude coupling",
                  observable="Attenuation", test="Measure late amplitude", decision_relevance=.95,
                  estimated_seconds=110)
    weak = dict(close, id="weak", mechanism="Flow confinement", observable="Radial compression",
                test="Measure density jump", estimated_seconds=1,
                resolution=dict(predicted_difference=.01, measurement_resolution=1, unit="mm"))
    tree = invoke(study, "propose", directions=[close, almost, weak])
    assert [r["direction"] for r in tree["ranking"]] == [
        "resolved", "resolved_slow", "weak", "critical", "cheap",
    ]


def test_grounded_pivots_half_time_and_declared_limits(study):
    d = direction("initial", metrics={"mode_amplitude": ["result.json", "amplitude"]})
    invoke(study, "propose", directions=[d])
    t = invoke(study, "select", direction="initial", reason="Test an observable signature")
    with pytest.raises(ValueError, match="Additional root"):
        invoke(study, "propose", directions=[direction("out_of_scope")])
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
    final = invoke(
        study,
        "deliver",
        **handoff(),
        theory_candidate=theory,
        continuation_assessment={
            "tests": [
                {
                    "test": second["test"],
                    "direction": "width",
                    "blocker": "The available sensor reports only scalar modes, not spatial width.",
                    "reconsider_when": "A spatially resolving detector is available.",
                }
            ]
        },
    )["delivery"]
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


def test_legacy_report_approval_survives_checkpoint_and_can_become_stale(study):
    import sqlite3

    from conjecture_solver.scientific_state import Journal, digest, encode

    tree = invoke(study, "deliver", **handoff())
    assert tree["delivery"]["report_review"]["status"] == "pending"
    (study.work / "RESULTS.md").write_text(
        "No experiment met the criteria; retain the open measurement question."
    )
    journal = Journal(study, "active")
    revision, legacy = journal.snapshot("autonomous_exploration")
    for added_field in ("review_feedback", "pending_reviews", "pending_directions"):
        legacy.pop(added_field)
    # Recreate the pre-upgrade journal serialization used to bind the native report.
    with sqlite3.connect(journal.path) as db:
        db.execute(
            "UPDATE stores SET body=?, hash=? WHERE family=?",
            (encode(legacy), digest(legacy), "autonomous_exploration"),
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
    checkpoint = exploration_checkpoint(ResearchService(study.root))
    assert checkpoint["revision"] == revision
    assert checkpoint["delivery"]["report_review"]["status"] == "accepted"
    assert invoke(study, "deliver", **handoff())["revision"] == revision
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


@pytest.mark.parametrize("execute_successor,requested_metrics,requested_tested", [
    (True, {}, True),
    (True, {"width_t1": "mm^2", "width_t2": "mm^2"}, True),
    (True, {"width_t1": "mm^2", "unobserved": "mm^2"}, False),
    (True, {"width_t2": "m^2"}, False),
    (False, {}, False),
])
def test_close_is_local_and_feedback_from_native_review_can_ground_successor(
    study, execute_successor, requested_metrics, requested_tested
):
    trial = direction("mode")
    invoke(study, "propose", directions=[trial])
    plan = invoke(study, "select", direction="mode", reason="Estimate the scale")["plan"]
    exp = receipt(study, plan)
    recorded = invoke(
        study,
        "reflect",
        direction="mode",
        finding="Scale is resolved, cause is ambiguous",
        next_question="Does a spatially resolved impulse distinguish the mechanisms?",
        decision="close",
        evidence_refs=[exp],
    )
    assert recorded["nodes"][1]["status"] == "closed"
    assert not recorded["stop_recommended"]
    assert recorded["reflections"][-1]["direction"] == "mode"
    assert not recorded["handoff_requirements"]["required"]
    request = Lab(study.root).review(
        [exp], "Can transport be distinguished?", disposition="unresolved"
    )
    rid = request["id"]
    assert exploration_checkpoint(study)["handoff_requirements"]["pending_review_refs"] == [rid]
    with pytest.raises(ValueError, match="pending independent"):
        invoke(study, "deliver", **handoff())
    verdict = dict(
        claim_id="root",
        decision="needs_revision",
        disposition="unresolved",
        rationale="The single-mode measurement does not distinguish damping from transport.",
        evidence_gaps=["No spatial comparison under the same forcing"],
        next_test="Measure spatial width after an impulse.",
        next_test_metrics=requested_metrics,
    )
    study.record_verdict(
        rid, verdict, packet_sha256=fingerprint(study.packet(study.review_body(request)))
    )
    t = exploration_checkpoint(study)
    assert t["review_feedback"][0]["directions"] == ["mode"]
    assert t["review_feedback"][0]["evidence_gaps"] == verdict["evidence_gaps"]
    assert t["review_feedback"][0]["next_test"] == verdict["next_test"]
    assert t["nodes"][1]["review_refs"] == []
    assert t["handoff_requirements"]["review_refs"] == [rid]
    assert t["handoff_requirements"]["untested_review_refs"] == [rid]
    assert t["handoff_requirements"]["required"]
    assert t["handoff_requirements"]["pending_review_refs"] == []
    assert not t["stop_recommended"]
    other = direction(
        "impulse",
        parent="mode",
        evidence_refs=[rid],
        mechanism="Spatial diffusion broadens a pulse",
        observable="Response width",
        test="Measure the spatial impulse profile at successive times",
        metrics={"width_t1": ["profile.json", "variance_first"],
                 "width_t2": ["profile.json", "variance_second"]},
        measurement_definitions={metric: {"definition": metric, "unit": "mm^2"}
                                 for metric in ("width_t1", "width_t2")},
    )
    proposed = invoke(study, "propose", directions=[other])
    assert proposed["recommended"] == "impulse" and proposed["nodes"][2]["basis_refs"] == [rid]
    if execute_successor:
        (study.work / "pulse.py").write_text(
            "import json, math\n"
            "from pathlib import Path\n"
            "x = [i / 20 for i in range(-120, 121)]\n"
            "widths = []\n"
            "for t in (0.5, 1.0):\n"
            "    weights = [math.exp(-v*v/(4*0.4*t)) for v in x]\n"
            "    widths.append(sum(v*v*w for v, w in zip(x, weights)) / sum(weights))\n"
            "result = dict(variance_first=widths[0], variance_second=widths[1])\n"
            "Path('profile.json').write_text(json.dumps(result))\n"
        )
        lab = Lab(study.root)
        choice = lab.explore(
            "select", {"direction": "impulse", "reason": "Follow reviewed scale gap"}
        )
        run = lab.run("pulse.py", outputs=["profile.json"], plan=choice["plan"])
        until = time.monotonic() + 15
        while time.monotonic() < until:
            nodes = exploration_checkpoint(study)["nodes"]
            evidence = next(node for node in nodes if node["id"] == "impulse")
            if run["id"] in evidence["evidence_refs"]:
                break
            time.sleep(0.025)
        else:
            pytest.fail("The follow-up calculation did not terminate")
        assert evidence["observations"][0]["status"] == "checked_observation"
        profile = lab.compare([run["id"]], {"width": ["profile.json", "variance_second"]})
        assert profile["rows"][0]["metrics"]["width"]["value"] == pytest.approx(0.8, abs=1e-5)
        measured = lab.explore("observe", {"direction": "impulse", "experiment": run["id"]})
        assert not measured["stop_recommended"] and measured["review_feedback"][0]["review"] == rid
        assert measured["review_feedback"][0].get("next_test_metrics", {}) == requested_metrics
        expected_refs = [] if requested_tested else [rid]
        assert measured["handoff_requirements"]["untested_review_refs"] == expected_refs
        return
    # A partial result can explain the dominant limitation in prose.
    payload = dict(handoff(), limitations=["Stored samples have no spatial coordinate."])
    done = exploration_command(study, "deliver", payload, key="bounded")
    assert done["delivery"]["status"] == "intermediate_evidence"
    assert [r["kind"] for r in done["delivery"]["results"]] == ["intermediate_result"]
    assert done["stop_recommended"]
    assert (
        exploration_command(ResearchService(study.root), "deliver", payload, key="bounded") == done
    )


def test_selection_records_the_actual_alternatives_at_selection_not_future_rankings(study):
    high = direction("mode")
    low = direction(
        "drift",
        mechanism="Advection displaces the pulse",
        observable="Peak position",
        test="Track the centroid at fixed times",
        estimated_seconds=8,
    )
    invoke(study, "propose", directions=[high])
    invoke(study, "propose", directions=[low])
    decision = invoke(
        study, "select", direction="drift", reason="The displacement sensor is calibrated"
    )
    saved = decision["selections"][0]
    assert saved["direction"] == "drift"
    assert [r["direction"] for r in saved["comparison"]] == ["mode", "drift"]
    assert all(r["eligible"] for r in saved["comparison"])
    assert all(row["marginal_value"] is None for row in saved["comparison"])
    assert all(row["detectability_status"] == "unknown" for row in saved["comparison"])
    switched = invoke(
        study, "select", direction="mode", reason="Start with a higher forecast return"
    )
    assert {r["direction"] for r in switched["ranking"] if r["eligible"]} == {"mode", "drift"}
    resumed = invoke(
        ResearchService(study.root), "select", direction="drift", reason="Calibration now complete"
    )
    assert resumed["plan"] == decision["plan"]
    assert len(study._all("notebook")) == 2
    invoke(
        study,
        "reflect",
        direction="drift",
        decision="pause",
        finding="Feedthrough calibration invalid",
        next_question="Can an independent displacement calibration be obtained?",
    )
    assert not next(
        r["eligible"] for r in exploration_tree(study)["ranking"] if r["direction"] == "drift"
    )
    manifest = study.manifest
    manifest["finalization_policy"]["compute_deadline"] = time.time() - 1
    put(study.root / "research.json", manifest)
    cutoff = invoke(study, "deliver", **handoff())
    assert cutoff["selections"][0] == saved
    assert not any(r["eligible"] for r in cutoff["ranking"])
    assert cutoff["delivery"]["status"] == "no_verified_evidence"
    assert "continuation_assessment" not in cutoff["delivery"]


@pytest.fixture
def directed(study):
    manifest = study.manifest
    manifest["director_policy"] = {"enabled": True}
    put(study.root / "research.json", manifest)
    return study


def host_decision(study, tree, decision, refs, *, next_test=None):
    from copy import deepcopy

    packet = {"exploration": deepcopy(tree)}
    request = tree["handoff_request"]
    assessment = dict(
        request_id=request["id"],
        basis_sha256=request["basis_sha256"],
        decision=decision,
        rationale="The frozen operator protocol and available instruments determine the next test.",
        evidence_refs=refs,
        next_test=next_test,
    )
    identifier = "director_" + fingerprint([packet, assessment])[:24]
    folder = study.root / "director"
    folder.mkdir(exist_ok=True)
    put(
        folder / (identifier + ".json"),
        dict(
            id=identifier,
            created_at=time.time(),
            packet_sha256=fingerprint(packet),
            decision="continue",
            handoff_assessment=assessment,
        ),
    )
    return identifier, packet


def select_actionable_test(study):
    invoke(study, "propose", directions=[direction("mode")])
    return invoke(study, "select", direction="mode", reason="Resolve measured scale ambiguity")


@pytest.mark.parametrize("condition", ["empty", "forecast_only", "unresolvable", "over_budget"])
def test_early_handoff_with_no_eligible_queue_still_uses_director(directed, condition):
    if condition != "empty":
        options = {}
        if condition == "unresolvable":
            options["resolution"] = dict(
                predicted_difference=0.05, measurement_resolution=1.0, unit="mm"
            )
        if condition == "over_budget":
            options["estimated_seconds"] = 100000
        invoke(directed, "propose", directions=[direction("mode", **options)])
        if condition == "unresolvable":
            invoke(directed, "select", direction="mode", reason="Estimate instrument limits")
    done = invoke(directed, "deliver", **handoff())
    assert done["handoff_request"]["status"] == "pending"
    assert done["delivery"] is None
    identifier, packet = host_decision(directed, done, "accept", ["protocol"])
    accepted = apply_handoff_assessment(directed, identifier, packet)
    assert accepted["delivery"]["handoff_source"] == "independent_director"
    assert not directed.status()["scientific_completed"]


def test_unselected_resolvable_contrast_is_considered_before_handoff(directed):
    invoke(directed, "propose", directions=[direction(
        "contrast",
        discrimination_test=dict(parameter="Clock correction", threshold="1 mm",
                                 opposite_decisions="Reject drift or replace the sensor"),
        resolution=dict(predicted_difference=1.2, measurement_resolution=.5, unit="mm"),
    )])
    result = invoke(directed, "deliver", **handoff())
    assert result["handoff_requirements"]["directions"] == ["contrast"]
    assert result["handoff_request"]["status"] == "pending"


@pytest.mark.parametrize("case,required", [
    ("resolvable", True), ("text_link", True), ("one_sided", True), ("explicit_metric", True),
    ("overlap", False), ("resolution_limit", False), ("condition", False), ("observable", False),
    ("unit", False), ("missing_definition", False), ("ambiguous_metric", False),
    ("unlinked_decision", False), ("same_decision", False),
])
def test_handoff_uses_decision_linked_rival_intervals(directed, case, required):
    options = direction(
        "contrast",
        metrics={"peak": ["data.json", "x"]},
        measurement_definitions={"peak": {"unit": "mm", "definition": "Peak relative to the wall"}},
        resolution={"predicted_difference": 2.0, "measurement_resolution": 0.25, "unit": "mm"},
    )
    outcomes = options["outcomes"]
    common = dict(conditions="B=+1 T", observable="Peak relative to the wall", metric="peak",
                  numerical_controls=["Refined mesh"], discriminator="Resolved peak separation")
    low = dict(common, mechanism="separated", expected=outcomes["separated"]["prediction"],
               lower=0.0, upper=1.0)
    high = dict(common, mechanism="overlap", expected=outcomes["overlap"]["prediction"],
                lower=2.0, upper=3.0)
    if case == "text_link":
        high["mechanism"] = "transport"
    if case == "one_sided":
        del low["lower"], high["upper"]
    if case in {"overlap", "resolution_limit"}:
        high["lower"] = 0.75 if case == "overlap" else 1.25
    if case == "condition":
        high["conditions"] = "B=-1 T"
    if case == "observable":
        high["observable"] = "Image centroid"
    if case == "unit":
        options["resolution"]["unit"] = "mM"
    if case == "missing_definition":
        options["measurement_definitions"] = {}
    if case in {"explicit_metric", "ambiguous_metric"}:
        options["metrics"]["width"] = ["data.json", "width"]
        options["measurement_definitions"]["width"] = {"unit": "mm", "definition": "Peak width"}
        if case == "explicit_metric":
            options["resolution"]["metric"] = "peak"
    if case == "unlinked_decision":
        high.update(mechanism="transport", expected="A larger displacement")
    if case == "same_decision":
        high["expected"] = low["expected"]
        high["mechanism"] = "transport"
    options["predictions"] = [low, high]
    invoke(directed, "propose", directions=[options])
    result = invoke(directed, "deliver", **handoff())
    assert ("contrast" in result["handoff_requirements"]["directions"]) == required
    assert result["handoff_request"]["status"] == "pending"


def test_director_bound_handoff_requires_host_record_for_actionable_test(directed):
    study = directed
    select_actionable_test(study)
    proposed = exploration_command(study, "deliver", handoff(), key="first")
    request = proposed["handoff_request"]
    assert proposed["handoff_review_mode"] == "independent_director"
    assert proposed["delivery"] is None and not proposed["stop_recommended"]
    assert proposed["phase"] == "await_handoff_review" and request["status"] == "pending"
    assert "protocol" in request["available_refs"]
    assert request["proposal"]["summary"] == handoff()["summary"]
    assert exploration_command(study, "deliver", handoff(), key="first") == proposed
    assert invoke(study, "deliver", **handoff())["handoff_request"]["id"] == request["id"]
    with pytest.raises(ValueError):
        invoke(study, "director_handoff_assessment", **{"decision": "accept"})
    with pytest.raises(ValueError):
        invoke(study, "deliver", **handoff(), director_ref="director_invented")
    identifier, packet = host_decision(study, proposed, "accept", ["made_up"])
    with pytest.raises(ValueError, match="cited sources"):
        apply_handoff_assessment(study, identifier, packet)
    identifier, packet = host_decision(study, proposed, "accept", ["protocol"])
    with pytest.raises(ValueError, match="issued packet"):
        apply_handoff_assessment(study, identifier, dict(packet, unexpected="tampered"))
    accepted = apply_handoff_assessment(ResearchService(study.root), identifier, packet)
    assert accepted["handoff_request"]["assessment"]["director_ref"] == identifier
    assert accepted["handoff_request"]["status"] == "accepted" and accepted["stop_recommended"]
    assert accepted["delivery"]["handoff_source"] == "independent_director"
    assert accepted["delivery"]["status"] == "no_verified_evidence"
    assert not study.status()["scientific_completed"]
    assert apply_handoff_assessment(study, identifier, packet)["revision"] == accepted["revision"]


def test_director_continue_needs_new_material_for_reconsideration(directed):
    study = directed
    data_file = study.work / "observations.txt"
    data_file.write_text("No calibrated timing channel is available.")
    select_actionable_test(study)
    payload = dict(**handoff(), source_files=["observations.txt", "timer.csv"])
    original = invoke(study, "deliver", **payload)
    refs = original["handoff_request"]["available_refs"]
    file_ref = next(r for r in refs if r.startswith("file:observations.txt@"))
    assert "missing:timer.csv" in refs
    identifier, packet = host_decision(
        study, original, "continue", [file_ref], next_test="Check the recorded calibration trace."
    )
    continuation = apply_handoff_assessment(study, identifier, packet)
    assert continuation["delivery"] is None and not continuation["stop_recommended"]
    assert continuation["handoff_request"]["assessment"]["next_test"].startswith("Check")
    with pytest.raises(ValueError, match="new evidence"):
        invoke(
            study,
            "deliver",
            **dict(payload, summary="Reworded proposal", source_files=["invented_file.csv"]),
        )
    modified = dict(
        **handoff(),
        continuation_assessment={
            "tests": [
                {
                    "direction": "mode",
                    "test": "Compare amplitudes",
                    "blocker": "No calibrated trace",
                    "reconsider_when": "Trace is acquired",
                }
            ]
        },
    )
    with pytest.raises(ValueError, match="new evidence"):
        invoke(study, "deliver", **modified)
    # A previously unavailable, specifically requested instrument input has arrived.
    (study.work / "timer.csv").write_text("time,signal\\n0,2.0\\n")
    refreshed = invoke(study, "deliver", **modified)
    assert refreshed["handoff_request"]["id"] != original["handoff_request"]["id"]
    assert refreshed["handoff_request"]["status"] == "pending"
    assert refreshed["handoff_review_history"][-1]["status"] == "continue"
    stale_callback = apply_handoff_assessment(study, identifier, packet)
    assert stale_callback["handoff_request"] == refreshed["handoff_request"]


@pytest.mark.parametrize("change", ["file", "budget", "direction", "steer", "receipt"])
def test_director_proposal_binding_invalidated_by_new_conditions(directed, change):
    study = directed
    proposed = invoke(study, "propose", directions=[direction("mode")])
    selected = invoke(study, "select", direction="mode", reason="Consider its marginal value")
    test = {
        "direction": "mode",
        "test": "Estimate transport from mode decay",
        "blocker": "A calibrated sensor is unavailable",
        "reconsider_when": "A sensor arrives",
    }
    d = invoke(study, "deliver", **handoff(), continuation_assessment={"tests": [test]})
    identifier, packet = host_decision(study, d, "accept", ["protocol"])
    if change == "budget":
        manifest = study.manifest
        manifest["deadline"] += 20
        manifest["finalization_policy"]["compute_deadline"] += 20
        put(study.root / "research.json", manifest)
    elif change == "file":
        (study.work / "new_input.txt").write_text("Time resolved amplitude data")
    elif change == "steer":
        submit(study.root, "Please check the actual calibration trace.")
    elif change == "direction":
        invoke(
            study,
            "reflect",
            direction="mode",
            decision="pause",
            finding="The calibration does not constrain damping.",
            next_question="What changes with temperature?",
        )
    else:
        receipt(study, selected["plan"])
    t = apply_handoff_assessment(study, identifier, packet)
    assert t["delivery"] is None and t["handoff_request"]["status"] == "stale"
    assert proposed["recommended"] == "mode"


@pytest.mark.parametrize("arrives_by", ["checkpoint", "new_delivery", "late_director"])
def test_pending_draft_at_compute_boundary_keeps_authorship_without_director_approval(
    directed, monkeypatch, arrives_by
):
    import conjecture_solver.scientific_exploration as engine

    study = directed
    select_actionable_test(study)
    unused = invoke(study, "deliver", **handoff())
    revised = dict(handoff(), summary="Updated investigator interpretation, no new proof")
    proposed = invoke(study, "deliver", **revised)
    assert proposed["handoff_request"]["id"] != unused["handoff_request"]["id"]
    assert proposed["handoff_review_history"][-1]["status"] == "superseded"
    identifier, packet = host_decision(study, proposed, "accept", ["protocol"])
    cutoff = study.manifest["finalization_policy"]["compute_deadline"]
    monkeypatch.setattr(engine.time, "time", lambda: cutoff + 0.1)
    if arrives_by == "new_delivery":
        retained = invoke(study, "deliver", **dict(handoff(), summary="Generic cutoff fallback"))
    elif arrives_by == "late_director":
        retained = apply_handoff_assessment(study, identifier, packet)
    else:
        retained = exploration_checkpoint(study)
    assert retained["handoff_request"]["status"] == "cutoff"
    assert "assessment" not in retained["handoff_request"]
    assert retained["delivery"]["summary"] == revised["summary"]
    assert retained["delivery"]["handoff_source"] == "compute_cutoff"
    assert retained["delivery"]["report_review"]["status"] == "pending"
    assert not study.status()["scientific_completed"]


def test_explicitly_disabled_director_preserves_worker_only_handoff(study):
    manifest = study.manifest
    manifest["director_policy"] = {"enabled": False}
    put(study.root / "research.json", manifest)
    t = invoke(study, "deliver", **handoff())
    assert t["handoff_review_mode"] == "worker_only" and t["handoff_request"] is None
    assert t["delivery"]["handoff_source"] == "worker_only"


@pytest.mark.parametrize("legacy", [False, True])
def test_rejected_handoff_unverified_notes_and_stale_proposals_cannot_reset_decision(
    directed, legacy
):
    import sqlite3

    from conjecture_solver.scientific_state import Journal, digest, encode

    study = directed
    (study.work / "scratch.md").write_text("Initial investigator notes.")
    select_actionable_test(study)
    draft = dict(**handoff(), source_files=["instrument.csv"])
    first = invoke(study, "deliver", **draft)
    rid, packet = host_decision(
        study, first, "continue", ["protocol"], next_test="Check raw readings."
    )
    apply_handoff_assessment(study, rid, packet)
    if legacy:
        journal = Journal(study, "active")
        _, state = journal.snapshot("autonomous_exploration")
        del state["handoff_request"]["reviewed_outcomes_sha256"]
        with sqlite3.connect(journal.path) as db:
            db.execute(
                "UPDATE stores SET body=?, hash=? WHERE family=?",
                (encode(state), digest(state), "autonomous_exploration"),
            )

    for filename in ("scratch.md", "another.md", "scratch.py", "RESULTS.md"):
        (study.work / filename).write_text("A new line of unverified reasoning.")
        with pytest.raises(ValueError, match="new evidence"):
            invoke(study, "deliver", **draft)
    # True arrival followed by withdrawal, then only an unrelated draft edit.
    (study.work / "instrument.csv").write_text("time,signal\n0,1.0\n")
    pending = invoke(study, "deliver", **draft)
    assert pending["handoff_request"]["status"] == "pending"
    (study.work / "instrument.csv").unlink()
    assert exploration_checkpoint(study)["handoff_request"]["status"] == "stale"
    (study.work / "notes2.txt").write_text("Still no usable readings.")
    with pytest.raises(ValueError, match="new evidence"):
        invoke(study, "deliver", **dict(draft, summary="The wording has changed yet again."))
    submit(study.root, "A calibrated source has become available; use its one-hour slot.")
    assert invoke(study, "deliver", **draft)["handoff_request"]["status"] == "pending"


@pytest.mark.parametrize("change", ["reviewed_source", "budget", "native_result"])
def test_qualified_changes_after_director_continue_can_reopen(directed, change):
    study = directed
    source = study.work / "physical-input.csv"
    source.write_text("time,signal\n0,1.0\n")
    invoke(study, "propose", directions=[direction("signal")])
    selected = invoke(study, "select", direction="signal", reason="Check the recorded signal")
    test = dict(
        direction="signal",
        test="Review sensor sensitivity",
        blocker="Insufficient input",
        reconsider_when="Collect a calibrated observation",
    )
    draft = dict(**handoff(), continuation_assessment={"tests": [test]})
    initial = invoke(study, "deliver", **draft)
    file_ref = next(
        r
        for r in initial["handoff_request"]["available_refs"]
        if r.startswith("file:physical-input.csv@")
    )
    rid, packet = host_decision(
        study, initial, "continue", [file_ref], next_test="Check the reported input."
    )
    apply_handoff_assessment(study, rid, packet)
    if change == "reviewed_source":
        source.write_text("time,signal\n0,1.0\n1,0.9\n")
    elif change == "budget":
        manifest = study.manifest
        manifest["deadline"] += 60
        manifest["finalization_policy"]["compute_deadline"] += 60
        put(study.root / "research.json", manifest)
    else:
        receipt(study, selected["plan"])
    assert invoke(study, "deliver", **draft)["handoff_request"]["status"] == "pending"
