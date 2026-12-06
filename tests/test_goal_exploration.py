"""Scientific search uses real native diffusion experiments and host review bindings.

Reviewer verdicts below are test doubles, not evidence of autonomous scientific quality.
"""

import time
from copy import deepcopy
from types import SimpleNamespace

import pytest

from conjecture_solver.research_service import Lab, ResearchService, put
from conjecture_solver.scientific_exploration import (
    FreeExplorationConfig,
    apply_handoff_assessment,
    widening_limit,
)
from tests.test_autonomous_exploration import direction, handoff, host_decision, receipt
from tests.test_research_taste import demo


def problem(name, **changes):
    return dict(
        dict(
            id=name,
            question=f"What distinguishes {name}?",
            goal_contribution=f"Explain {name}",
            scope_refs=["transport"],
            success_criteria=["Discriminate the rival decay mechanisms"],
            hypotheses=[
                dict(
                    id="diffusion",
                    statement="Diffusive transport controls the signal",
                    falsifier="An amplitude outside the converged diffusion interval",
                    assumptions=["Periodic boundary conditions"],
                ),
                dict(
                    id="damping",
                    statement="Uniform damping controls the signal",
                    falsifier="Spatially dependent decay",
                    assumptions=["Same physical regime"],
                ),
            ],
        ),
        **changes,
    )


def proposal(name, subproblem="spatial", **changes):
    return direction(
        name,
        **dict(
            dict(
                subproblem=subproblem,
                scope_refs=["transport"],
                hypothesis_ids=["diffusion", "damping"],
                belief_prior_samples=[False, False, True, False, False],
                evidence_context="Periodic calibrated diffusion at fixed time and diffusivity",
                metrics={"amplitude": ["result.json", "amplitude"]},
                measurement_definitions={
                    "amplitude": dict(
                        unit="1",
                        definition="Normalized Fourier mode amplitude at the registered final time",
                        uncertainty="Two-grid numerical error below 1e-4",
                    )
                },
                predictions=[
                    dict(
                        mechanism=h,
                        observable="Normalized mode amplitude",
                        expected="Specified interval",
                        conditions="Fixed final time and diffusivity",
                        numerical_controls=["Two periodic grids"],
                        discriminator="Amplitude interval excludes a rival mechanism",
                        metric="amplitude",
                        lower=low,
                        upper=high,
                    )
                    for h, low, high in [("diffusion", 0.72, 0.73), ("damping", 0.90, 0.95)]
                ],
                resolution=dict(predicted_difference=0.17, measurement_resolution=0.01, unit="1"),
            ),
            **changes,
        ),
    )


@pytest.fixture
def study(tmp_path):
    s = ResearchService.create(
        tmp_path / "goal-study",
        "Identify the decay mechanism and its validity limits",
        completion_policy="explore",
        workflow_policy="reviewed",
        wall_seconds=360,
        execution_backend="process-cooperative",
        free_exploration=dict(
            hypothesis_scope={"transport": "Periodic diffusion and damping"}, initial_breadth=2
        ),
    )
    s.freeze_protocol("Preserve periodic boundaries, fixed final time and the two-grid check.")
    (s.work / "solver.py").write_text(demo.CALCULATION)
    return s


def initialize(s):
    return s.explore(
        "decompose",
        dict(
            operation="initial",
            rationale="Separate spatial dependence from mechanism limits",
            subproblems=[problem("spatial"), problem("limits")],
        ),
    )


def scientific_run(s, name="decay"):
    s.explore("propose", {"directions": [proposal(name)]})
    # The empty sibling must get an initial branch before the controller spends time.
    other = proposal(
        "limits_test",
        "limits",
        question="When does a fixed-boundary mechanism fail?",
        mechanism="A spatially localized perturbation distinguishes domain sensitivity",
        observable="Boundary sensitivity of normalized modes",
        test="Vary the domain topology at fixed transport conditions",
    )
    s.explore("propose", {"directions": [other]})
    chosen = s.explore("select", dict(reason="Run the MCTS-recommended initial contrast"))
    exp = receipt(s, chosen["plan"])
    return chosen["active"], exp, s.explore("checkpoint")


def change_config(s, **updates):
    # Test setup only, before the first journal is initialized. The production API
    # rejects changes to the frozen search contract once the study has started.
    manifest = deepcopy(s.manifest)
    manifest["free_exploration"].update(updates)
    put(s.root / "research.json", manifest)


def goal_decision(s, tree, decision, goal):
    identity, packet = host_decision(
        s,
        tree,
        decision,
        ["objective", "protocol", "budget"],
        next_test="Probe the remaining mechanism under matched physical conditions"
        if decision == "continue"
        else None,
    )
    row = s._read("director", identity)
    row["handoff_assessment"]["goal_assessment"] = goal
    put(s.root / "director" / (identity + ".json"), row)
    return apply_handoff_assessment(s, identity, packet)


def test_requires_macro_decomposition_scope_and_progressive_breadth(study):
    assert study.explore()["phase"] == "macro_decomposition"
    with pytest.raises(ValueError, match="First decompose"):
        study.explore("propose", {"directions": [proposal("decay")]})
    initialize(study)
    with pytest.raises(ValueError, match="scope"):
        study.explore("propose", {"directions": [proposal("bad", scope_refs=["outside"])]})
    with pytest.raises(ValueError, match="actual candidate"):
        study.explore("propose", {"directions": [proposal("bad", hypothesis_ids=["invented"])]})
    study.explore("propose", {"directions": [proposal("decay")]})
    blocked = study.explore()
    assert blocked["recommended"] == "decay"
    assert blocked["ranking"][0]["eligible"]
    assert blocked["ranking"][0]["breadth_preferred"]
    with pytest.raises(ValueError, match="active MCTS"):
        Lab(study.root).run("solver.py", args=["2"], outputs=["result.json"])


def test_real_rollout_backs_up_once_and_uses_scientific_not_execution_reward(study):
    initialize(study)
    name, exp, tree = scientific_run(study)
    free = tree["free_exploration"]
    assert free["statistics"]["root"]["visits"] == 1
    assert free["rollouts"][exp]["outcome"]["reward"] > 0
    assert free["rollouts"][exp]["outcome"]["reliability"] == 0.5
    assert free["statistics"]["direction:" + name]["visits"] == 1
    assert tree["recommended"] == ("limits_test" if name == "decay" else "decay")
    assert study.explore("checkpoint")["free_exploration"]["statistics"] == free["statistics"]
    restarted = ResearchService(study.root)
    assert restarted.explore("checkpoint")["free_exploration"]["statistics"] == free["statistics"]
    assert tree["selections"][0]["mcts_selection"]["decomposition_revision"] == 1
    # Tampering invalidates the observation and its scientific value, preserving
    # the engineering cost/visit and the frozen historical selection record.
    out = study.root / "experiments" / exp / "workspace" / "result.json"
    out.write_text('{"amplitude": 0.94}')
    changed = restarted.explore("checkpoint")["free_exploration"]
    assert changed["statistics"]["root"]["visits"] == 1
    assert changed["statistics"]["root"]["value_sum"] == 0
    assert not changed["cross_branch_inferences"]


def test_checked_nondiscriminating_run_and_diagnostics_do_not_become_discoveries(study):
    initialize(study)
    flat = proposal("flat")
    for row in flat["predictions"]:
        row.update(lower=0.7, upper=0.8)
    study.explore(
        "propose",
        {
            "directions": [
                flat,
                proposal(
                    "other",
                    "limits",
                    mechanism="Boundary effects cause topology-dependent attenuation",
                    observable="Domain-size sensitivity",
                    test="Change the box topology and compare limits",
                ),
            ]
        },
    )
    chosen = study.explore("select", {"reason": "Sample the registered branch"})
    exp = receipt(study, chosen["plan"])
    tree = study.explore("checkpoint")
    outcome = tree["free_exploration"]["rollouts"][exp]["outcome"]
    if chosen["active"] == "flat":
        assert outcome["reward"] == 0
    else:
        second = study.explore("select", {"reason": "Finish the initial breadth"})
        exp = receipt(study, second["plan"])
        assert (
            study.explore("checkpoint")["free_exploration"]["rollouts"][exp]["outcome"]["reward"]
            == 0
        )


def test_cross_branch_counterexample_updates_other_branch_without_a_fake_rollout(study):
    initialize(study)
    study.explore(
        "propose",
        {
            "directions": [
                proposal("decay"),
                proposal(
                    "boundary",
                    "limits",
                    mechanism="Boundary terms control attenuation at the same settings",
                    observable="Boundary sensitivity of normalized Fourier amplitude",
                    test="Measure boundary sensitivity with an alternate discretization",
                ),
            ]
        },
    )
    # Transfer is declared before either experiment; matching definitions and controls
    # are checked by the host, not inferred from coincidentally equal field names.
    study.explore(
        "link_evidence",
        dict(
            source="decay",
            target="boundary",
            metric_map={"amplitude": "amplitude"},
            rationale="The same matched-setting Fourier amplitude tests both registered rivals",
        ),
    )
    study.explore(
        "link_evidence",
        dict(
            source="boundary",
            target="decay",
            metric_map={"amplitude": "amplitude"},
            rationale="The matched-setting evidence can be reused in either direction",
        ),
    )
    chosen = study.explore("select", {"reason": "Use the recommended branch"})
    exp = receipt(study, chosen["plan"])
    tree = study.explore("checkpoint")
    inference = [r for r in tree["free_exploration"]["cross_branch_inferences"] if r["shared"]]
    assert {r["result"] for r in inference} == {"compatible", "contradicted"}
    assert {r["experiment"] for r in inference} == {exp}
    assert all(r["authority"] == "provisional_prediction_check" for r in inference)
    assert tree["free_exploration"]["statistics"]["root"]["visits"] == 1
    assert tree["recommended"] is None
    assert any("Shared evidence" in (r["reason"] or "") for r in tree["ranking"])
    # Scope matches cannot make a result independently reviewed for another claim.
    assert not any(n["review_refs"] for n in tree["nodes"])
    out = study.root / "experiments" / exp / "workspace" / "result.json"
    out.write_text("{}")
    assert not study.explore("checkpoint")["free_exploration"]["cross_branch_inferences"]


def test_transfer_rejects_different_units_and_missing_scientific_evidence(study):
    initialize(study)
    wrong = proposal(
        "boundary",
        "limits",
        mechanism="Finite-box transport sets the equilibrium",
        observable="Box sensitivity",
        test="Perturb a reflecting wall and inspect decay",
    )
    wrong["measurement_definitions"]["amplitude"]["unit"] = "m"
    study.explore("propose", {"directions": [proposal("decay"), wrong]})
    with pytest.raises(ValueError, match="definitions and units"):
        study.explore(
            "link_evidence",
            dict(
                source="decay",
                target="boundary",
                metric_map={"amplitude": "amplitude"},
                rationale="Attempt an invalid transfer",
            ),
        )
    with pytest.raises(ValueError, match="current scientific"):
        study.explore(
            "assess",
            dict(
                direction="decay",
                evidence_refs=["nonexistent"],
                explanation_contribution=1.0,
                mechanism_identification=1.0,
                counterexample_significance=1.0,
                unresolved_questions=[],
                followup_potential=1.0,
                rationale="Unsupported optimism cannot buy a scientific reward",
            ),
        )


def test_experiment_budget_counts_failures_and_cannot_be_bypassed_with_unplanned_runs(study):
    change_config(study, max_experiments=1)
    initialize(study)
    _, _, tree = scientific_run(study)
    assert tree["free_exploration"]["budget"]["remaining_experiments"] == 0
    assert tree["phase"] == "budget_closeout"
    with pytest.raises(ValueError, match="experiment budget exhausted"):
        Lab(study.root).run("solver.py", args=["3"], outputs=["result.json"])
    with pytest.raises(ValueError, match="No eligible"):
        study.explore("select", {"reason": "Try to ignore the frozen experiment allowance"})


def test_redecomposition_needs_evidence_and_tracks_reassignments_without_erasing_history(study):
    initialize(study)
    with pytest.raises(ValueError, match="current scientific"):
        study.explore(
            "decompose",
            dict(
                operation="reorganize",
                rationale="Guess without evidence",
                subproblems=[problem("spatial"), problem("new_limits")],
            ),
        )
    name, exp, original = scientific_run(study)
    changed = study.explore(
        "decompose",
        dict(
            operation="reorganize",
            rationale="The decay contrast suggests separating finite-box validity",
            subproblems=[problem("spatial"), problem("new_limits")],
            lineage={"new_limits": ["limits"]},
            reassignments={"limits_test": "new_limits"},
            evidence_refs=[exp],
        ),
    )
    free = changed["free_exploration"]
    assert len(free["decomposition_history"]) == 2
    assert free["assignments"]["limits_test"] == "new_limits"
    assert free["rollouts"][exp]["decomposition_revision"] == 1
    assert changed["selections"] == original["selections"]
    assert {n["id"] for n in changed["nodes"]} >= {"decay", "limits_test"}
    assert free["statistics"]["direction:" + name]["visits"] == 1
    with pytest.raises(ValueError, match="new scientific evidence"):
        study.explore(
            "decompose",
            dict(
                operation="reprioritize",
                rationale="Recycle the same result indefinitely",
                subproblems=[problem("spatial", priority=0.6), problem("new_limits")],
                evidence_refs=[exp],
            ),
        )


def test_independent_synthesis_gaps_force_macro_reconsideration(study):
    initialize(study)
    _, _, _ = scientific_run(study)
    pending = study.explore("deliver", handoff())
    assert pending["handoff_request"]["status"] == "pending"
    with pytest.raises(ValueError, match="unanswered goal"):
        goal_decision(
            study,
            pending,
            "accept",
            dict(
                answered=False,
                answer="Mechanism limits remain unmeasured",
                coverage={},
                unresolved_questions=["Finite-box validity remains unresolved"],
                next_decomposition=["Separate domain size from damping"],
            ),
        )
    reviewed = goal_decision(
        study,
        pending,
        "continue",
        dict(
            answered=False,
            answer="Only one transport contrast has been measured",
            coverage={},
            unresolved_questions=["Finite-box validity remains unresolved"],
            next_decomposition=["Separate domain size from damping"],
        ),
    )
    assert reviewed["phase"] == "macro_redecomposition"
    assert reviewed["delivery"] is None
    assert not reviewed["free_exploration"]["goal_answered"]
    assert not any(r["eligible"] for r in reviewed["ranking"])


def test_budget_limit_allows_honest_independently_reviewed_unanswered_delivery(study):
    change_config(study, max_experiments=1)
    initialize(study)
    scientific_run(study)
    pending = study.explore("deliver", handoff())
    reviewed = goal_decision(
        study,
        pending,
        "accept",
        dict(
            answered=False,
            answer="The registered decay contrast excludes uniform damping locally",
            coverage={},
            unresolved_questions=["Validity limits exceed the experiment allowance"],
            next_decomposition=["Separate finite-domain and boundary effects in a future study"],
        ),
    )
    assert reviewed["delivery"] is not None
    assert reviewed["delivery"]["goal_answered"] is False
    assert reviewed["delivery"]["pending_independent_report_review"]
    assert reviewed["free_exploration"]["goal_review"]["director_ref"]


def test_cannot_self_certify_goal_or_use_report_success_as_scientific_coverage(study):
    initialize(study)
    scientific_run(study)
    pending = study.explore("deliver", handoff())
    with pytest.raises(ValueError, match="scientific claim reviews"):
        goal_decision(
            study,
            pending,
            "accept",
            dict(
                answered=True,
                answer="Unjustified universal explanation",
                coverage={"spatial": ["report_success"], "limits": ["report_success"]},
                unresolved_questions=[],
                next_decomposition=[],
            ),
        )


def test_scope_and_search_contract_are_frozen_and_baseline_switches_are_explicit(study):
    initialize(study)
    with pytest.raises(ValueError, match="immutable"):
        ResearchService.create(
            study.root,
            study.manifest["hypothesis"],
            completion_policy="explore",
            free_exploration=dict(hypothesis_scope={"transport": "An expanded physical domain"}),
        )
    config = FreeExplorationConfig(hypothesis_scope={"a": "Domain"})
    assert widening_limit(config, 0) == 2
    assert widening_limit(config, 2) == 3
    assert widening_limit(config, 9) == 6


def test_scientific_assessment_and_surprise_ablation_are_evidence_linked(study):
    change_config(study, reward_policy="bayesian_surprise")
    initialize(study)
    name, exp, tree = scientific_run(study)
    assert tree["free_exploration"]["rollouts"][exp]["outcome"]["reward"] == 0
    result = study.explore(
        "assess",
        dict(
            direction=name,
            evidence_refs=[exp],
            explanation_contribution=0.8,
            mechanism_identification=0.9,
            counterexample_significance=0.7,
            unresolved_questions=["Boundary regime not yet covered"],
            followup_potential=0.6,
            posterior_samples=[True, True, True, True, True],
            rationale="Observed amplitude changes the frozen prior belief",
        ),
    )
    assert result["free_exploration"]["rollouts"][exp]["outcome"]["reward"] > 0
    assert result["free_exploration"]["assessments"][name]["current"]


def test_failed_execution_spends_budget_but_never_returns_scientific_reward(study):
    change_config(study, max_experiments=1)
    initialize(study)
    study.explore(
        "propose",
        {
            "directions": [
                proposal("decay"),
                proposal(
                    "limits_test",
                    "limits",
                    mechanism="Boundary mismatch changes dissipation",
                    observable="Boundary sensitivity",
                    test="Compare physical boundary models",
                ),
            ]
        },
    )
    selected = study.explore("select", {"reason": "Try the recommended contrast"})
    (study.work / "failed.py").write_text("raise RuntimeError('Synthetic execution failure')")
    run = study.run("failed.py", outputs=["result.json"], plan=selected["plan"])
    until = time.monotonic() + 10
    while study._read("experiments", run["id"])["status"] in {"queued", "running"}:
        assert time.monotonic() < until
        time.sleep(0.025)
    tree = study.explore("checkpoint")
    free = tree["free_exploration"]
    assert free["budget"]["exhausted"]
    assert free["statistics"]["root"]["visits"] == 1
    assert free["statistics"]["root"]["value_sum"] == 0
    assert free["rollouts"][run["id"]]["outcome"]["engineering_only"]
    # A retry after the budget is exhausted returns the same original receipt.
    assert study.run("failed.py", outputs=["result.json"], plan=selected["plan"])["id"] == run["id"]


def test_diagnostic_covers_initial_scheduling_without_earning_scientific_value(study):
    initialize(study)
    study.explore(
        "propose",
        {
            "directions": [
                proposal("decay"),
                proposal(
                    "limits_test",
                    "limits",
                    mechanism="Boundary terms perturb the reference model",
                    observable="Box sensitivity",
                    test="Probe the grid boundary residual",
                ),
            ]
        },
    )
    chosen = study.explore("select", {"reason": "Commission a numerical diagnostic"})
    run = study.run(
        "solver.py",
        args=["2"],
        outputs=["result.json"],
        plan=chosen["plan"],
        stage="exploration",
        purpose="diagnostic",
    )
    until = time.monotonic() + 10
    while study._read("experiments", run["id"])["status"] in {"queued", "running"}:
        assert time.monotonic() < until
        time.sleep(0.025)
    tree = study.explore("checkpoint")
    outcome = tree["free_exploration"]["rollouts"][run["id"]]["outcome"]
    assert outcome["reward"] == 0 and outcome["engineering_only"]
    assert tree["recommended"] == "limits_test"
    assert not tree["free_exploration"]["cross_branch_inferences"]
    # A diagnostic must not force repeated plans or a premature scientific claim.
    second = study.explore("select", {"reason": "Inspect the uncovered branch"})
    run2 = study.run("solver.py", args=["2"], outputs=["result.json"],
                     plan=second["plan"], stage="exploration", purpose="diagnostic")
    until = time.monotonic() + 10
    while study._read("experiments", run2["id"])["status"] in {"queued", "running"}:
        assert time.monotonic() < until
        time.sleep(0.025)
    study.explore("checkpoint")
    study.explore("propose", {"directions": [proposal(
        "feedback", question="Does the matched evolution generate a fluid response?",
        test="Evolve matched fields and measure local momentum feedback",
        mechanism="A finite-time perturbation changes the controlled fluid momentum",
    )]})
    resumed = study.explore("select", {"reason": "Advance the actual finite-time test"})
    assert resumed["active"] == "feedback"
    assert resumed["free_exploration"]["statistics"]["root"]["value_sum"] == 0


def test_explicit_split_then_merge_preserves_rollout_path_and_old_versions(study):
    change_config(study, widening_constant=3.0)
    initialize(study)
    _, exp, initial = scientific_run(study)
    split = study.explore(
        "decompose",
        dict(
            operation="split",
            rationale="Split validity into boundary and domain-size mechanisms",
            subproblems=[problem("spatial"), problem("boundary"), problem("size")],
            lineage={"boundary": ["limits"], "size": ["limits"]},
            reassignments={"limits_test": "boundary"},
            evidence_refs=[exp],
        ),
    )
    assert split["free_exploration"]["assignments"]["limits_test"] == "boundary"
    # An independent synthesis can request a structural correction based on the
    # same observations without manufacturing a fresh experimental result.
    pending = study.explore("deliver", handoff())
    goal_decision(
        study,
        pending,
        "continue",
        dict(
            answered=False,
            answer="The split does not distinguish the remaining validity questions",
            coverage={},
            unresolved_questions=["Boundary and size mechanisms remain confounded"],
            next_decomposition=["Merge boundary and size for a joint discriminating experiment"],
        ),
    )
    merged = study.explore(
        "decompose",
        dict(
            operation="merge",
            rationale="Joint validity test removes confounding between size and boundary",
            subproblems=[problem("spatial"), problem("joint_validity")],
            lineage={"joint_validity": ["boundary", "size"]},
            reassignments={"limits_test": "joint_validity"},
            evidence_refs=[exp],
        ),
    )
    free = merged["free_exploration"]
    assert [r["operation"] for r in free["decomposition_history"]] == ["initial", "split", "merge"]
    assert free["rollouts"][exp]["path"] == initial["free_exploration"]["rollouts"][exp]["path"]
    assert merged["phase"] != "macro_redecomposition"


def test_progressive_widening_cannot_be_bypassed_by_a_large_macro_or_direction_batch(study):
    with pytest.raises(ValueError, match="progressive widening"):
        study.explore(
            "decompose",
            dict(
                operation="initial",
                rationale="Excessive initial expansion",
                subproblems=[problem("a"), problem("b"), problem("c")],
            ),
        )
    initialize(study)
    rows = [
        proposal("decay"),
        proposal(
            "second",
            mechanism="Calibrated forcing perturbs diffusive response",
            observable="Impulse width",
            test="Fit the impulse response kernel",
        ),
        proposal(
            "third",
            mechanism="Transient phase mixing creates broad frequency structure",
            observable="Frequency bandwidth",
            test="Measure the temporal spectral decay",
        ),
    ]
    with pytest.raises(ValueError, match="progressive widening"):
        study.explore("propose", {"directions": rows})
    assert not study.explore()["ranking"]


def test_goal_answer_requires_distinct_current_scientific_reviews_for_all_subproblems(study):
    from tests.test_research_service import approve, completed

    initialize(study)
    study.explore(
        "propose",
        {
            "directions": [
                proposal("decay"),
                proposal(
                    "limits_test",
                    "limits",
                    mechanism="Boundary conditions set validity limits",
                    observable="Domain-size sensitivity",
                    test="Inspect the finite-domain residual",
                ),
            ]
        },
    )
    (study.work / "calc.py").write_text(demo.CALCULATION)
    commitments = {}
    for name in ("decay", "limits_test"):
        commitments[name] = study.commit(
            f"The {name} controlled amplitude lies between 0.72 and 0.73",
            source="calc.py",
            cases=[["2"]],
            acceptance="Amplitude between 0.72 and 0.73",
            direction=name,
            rationale="Independently test this bounded directional claim",
        )["id"]
    coverage = {}
    for _ in range(2):
        tree = study.explore()
        name = tree["recommended"]
        selected = study.explore(
            "select",
            dict(
                direction=name,
                claim_id=commitments[name],
                reason="Measure an independent candidate claim in the untested subproblem",
            ),
        )
        run = completed(study, args=["2"], commitment=commitments[name], plan=selected["plan"])
        request = study.review(
            [run["id"]],
            "The controlled amplitude meets its registered bound",
            claim=commitments[name],
            challenge=dict(
                strategy="Compare the numerical reference grids",
                outcome="Converged amplitude inside interval",
                experiments=[run["id"]],
            ),
        )
        approve(study, request)
        study.explore("checkpoint")
        problem_id = study.explore()["free_exploration"]["assignments"][name]
        coverage[problem_id] = [request["id"]]
    pending = study.explore("deliver", handoff())
    result = goal_decision(
        study,
        pending,
        "accept",
        dict(
            answered=True,
            answer="Both bounded subproblem criteria have current independent reviews",
            coverage=coverage,
            unresolved_questions=[],
            next_decomposition=[],
        ),
    )
    assert result["free_exploration"]["goal_answered"]
    assert result["delivery"]["goal_answered"]
    assert result["delivery"]["pending_independent_report_review"]


def test_bounded_report_review_keeps_goal_synthesis_optional_after_compute_cutoff(study):
    from conjecture_solver.research_finalization import ReportAssessment, ResearchFinalization

    change_config(study, max_experiments=1)
    initialize(study)
    scientific_run(study)
    proxy = SimpleNamespace(service=study)
    packet = {"scientific_snapshot": {"exploration": study.explore()}}
    ResearchFinalization._validate_goal_report_assessment(
        proxy,
        ReportAssessment(decision="accepted", summary="Bounded report", issues=[]),
        packet,
    )
    assert not study.explore()["free_exploration"]["goal_answered"]
    verdict = ReportAssessment(
        decision="accepted",
        summary="Bounded report",
        issues=[],
        goal_assessment=dict(
            answered=False,
            answer="One discriminating amplitude was recorded",
            coverage={},
            unresolved_questions=["Remaining validity limits are unresolved"],
            next_decomposition=["Separate finite-size and boundary effects in a future study"],
        ),
    )
    ResearchFinalization._validate_goal_report_assessment(proxy, verdict, packet)


def test_auto_discovery_surprise_matches_beta_belief_shift_rule():
    from conjecture_solver.scientific_exploration import surprisal

    unchanged_side = surprisal(
        [False, False, True, False, False], [False, False, True, True, False]
    )
    assert unchanged_side["bayesian_surprise"] > 0
    assert unchanged_side["reward"] == 0
    shifted = surprisal([False, False, True, False, False], [True] * 5)
    assert shifted["prior_beta"] == [2, 5]
    assert shifted["posterior_beta"] == [7, 5]
    assert shifted["reward"] == 1 and shifted["belief_shift"]
    assert surprisal([], [True])["reward"] == 0


def test_current_director_can_choose_another_eligible_branch_without_changing_rewards(study):
    initialize(study)
    study.explore("propose", {"directions": [proposal("decay"), proposal(
        "limits_test", "limits", mechanism="Boundary terms perturb the reference model",
        observable="Box sensitivity", test="Probe the grid boundary residual",
    )]})
    tree = study.explore("tree")
    alternative = next(r["direction"] for r in tree["ranking"]
                       if r["eligible"] and r["direction"] != tree["recommended"])
    selected_by_worker = study.explore(
        "select", {"direction": alternative, "reason": "Prefer the ready in-scope test"}
    )
    assert selected_by_worker["active"] == alternative
    (study.root / "director").mkdir(exist_ok=True)
    put(study.root / "director/director_fixture.json", dict(
        id="director_fixture", decision="replan", created_at=time.time(),
        rationale="Run " + alternative + " because its implementation is ready",
        next_action="Run the matched controlled test",
    ))
    selected = study.explore("select", dict(
        direction=alternative, reason="Follow the current independent replan",
        director_ref="director_fixture",
    ))
    assert selected["active"] == alternative
    assert not selected["free_exploration"]["cross_branch_inferences"]
    assert not selected["free_exploration"]["statistics"]


def test_selected_direction_allows_its_preregistered_numerical_controls_after_checkpoint(study):
    initialize(study)
    study.explore("propose", {"directions": [proposal("decay"), proposal(
        "limits_test", "limits", mechanism="Boundary terms perturb the reference model",
        observable="Box sensitivity", test="Probe the grid boundary residual",
    )]})
    selected = study.explore("select", {"reason": "Run matched grids under one frozen plan"})
    initial = study.run("solver.py", args=["2"], outputs=["result.json"],
                        plan=selected["plan"], stage="exploration", purpose="diagnostic")
    until = time.monotonic() + 10
    while study._read("experiments", initial["id"])["status"] in {"queued", "running"}:
        assert time.monotonic() < until
        time.sleep(0.025)
    tree = study.explore("checkpoint")
    node = next(n for n in tree["nodes"] if n["id"] == selected["active"])
    assert node["status"] == "observed"
    control = study.run("solver.py", args=["4"], outputs=["result.json"],
                        plan=selected["plan"], stage="exploration", purpose="diagnostic")
    assert control["id"] != initial["id"] and control["plan"] == initial["plan"]
    until = time.monotonic() + 10
    while study._read("experiments", control["id"])["status"] in {"queued", "running"}:
        assert time.monotonic() < until
        time.sleep(0.025)
    assert study._read("experiments", control["id"])["status"] == "succeeded"
    with pytest.raises(ValueError, match="immutable plan"):
        study.run("solver.py", args=["8"], outputs=["result.json"], stage="exploration")


def test_original_quantity_distinguishes_direct_comparison_from_prerequisite(study):
    study.explore("decompose", dict(
        operation="initial", rationale="Keep the goal quantity explicit",
        subproblems=[problem("spatial"), problem("limits")],
        target_observables={"amplitude": {"unit": "1", "definition": "Normalized mode amplitude"}},
    ))
    direct = proposal("direct", contribution_kind="direct")
    study.explore("propose", {"directions": [direct]})
    proxy = proposal("proxy", contribution_kind="direct",
                     mechanism="A calibrated field is needed as input to the evolution solver",
                     observable="Field calibration residual",
                     test="Calibrate the field from the stored reference field map",
                     metrics={"proxy": ["field.json", "x"]},
                     measurement_definitions={
                         "proxy": {"unit": "Pa", "definition": "Magnetic pressure"}
                     },
                     predictions=[], resolution=None)
    with pytest.raises(ValueError, match="declared target observable"):
        study.explore("propose", {"directions": [proxy]})
    proxy.update(contribution_kind="prerequisite")
    with pytest.raises(ValueError, match="subsequent test"):
        study.explore("propose", {"directions": [proxy]})
    proxy["bridge_test"] = "Use the measured field in the matched amplitude evolution next"
    study.explore("propose", {"directions": [proxy]})
    assert "proxy" in study.explore()["free_exploration"]["assignments"]


def linked_goal(s):
    change_config(s, goal_execution_policy="linked", widening_constant=4.0)
    return s.explore(
        "decompose",
        dict(
            operation="initial",
            rationale="Test the original observable in its necessary geometry",
            subproblems=[problem("spatial"), problem("limits")],
            target_observables={
                "amplitude": dict(
                    unit="1",
                    definition="Mode amplitude",
                    required_features={
                        "transverse": "Resolve transverse transport on the original domain"
                    },
                )
            },
        ),
    )


def test_goal_features_cannot_be_replaced_by_a_proxy_or_unreviewed_reduction(study):
    linked_goal(study)
    reduced = proposal("reduced", contribution_kind="direct")
    with pytest.raises(ValueError, match="features are missing"):
        study.explore("propose", {"directions": [reduced]})
    reduced["reduction"] = dict(
        claim="reduction_claim",
        review="review_invented",
        features=["transverse"],
        rationale="Assume transverse transport is negligible",
    )
    with pytest.raises(ValueError, match="current independent supported review"):
        study.explore("propose", {"directions": [reduced]})
    with pytest.raises(ValueError, match="concrete direct goal test"):
        study.explore(
            "propose",
            {
                "directions": [
                    proposal(
                        "unlinked",
                        contribution_kind="prerequisite",
                        bridge_test="Do an unspecified full test later",
                    )
                ]
            },
        )
    # The same reduced calculation remains useful as a declared proxy, linked to
    # a concrete original-goal experiment. It is not silently promoted to one.
    direct = proposal("full", contribution_kind="direct", model_features=["transverse"])
    proxy = proposal(
        "proxy",
        contribution_kind="prerequisite",
        bridge_to="full",
        mechanism="Analytic stability bound constrains time integration",
        observable="Maximum stable timestep",
        test="Calculate the stability limit from the discretized transport operator",
        bridge_test="Use its calibrated amplitude to set the original-domain experiment",
    )
    tree = study.explore("propose", {"directions": [direct, proxy]})
    assert {n["id"] for n in tree["nodes"]} >= {"full", "proxy"}


def test_unmeasured_full_cost_does_not_exclude_a_bounded_relevant_pilot(study):
    linked_goal(study)
    (study.work / "solver.py").write_text(
        "import sys,json\nfrom pathlib import Path\n"
        "Path('result.json').write_text(json.dumps({'amplitude':0.72589264,"
        "'actual_end_ns':float(sys.argv[1])}))\n"
    )
    full = proposal(
        "full", contribution_kind="direct", model_features=["transverse"], estimated_seconds=6000.0
    )
    pilot = proposal(
        "pilot",
        contribution_kind="numerical_control",
        pilot_for="full",
        model_features=["transverse"],
        bridge_test="Execute the same geometry for a short physical interval",
        estimated_seconds=10.0,
    )
    cheap = proposal(
        "cheap_proxy",
        contribution_kind="prerequisite",
        bridge_to="full",
        mechanism="A planar scaling approximation limits the input range",
        observable="Planar bound",
        test="Calculate an algebraic upper bound for transport amplitude",
        bridge_test="Refine a surrogate estimate for the full contrast",
        estimated_seconds=1.0,
    )
    # Make the cheap proxy superficially more attractive than the pilot.
    for outcome in cheap["outcomes"].values():
        outcome["knowledge_value"] = 1.0
    for outcome in pilot["outcomes"].values():
        outcome["knowledge_value"] = 0.1
    tree = study.explore("propose", {"directions": [full, pilot, cheap]})
    rank = {r["direction"]: r for r in tree["ranking"]}
    assert not rank["full"]["eligible"] and rank["full"]["pilot_needed"]
    assert rank["full"]["cost_basis"] == "unmeasured_forecast"
    assert tree["recommended"] == "pilot"
    chosen = study.explore("select", {"reason": "Measure original-domain feasibility first"})
    assert chosen["active"] == "pilot"
    from conjecture_solver.scientific_exploration import admission_guard

    with pytest.raises(ValueError, match="cannot be claim evidence"):
        admission_guard(study, plan=chosen["plan"], stage="evidence", timeout=5.0)
    # Test the actual admission entry point; no process is spawned on overflow.
    with pytest.raises(ValueError, match="pilot timeout"):
        Lab(study.root).analyze(
            "solver.py", args=["2"], outputs=["result.json"], plan=chosen["plan"], timeout=11.0
        )
    assert not study._all("experiments")
    admitted = Lab(study.root).analyze(
        "solver.py", args=["2"], outputs=["result.json"], plan=chosen["plan"], timeout=10.0
    )
    assert admitted["stage"] == "exploration"
    until = time.monotonic() + 10
    while time.monotonic() < until:
        cell = study.compare([admitted["id"]], {"time": ["result.json", "actual_end_ns"]})["rows"][
            0
        ]
        if cell["execution"] not in {"queued", "running"}:
            assert cell["execution"] == "succeeded"
            break
        time.sleep(0.025)
    else:
        pytest.fail("Pilot did not return a terminal receipt")
    context = {"geometry": "original_domain", "resolution": 128.0}
    progress = study.progress(
        experiment=admitted["id"],
        output="result.json",
        path="actual_end_ns",
        quantity="Physical extent",
        unit="ns",
        target=20.5,
        estimate_rate=True,
        cost_context=context,
        scaling_argument=0,
    )
    basis = dict(
        progress=progress["id"],
        context=context,
        execution=dict(source="solver.py", args=["20.5"], outputs=["result.json"]),
    )
    with pytest.raises(ValueError, match="cost_context"):
        study.explore(
            "select",
            dict(
                direction="full",
                reason="Wrong-geometry cost must not apply",
                empirical_cost={**basis, "context": {"geometry": "different_domain"}},
            ),
        )
    selected = study.explore(
        "select",
        dict(
            direction="full",
            empirical_cost=basis,
            reason="The successful prototype now supplies compatible measured throughput",
        ),
    )
    assert selected["active"] == selected["recommended"] == "full"
    node = next(n for n in selected["nodes"] if n["id"] == "full")
    assert node["estimated_seconds"] == 6000.0  # Preserve the original forecast/history.
    assert len(node["cost_calibrations"]) == 1
    row = next(r for r in selected["ranking"] if r["direction"] == "full")
    assert row["eligible"] and row["cost_basis"] == "receipt_extrapolation"
    assert row["goal_execution_stage"] == "prototype_measured"
    assert row["goal_probe_preferred"]
    assert row["estimated_seconds"] < 6000.0
    assert (
        study._read("notebook", selected["plan"])["estimated_seconds"] == row["estimated_seconds"]
    )
    assert len(study._all("experiments")) == 1
    with pytest.raises(ValueError, match="Execution differs from the receipt-calibrated plan"):
        Lab(study.root).analyze(
            "solver.py", args=["99"], outputs=["result.json"], plan=selected["plan"], timeout=10.0
        )
    assert len(study._all("experiments")) == 1
    full_run = Lab(study.root).analyze(
        "solver.py", args=["20.5"], outputs=["result.json"], plan=selected["plan"], timeout=10.0
    )
    assert full_run["binding"]["args"] == ["20.5"]


def test_fresh_linked_goal_requires_original_observables_and_preserves_legacy_snapshot(study):
    change_config(study, goal_execution_policy="linked")
    with pytest.raises(ValueError, match="target_observables"):
        initialize(study)
    change_config(study, goal_execution_policy="legacy")
    initialize(study)
    # Emulate a journal written before these optional fields existed.
    from conjecture_solver.scientific_exploration import initialize as initialize_state
    from conjecture_solver.scientific_state import Journal

    _, state = Journal(study, "active").snapshot("autonomous_exploration")
    state["goal_search"]["config"].pop("goal_execution_policy", None)
    state["goal_search"]["config"].pop("pilot_max_seconds", None)
    initialize_state(study, state)


def test_reduction_loses_scheduling_and_admission_when_its_review_is_withdrawn(study, monkeypatch):
    linked_goal(study)
    from conjecture_solver import scientific_exploration as exploration

    approved = [
        {
            "review_reduction": dict(
                claim="reduced_claim", experiments=[], verdict={"disposition": "supported"}
            )
        }
    ]
    # Test the host's reaction to independent review status; this is not an
    # actual reviewer or evidence that the proposed reduction is scientifically valid.
    monkeypatch.setattr(exploration, "_reviewed", lambda *args: (approved[0], {}, {}))
    reduced = proposal(
        "reduced",
        contribution_kind="direct",
        reduction=dict(
            claim="reduced_claim",
            review="review_reduction",
            features=["transverse"],
            rationale="The independently reviewed limit removes transverse transport",
        ),
    )
    study.explore("propose", {"directions": [reduced]})
    selected = study.explore(
        "select", {"direction": "reduced", "reason": "Use the reviewed reduction"}
    )
    approved[0] = {}
    tree = study.explore()
    row = next(r for r in tree["ranking"] if r["direction"] == "reduced")
    assert not row["eligible"] and "current independent supported review" in row["reason"]
    with pytest.raises(ValueError, match="current independent supported review"):
        exploration.admission_guard(study, plan=selected["plan"], stage="exploration", timeout=5.0)
