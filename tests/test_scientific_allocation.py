"""Research allocation responds to scoped evidence, interpretation costs and withdrawals."""

import copy
import time
from types import SimpleNamespace

import pytest

from conjecture_solver.research_service import Lab
from conjecture_solver.scientific_allocation import (
    CycleUpdate,
    DiscriminationCycle,
    allocation_projection,
    allocation_rank,
    cycle_admission,
    planning_targets,
    update_cycle,
)
from conjecture_solver.scientific_cognition import Comparison, _compare, _planning_context
from tests.test_autonomous_exploration import receipt
from tests.test_goal_exploration import initialize, proposal
from tests.test_goal_exploration import study as study


def plan(target="spatial", **changes):
    return dict(
        target=target,
        scope={
            "geometry": "periodic_1d",
            "observable": "mode_amplitude",
            "regime": "fixed_transport",
        },
        steps=[
            dict(id="run", phase="execution", seconds=5.0, purpose="Measure the matched response"),
            dict(
                id="control",
                phase="control",
                seconds=8.0,
                depends_on=["run"],
                independent=True,
                purpose="An independent resolving measurement",
            ),
            dict(
                id="interpret",
                phase="analysis",
                seconds=2.0,
                depends_on=["control"],
                purpose="Compare the response against its frozen interval",
            ),
        ],
        omitted_phases={
            "preparation": "Reuse the already checked fixture implementation",
            "review": "Planning priority only; no scientific claim is accepted",
        },
        reserve_seconds=2.0,
        exits=[
            dict(
                outcome="separated",
                conditions=[dict(metric="amplitude", upper=0.8)],
                requires_steps=["run", "control", "interpret"],
                action="deprioritize",
                next_action="Leave this scoped contrast and test the other mechanism",
            ),
            dict(
                outcome="overlap",
                conditions=[dict(metric="amplitude", lower=0.9)],
                requires_steps=["run", "control", "interpret"],
                action="pursue",
                next_action="Prioritize a new discriminating contrast in this physical scope",
            ),
        ],
        inconclusive_action="Check observations and local recovery before attributing memory",
        cost_basis="Measured fixture costs for a software regression, not plasma evidence",
        **changes,
    )


def bare_state(value=0.007):
    cycle = DiscriminationCycle.model_validate(plan()).model_dump(mode="json")
    cycle["exits"][0]["conditions"] = [dict(metric="amplitude", upper=0.02, absolute=True)]
    cycle["exits"][1]["conditions"] = [dict(metric="amplitude", lower=0.05, absolute=True)]
    owner = dict(
        id="hall",
        plan="note_hall",
        selected_at=1.0,
        subproblem="spatial",
        hypothesis_ids=["hall_only"],
        discrimination_cycle=cycle,
    )
    state = dict(directions={"hall": owner}, evidence={}, reviews={}, events=[])
    state["evidence"]["exp_signal"] = dict(
        direction="hall",
        experiment="exp_signal",
        status="checked_diagnostic",
        observed_metrics={"amplitude": value},
        sha256="signal-v1",
    )
    service = SimpleNamespace(manifest={"deadline": time.time() + 1000}, _all=lambda kind: [])
    return service, state


def complete(service, state):
    state["evidence"]["exp_control"] = dict(
        state["evidence"]["exp_signal"], experiment="exp_control", sha256="control-v1"
    )
    update_cycle(
        service,
        state,
        CycleUpdate(
            direction="hall",
            completed_steps={
                "run": ["exp_signal"],
                "control": ["exp_control"],
                "interpret": ["exp_control"],
            },
            reason="The independent resolving control and interpretation are complete",
        ),
    )


def test_qualified_small_response_reallocates_only_the_tested_scope():
    service, state = bare_state(-0.007)
    complete(service, state)
    for name, geometry in [("same_scope", "periodic_1d"), ("new_geometry", "asymmetric_2d")]:
        node = copy.deepcopy(state["directions"]["hall"])
        node.update(id=name, plan=None, selected_at=2.0)
        node["discrimination_cycle"]["scope"]["geometry"] = geometry
        state["directions"][name] = node
    ranked = allocation_rank(
        service,
        state,
        [dict(direction=n, eligible=True, fits=True) for n in ("same_scope", "new_geometry")],
        1000,
    )
    rows = {r["direction"]: r for r in ranked}
    assert not rows["same_scope"]["eligible"]
    assert rows["new_geometry"]["eligible"]
    assert allocation_projection(service, state)["hall"]["action"] == "deprioritize"
    assert state["reviews"] == {}  # A scheduling exit is not a scientific falsification.


def test_small_or_large_response_waits_for_required_controls_and_null_is_not_zero():
    for value in (-0.007, 0.2):
        service, state = bare_state(value)
        status = allocation_projection(service, state)["hall"]
        assert status["status"] == "awaiting_controls" and status["action"] is None
    service, state = bare_state(None)
    complete(service, state)
    status = allocation_projection(service, state)["hall"]
    assert status["status"] == "inconclusive" and status["action"] is None


def test_unrecovered_state_blocks_a_memory_exit_and_allows_explicit_inconclusive_handoff():
    service, state = bare_state(0.2)
    state["directions"]["hall"]["discrimination_cycle"]["exits"][1]["conditions"].append(
        dict(metric="recovery_fraction", lower=1.0)
    )
    state["evidence"]["exp_signal"]["observed_metrics"]["recovery_fraction"] = 0.0
    complete(service, state)
    assert allocation_projection(service, state)["hall"]["action"] is None
    update_cycle(
        service,
        state,
        CycleUpdate(
            direction="hall",
            inconclusive=True,
            evidence_refs=["exp_signal", "exp_control"],
            restart_conditions=[
                "Obtain a window with comparable local states or a different discriminator"
            ],
            reason="This test cannot separate continuing forcing from residual memory",
        ),
    )
    status = allocation_projection(service, state)["hall"]
    assert status["action"] == "inconclusive" and status["remaining_seconds"] == 0
    with pytest.raises(ValueError, match="planning exit"):
        cycle_admission(service, state, "hall")


def test_receipt_withdrawal_reopens_priority_and_independent_controls_cannot_reuse_receipts():
    service, state = bare_state()
    with pytest.raises(ValueError, match="distinct receipt"):
        update_cycle(
            service,
            state,
            CycleUpdate(
                direction="hall",
                completed_steps={"run": ["exp_signal"], "control": ["exp_signal"]},
                reason="Attempt to count the same execution as an independent control",
            ),
        )
    complete(service, state)
    assert allocation_projection(service, state)["hall"]["action"] == "deprioritize"
    state["evidence"]["exp_signal"]["status"] = "inconclusive"
    assert allocation_projection(service, state)["hall"]["action"] is None


def test_resumed_json_order_cannot_break_a_valid_step_graph_and_boolean_controls_are_explicit():
    service, state = bare_state(0.007)
    state["evidence"]["exp_control"] = dict(
        state["evidence"]["exp_signal"], experiment="exp_control", sha256="control-v1"
    )
    state["directions"]["hall"]["discrimination_cycle"]["exits"][0]["conditions"].append(
        {"metric": "recovery", "equals": True}
    )
    for row in state["evidence"].values():
        row["observed_metrics"] = {**row["observed_metrics"], "recovery": True}
    update_cycle(
        service,
        state,
        CycleUpdate(
            direction="hall",
            completed_steps={
                "interpret": ["exp_control"],
                "control": ["exp_control"],
                "run": ["exp_signal"],
            },
            reason="JSON mapping order differs after durable save/resume",
        ),
    )
    assert allocation_projection(service, state)["hall"]["action"] == "deprioritize"
    for row in state["evidence"].values():
        row["observed_metrics"]["recovery"] = None
    assert allocation_projection(service, state)["hall"]["action"] is None


def test_cycle_budget_reserves_the_followup_and_does_not_stop_active_jobs():
    service, state = bare_state()
    successor = copy.deepcopy(state["directions"]["hall"])
    successor.update(id="other", plan=None)
    state["directions"]["other"] = successor
    ranking = allocation_rank(
        service, state, [dict(direction="other", eligible=True, fits=True)], 30
    )
    assert not ranking[0]["eligible"]  # 17s new cycle plus 17s reserved for the selected one.
    assert "reservations" in ranking[0]["reason"]
    assert "pending" not in state  # Allocation never sends process termination commands.
    service.manifest["deadline"] = time.time() + 2
    with pytest.raises(ValueError, match="cannot fit"):
        cycle_admission(service, state, "hall")


def test_cycle_declares_dependencies_and_explains_unneeded_phases():
    invalid = plan()
    invalid["omitted_phases"] = {}
    with pytest.raises(ValueError, match="Budget every phase"):
        DiscriminationCycle.model_validate(invalid)
    invalid = plan()
    invalid["steps"][0]["depends_on"] = ["interpret"]
    with pytest.raises(ValueError, match="earlier steps"):
        DiscriminationCycle.model_validate(invalid)


def test_new_policy_requires_a_cycle_and_pilot_recalibration_keeps_followup_costs():
    service, state = bare_state()
    service.manifest["free_exploration"] = {"allocation_policy": "discrimination_cycle"}
    state["directions"]["draft"] = dict(id="draft", discrimination_cycle=None)
    rank = allocation_rank(service, state, [dict(direction="draft", eligible=True)], 100)
    assert not rank[0]["eligible"] and "discrimination_cycle" in rank[0]["reason"]
    state["directions"]["hall"]["cost_calibrations"] = [
        {"forecast": {"estimated_total_seconds": 50.0}}
    ]
    remaining = allocation_projection(service, state)["hall"]["remaining_seconds"]
    assert remaining == 62  # 50 execution + 8 control + 2 analysis + 2 reserve.


def test_worker_repairs_unmapped_forecasts_once_using_autonomous_local_targets(tmp_path):
    from conjecture_solver.research_service import ResearchService
    from conjecture_solver.scientific_workflow import ScientificWorkflow

    service = ResearchService.create(
        tmp_path / "allocation-workflow",
        "Identify a transport mechanism",
        wall_seconds=360,
        completion_policy="explore",
        execution_backend="process-cooperative",
        free_exploration={"hypothesis_scope": {"transport": "Diffusion and damping"}},
        scientific_taste={"mode": "active", "extensions": {"strategy": "active"}},
    )
    service.freeze_protocol("Keep the question, periodic geometry and original budget unchanged")
    initialize(service)
    calls = []

    def ask(task, schema, data):
        calls.append(task)
        assert data["cognition"]["planning_issue_catalog"]["agenda_limits"]["question"]
        routes = forecasts()
        for row in routes:
            row["cycle_budget"] = dict(
                preparation=1.0,
                execution=5.0,
                control=2.0,
                analysis=1.0,
                review=1.0,
                basis="Complete bounded fixture test",
            )
            if len(calls) > 1:
                row["no_gain_reason"] = "No known gain beyond explicitly declared progress"
        if len(calls) > 1:
            routes[1]["scenarios"][0]["progress"] = {"agenda_limits": 0.8}
        return dict(routes=routes)

    flow = ScientificWorkflow(service, ask, time.time() + 120)
    flow.compare_strategy()
    assert len(calls) == 2
    assert flow._state()["strategy"]["preferred"] == "change_method"
    flow.compare_strategy()
    assert len(calls) == 2
    assert not service._all("experiments") and not service._all("reviews")


def forecasts():
    return [
        dict(
            strategy=kind,
            operation="Distinct operation " + kind,
            rationale="Conditional planning forecasts, not calibrated probabilities",
            seconds=10.0,
            switch_seconds=0.0,
            scenarios=[dict(outcome="bounded finding", probability=1.0, resolves=[])],
        )
        for kind in ("deepen", "change_method", "reframe", "explore")
    ]


def strategy_state():
    agenda = dict(
        goal_search=dict(
            decompositions=[
                dict(
                    subproblems=[
                        dict(
                            id="mechanisms",
                            parent="root",
                            priority=1.0,
                            question="Which mechanism?",
                        ),
                        dict(
                            id="hall",
                            parent="mechanisms",
                            priority=1.0,
                            question="Can Hall repair distance?",
                        ),
                        dict(
                            id="history",
                            parent="mechanisms",
                            priority=1.0,
                            question="Does history change position?",
                        ),
                    ]
                )
            ]
        )
    )
    return dict(
        open_issues={"root": "P0"},
        verified={},
        splits={},
        signature="original",
        planning_issue_catalog=planning_targets(agenda),
        allocation={},
    )


def test_empty_root_forecasts_are_unknown_then_local_progress_changes_the_preference():
    service = SimpleNamespace(
        manifest={"deadline": time.time() + 1000},
        _taste_load=lambda: {},
        taste_config=lambda: SimpleNamespace(mode="active"),
    )
    state, routes = strategy_state(), forecasts()
    unknown = _compare(service, state, Comparison.model_validate(dict(routes=routes)))
    assert unknown["status"] == "needs_local_value_forecasts"
    assert all(r["expected_gain"] is None for r in unknown["routes"])
    routes[0]["scenarios"][0]["progress"] = {"agenda_hall": 0.1}
    routes[1]["scenarios"][0]["progress"] = {"agenda_history": 0.8}
    for row in routes[2:]:
        row["no_gain_reason"] = "No attainable discriminating outcome in the present scope"
    changed = _compare(service, state, Comparison.model_validate(dict(routes=routes)))
    assert changed["preferred"] == "change_method"
    assert changed["routes"][1]["expected_gain"] == pytest.approx(1.6)
    assert state["verified"] == {}  # Partial utility never resolves the root.


def test_parent_child_credit_is_not_counted_twice_and_full_cost_can_change_the_choice():
    service = SimpleNamespace(
        manifest={"deadline": time.time() + 100},
        _taste_load=lambda: {},
        taste_config=lambda: SimpleNamespace(mode="active"),
    )
    state, routes = strategy_state(), forecasts()
    for row in routes:
        row["no_gain_reason"] = "No value except the explicitly declared local progress"
    routes[0]["scenarios"][0]["progress"] = {"agenda_mechanisms": 0.5, "agenda_hall": 0.5}
    routes[1]["scenarios"][0]["progress"] = {"agenda_history": 0.9}
    routes[0]["cycle_budget"] = dict(
        preparation=5.0,
        execution=10.0,
        control=150.0,
        analysis=10.0,
        review=10.0,
        reserve=5.0,
        basis="All necessary followups, not only the 10 second solver",
    )
    result = _compare(service, state, Comparison.model_validate(dict(routes=routes)))
    assert result["routes"][0]["expected_gain"] == pytest.approx(2.0)
    assert not result["routes"][0]["eligible"]
    assert result["routes"][0]["seconds"] == 190
    assert result["preferred"] == "change_method"


@pytest.mark.parametrize("risk", [0.0, 0.25, 1.0])
def test_risk_bounds_cover_allowed_probability_changes_and_fixed_forecasts_are_exact(risk):
    service = SimpleNamespace(
        manifest={"deadline": time.time() + 1000},
        _taste_load=lambda: {},
        taste_config=lambda: SimpleNamespace(mode="active"),
    )
    routes = forecasts()
    for row in routes:
        row["no_gain_reason"] = "No benefit outside the declared conditional outcome"
    routes[0]["scenarios"] = [
        dict(
            outcome="resolved",
            probability=0.9,
            probability_lower=0.4,
            probability_upper=1.0,
            resolves=["root"],
        ),
        dict(
            outcome="unchanged",
            probability=0.1,
            probability_lower=0.0,
            probability_upper=0.6,
            resolves=[],
        ),
    ]
    result = _compare(
        service,
        strategy_state(),
        Comparison.model_validate(dict(routes=routes, risk_aversion=risk)),
    )
    lower, upper = result["routes"][0]["utility_range"]
    cost = result["opportunity_price"] * 10
    for probability in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        utility = 4 * probability - cost - risk * 4 * probability * (1 - probability)
        assert lower - 1e-10 <= utility <= upper + 1e-10
    for scenario in routes[0]["scenarios"]:
        scenario.pop("probability_lower")
        scenario.pop("probability_upper")
    fixed = _compare(
        service,
        strategy_state(),
        Comparison.model_validate(dict(routes=routes, risk_aversion=risk)),
    )
    assert fixed["routes"][0]["utility_range"] == pytest.approx(
        [fixed["routes"][0]["risk_adjusted"]] * 2
    )


def test_real_receipts_change_host_selection_and_tampering_withdraws_the_exit(study):
    from conjecture_solver.research_service import put

    initialize(study)
    reviewed_cycle = plan()
    reviewed_cycle["omitted_phases"].pop("review")
    reviewed_cycle["steps"].append(
        dict(
            id="review",
            phase="review",
            seconds=2.0,
            depends_on=["interpret"],
            purpose="Assess the bounded fixture report using the existing independent review path",
        )
    )
    first = proposal("decay", discrimination_cycle=reviewed_cycle)
    other = proposal(
        "limits_test",
        "limits",
        discrimination_cycle=plan("limits"),
        mechanism="Boundary feedback changes the signal at late times",
        observable="Late boundary response",
        test="Compare boundary sensitivity",
    )
    study.explore("propose", dict(directions=[first, other]))
    tree = study.explore(
        "select", dict(direction="decay", reason="Execute one complete comparison")
    )
    original = study.manifest["hypothesis"]
    exp = receipt(study, tree["plan"])
    study.explore("checkpoint")
    assert study.explore()["allocation"]["decay"]["action"] is None
    # A genuinely different process/receipt supplies the independent fixture control.
    job = Lab(study.root).run("solver.py", args=["3"], outputs=["result.json"], plan=tree["plan"])
    until = time.monotonic() + 15
    while time.monotonic() < until:
        control = study._read("experiments", job["id"])
        if control["status"] == "succeeded":
            break
        time.sleep(0.025)
    assert control["status"] == "succeeded"
    updated = study.explore(
        "update_cycle",
        dict(
            direction="decay",
            completed_steps={"run": [exp], "control": [job["id"]], "interpret": [job["id"]]},
            reason="Both recorded fixture measurements and the interval comparison are complete",
        ),
    )
    assert updated["allocation"]["decay"]["action"] is None
    (study.work / "RESULTS.md").write_text(
        "A bounded fixture finding; the original goal is unresolved."
    )
    request = study.assess_report(target="spatial")
    # Scripted independent assessment: tests plumbing, never a scientific acceptance claim.
    recorded = study._read("report_requests", request["id"])
    recorded.update(status="resolved", assessment={"decision": "accepted"})
    put(study.root / "report_requests" / (request["id"] + ".json"), recorded)
    updated = study.explore(
        "update_cycle",
        dict(
            direction="decay",
            completed_steps={"review": [request["id"]]},
            reason="The fixture reviewer assessed the frozen same-target report and sources",
        ),
    )
    assert updated["allocation"]["decay"]["action"] == "deprioritize"
    assert updated["recommended"] == "limits_test"
    catalog, allocations = _planning_context(study)
    assert "agenda_spatial" in catalog and allocations["decay"]["action"] == "deprioritize"
    completed_family = allocations["decay"]["family"]
    scoped = [v for v in catalog.values() if v.get("allocation_family") == completed_family]
    assert scoped and all(v["remaining_loss_fraction"] == 0 for v in scoped)
    routes = forecasts()
    for row in routes:
        row["no_gain_reason"] = "Only the declared scoped contrast can earn utility"
    routes[0]["scenarios"][0]["progress"] = {scoped[0]["id"]: 1.0}
    state = dict(strategy_state(), planning_issue_catalog=catalog, allocation=allocations)
    assert (
        _compare(study, state, Comparison.model_validate(dict(routes=routes)))["routes"][0][
            "expected_gain"
        ]
        == 0
    )
    assert study.manifest["hypothesis"] == original
    assert not study._all("reviews")
    (study.root / "experiments" / exp / "workspace/result.json").write_text('{"amplitude": 0.99}')
    assert study.explore("checkpoint")["allocation"]["decay"]["action"] is None
    refreshed, _ = _planning_context(study)
    assert refreshed[scoped[0]["id"]]["remaining_loss_fraction"] == 1
