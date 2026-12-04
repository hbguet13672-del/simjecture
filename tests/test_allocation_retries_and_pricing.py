"""Repeated controls and attainable opportunity costs across complete cycles."""

import copy
import time
from types import SimpleNamespace

import pytest

from conjecture_solver.scientific_allocation import CycleUpdate, allocation_projection, update_cycle
from conjecture_solver.scientific_cognition import Comparison, _compare
from tests.test_scientific_allocation import bare_state, complete, forecasts, strategy_state


def test_independent_control_retries_after_analysis_remain_idempotent():
    service, state = bare_state()
    complete(service, state)
    saved = copy.deepcopy(state)
    for steps in [
        dict(control=["exp_control"]),
        dict(interpret=["exp_control"], control=["exp_control"], run=["exp_signal"]),
    ]:
        update_cycle(
            service,
            state,
            CycleUpdate(
                direction="hall",
                completed_steps=steps,
                reason="Retry completed steps after durable checkpoint recovery",
            ),
        )
        assert state == saved
        assert allocation_projection(service, state)["hall"]["action"] == "deprioritize"


def test_retry_revalidates_evidence_and_cannot_substitute_its_predecessor():
    service, state = bare_state()
    complete(service, state)
    before = copy.deepcopy(state)
    with pytest.raises(ValueError, match="distinct receipt"):
        update_cycle(
            service,
            state,
            CycleUpdate(
                direction="hall",
                completed_steps=dict(control=["exp_signal"]),
                reason="Try substituting the original execution for its independent control",
            ),
        )
    assert before == state
    state["evidence"]["exp_control"]["status"] = "inconclusive"
    with pytest.raises(ValueError, match="current same-direction"):
        update_cycle(
            service,
            state,
            CycleUpdate(
                direction="hall",
                completed_steps=dict(control=["exp_control"]),
                reason="Retry a control whose recorded evidence was subsequently withdrawn",
            ),
        )
    assert allocation_projection(service, state)["hall"]["action"] is None


def test_legacy_cycle_without_edges_still_requires_a_distinct_execution_control():
    service, state = bare_state()
    for step in state["directions"]["hall"]["discrimination_cycle"]["steps"]:
        step["depends_on"] = []
    complete(service,state)
    update_cycle(service,state,CycleUpdate(direction="hall",
                 completed_steps=dict(control=["exp_control"]),
                 reason="Legacy cycle retries after analysis used the independent result"))
    with pytest.raises(ValueError,match="distinct receipt"):
        update_cycle(service,state,CycleUpdate(direction="hall",
                     completed_steps=dict(control=["exp_signal"]),
                     reason="Cannot reuse the ordinary execution even without dependency edges"))


def comparison(routes, remaining=11570.5):
    service = SimpleNamespace(
        manifest=dict(deadline=time.time() + remaining),
        _taste_load=lambda: {},
        taste_config=lambda: SimpleNamespace(mode="active"),
    )
    return _compare(service, strategy_state(), Comparison.model_validate(dict(routes=routes)))


def test_local_gain_competes_with_attainable_routes_not_the_entire_root():
    routes = forecasts()
    for route in routes:
        route["no_gain_reason"] = "Only the explicitly forecast local decision can gain utility"
    for route, gain, seconds in zip(
        routes, [0.209, 0.05, 0.01, 2.0], [3750, 2000, 1000, 20000], strict=True
    ):
        route["seconds"] = seconds
        route["scenarios"][0]["progress"] = {"agenda_hall": gain / 2}
    result = comparison(routes)
    assert result["preferred"] == "deepen"
    assert result["opportunity_price"] == pytest.approx(0.05 / 2000)
    assert result["root_budget_price"] * 3750 > 0.209
    assert result["routes"][0]["risk_adjusted"] > 0
    assert not result["routes"][3]["eligible"]
    assert result["routes"][0]["gain_rate"] == pytest.approx(0.209 / 3750)


def test_equal_positive_routes_can_be_recommended_without_false_robustness():
    routes = forecasts()
    for route in routes:
        route["scenarios"][0]["progress"] = {"agenda_hall": 0.2}
    result = comparison(routes)
    assert result["preferred"] is not None and not result["robust_preference"]
    assert result["routes"][0]["risk_adjusted"] == pytest.approx(0)
    assert result["routes"][0]["risk_adjusted_gain"] > 0
    assert comparison(routes, remaining=5)["preferred"] is None


def test_unknown_alternative_blocks_robustness_and_zero_benefit_does_not_force_action():
    routes = forecasts()
    routes[0]["scenarios"][0]["progress"] = {"agenda_hall": 0.5}
    result = comparison(routes)
    assert result["preferred"] == "deepen" and not result["robust_preference"]
    assert result["status"] == "needs_local_value_forecasts"
    for route in routes:
        route["scenarios"][0].pop("progress", None)
        route["no_gain_reason"] = "No forecast outcome changes a decision in the present scope"
    assert comparison(routes)["preferred"] is None
