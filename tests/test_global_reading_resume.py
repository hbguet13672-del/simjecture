"""An independent full reader keeps its frozen snapshot across bounded slices."""

import json
import time
from concurrent.futures import Future
from pathlib import Path

import pytest

from conjecture_solver import global_goal_review as review
from conjecture_solver.research_service import put
from conjecture_solver.review_assets import read_asset
from conjecture_solver.review_reading import ReadingGate
from tests.test_global_goal_review import origin, verdict
from tests.test_global_goal_review import sup as sup
from tests.test_review_reading import finish_gate


def prepare(sup, monkeypatch, timeout_slices=1):
    review.configure(sup.service, dict(require_full_read=True))
    (sup.service.work / "observations.txt").write_text("Measured trajectory remains uncertain.")
    calls = []

    def launch(runner, directory, prompt):
        calls.append(directory)
        required = runner.required_reading
        gate = ReadingGate(sup.root, Path(required["path"]).parent, required["sha256"])
        if len(calls) <= timeout_slices:
            digest = next(iter(gate.entries))
            size = gate.entries[digest]["reference"]["bytes"]
            offset = 0
            while offset < size:
                page = read_asset(sup.root, digest, offset=offset)
                gate.delivered(page)
                offset += page["bytes"]
            gate.note(digest, "The initial complete source retains physical uncertainty.",
                      "It frames the original goal without accepting the causal claim.")
            gate.save_context([dict(role="user", content="Read all existing sources"),
                               dict(role="assistant", content="Preserved independent reading")],
                              dict(model="reviewer", base_url="http://localhost:1"))
            (directory / "response.json").write_text("Original partial review trace\n")
            return 124
        assert gate.status()["read_and_interpreted"] == 1
        saved = gate.load_context(dict(model="reviewer", base_url="http://localhost:1"))
        assert saved[-1]["content"] == "Preserved independent reading"
        finish_gate(gate)
        (directory / "response.json").write_text(json.dumps(dict(
            type="item.completed", item=dict(type="agent_message", text=json.dumps(verdict()))
        )) + "\n" + json.dumps(dict(type="turn.completed", usage={})) + "\n")
        return 0

    monkeypatch.setattr(sup, "launch_global_reviewer", launch)
    sup.global_review_tick(now=origin(sup) + 3600)
    first = sup._global_review_pending
    assert first["future"].result(timeout=5) == 124
    return first, calls


def test_timeout_resumes_same_inventory_context_and_preserves_original_trace(sup, monkeypatch):
    first, calls = prepare(sup, monkeypatch)
    manifest = first["body"]["required_reading"]
    assert not sup.global_review_tick(now=origin(sup) + 3601)
    second = sup._global_review_pending
    assert second is not first and second["directory"] != first["directory"]
    assert second["body"]["required_reading"] == manifest
    assert (first["directory"] / "response.json").read_text() == "Original partial review trace\n"
    assert second["future"].result(timeout=5) == 0
    sup.global_review_tick(now=origin(sup) + 3602)
    state = review.read(review.folder(sup.service) / "state.json")
    assert "pending" not in state and "last_error" not in state
    assert review.read(review.folder(sup.service) / "latest.json")["status"] == "applied"
    assert len(calls) == 2


@pytest.mark.parametrize("stop", ["cancelled", "disabled", "deadline", "provider_error"])
def test_reading_retry_respects_operator_control_budget_and_failure_class(sup, monkeypatch, stop):
    first, calls = prepare(sup, monkeypatch)
    if stop == "cancelled":
        first["runner"].cancelled = True
    elif stop == "disabled":
        state = review.read(review.folder(sup.service) / "state.json")
        state["config"]["enabled"] = False
        put(review.folder(sup.service) / "state.json", state)
    elif stop == "deadline":
        manifest = dict(sup.service.manifest)
        manifest["finalization_policy"] = dict(compute_deadline=time.time() - 1)
        put(sup.root / "research.json", manifest)
    assert not sup.continue_global_reading(first, 1 if stop == "provider_error" else 124)
    assert len(calls) == 1


def test_supervisor_recovery_preserves_frozen_reading_progress(sup, monkeypatch):
    first, calls = prepare(sup, monkeypatch)
    sup._global_review_pending = None  # Same durable situation after a controller restart.
    sup.recover_global_review()
    state = review.read(review.folder(sup.service) / "state.json")
    assert state["pending"]["status"] == "resume_ready"
    assert state["last_slot"] == 1
    sup.global_review_tick(now=origin(sup) + 3601)
    resumed = sup._global_review_pending
    assert resumed["body"]["required_reading"] == first["body"]["required_reading"]
    assert resumed["future"].result(timeout=5) == 0
    sup.global_review_tick(now=origin(sup) + 3602)
    assert len(calls) == 2
    assert "pending" not in review.read(review.folder(sup.service) / "state.json")


def test_multiple_time_slices_keep_the_original_adjudication_binding(sup, monkeypatch):
    first, calls = prepare(sup, monkeypatch, timeout_slices=2)
    sup.global_review_tick(now=origin(sup) + 3601)
    second = sup._global_review_pending
    assert second["future"].result(timeout=5) == 124
    sup.global_review_tick(now=origin(sup) + 3602)
    third = sup._global_review_pending
    assert third["future"].result(timeout=5) == 0
    assert third["body"] == first["body"]
    state = review.read(review.folder(sup.service) / "state.json")
    assert state["pending"]["directory"] == first["body"]["invocation"]
    assert state["pending"]["active_directory"] == str(third["directory"])
    sup.global_review_tick(now=origin(sup) + 3603)
    assert len(calls) == 3
    assert review.read(review.folder(sup.service) / "latest.json")["status"] == "applied"


@pytest.mark.parametrize("category", ["transient", "quota"])
def test_expired_slice_classified_as_provider_failure_only_resumes_timeouts(
    sup, monkeypatch, category
):
    from conjecture_solver.provider_retry import ProviderFailure

    first, calls = prepare(sup, monkeypatch)
    first["runner"].state["deadline"] = time.time() - 1
    failure = Future()
    failure.set_exception(ProviderFailure(category, returncode=124))
    first["future"] = failure
    sup.global_review_tick(now=origin(sup) + 3601)
    if category == "transient":
        resumed = sup._global_review_pending
        assert resumed is not first and resumed["future"].result(timeout=5) == 0
        sup.global_review_tick(now=origin(sup) + 3602)
        assert len(calls) == 2
        assert review.read(review.folder(sup.service) / "latest.json")["status"] == "applied"
    else:
        assert sup._global_review_pending is None and len(calls) == 1
        assert "quota" in review.read(review.folder(sup.service) / "state.json")["last_error"]


@pytest.mark.parametrize("explicit_timeout", [False, True])
def test_child_integer_deadline_requires_explicit_timeout_protocol(
    sup, monkeypatch, explicit_timeout
):
    from conjecture_solver.provider_retry import ProviderFailure

    first, calls = prepare(sup, monkeypatch)
    first["runner"].state["deadline"] = time.time() + 1
    if explicit_timeout:
        (first["directory"] / "response.json").write_text(json.dumps(dict(
            type="result", is_error=True, result="Agent time budget reached"
        )) + "\n")
    failure = Future()
    failure.set_exception(ProviderFailure("transient", returncode=124))
    first["future"] = failure
    sup.global_review_tick(now=origin(sup) + 3601)
    if explicit_timeout:
        resumed = sup._global_review_pending
        assert resumed is not first and resumed["future"].result(timeout=5) == 0
        sup.global_review_tick(now=origin(sup) + 3602)
        assert len(calls) == 2
    else:
        assert sup._global_review_pending is None and len(calls) == 1
