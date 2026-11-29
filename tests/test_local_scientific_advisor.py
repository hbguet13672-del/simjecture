import hashlib
import io
import json
import time

import pytest

from conjecture_solver import local_advisor as local
from conjecture_solver.advisor_observation import canonical_executor_request


@pytest.mark.parametrize(
    ("mode", "capacity", "text", "finish", "status"),
    [
        ("active", 4096, "Check the small-angle limit.", "stop", "active"),
        ("shadow", 4096, "Check the small-angle limit.", "stop", "shadow"),
        ("active", 1030, "unused", "stop", "context_limit"),
        ("active", 4096, "<NO_ADVICE>", "stop", "abstained"),
        ("active", 4096, "Partial", "length", "incomplete_output"),
    ],
)
def test_worker_advice_preserves_full_request(monkeypatch, mode, capacity, text, finish, status):
    original = {
        "model": "worker",
        "messages": [{"role": "system", "content": "rules"}, {"role": "user", "content": "摆"}],
        "tools": [{"type": "function", "function": {"name": "measure"}}],
        "reasoning_effort": "high",
    }
    frozen = canonical_executor_request(original)
    routes, events = [], []

    def local_response(req, timeout):
        assert req.host == "127.0.0.1:18765" and timeout > 0
        route = req.selector
        routes.append(route)
        if route == "/props":
            value = {
                "default_generation_settings": {"n_ctx": capacity},
                "model_path": local.MODEL + ".gguf",
            }
        elif route == "/tokenize":
            value = {"tokens": [1] * 100}
        elif route == "/apply-template":
            req_chat = json.loads(req.data)
            assert req_chat["chat_template_kwargs"]["enable_thinking"] is False
            observation = json.loads(req_chat["messages"][1]["content"])
            payload = dict(observation["executor_request"])
            assert (
                observation["executor_request_sha256"]
                == hashlib.sha256(canonical_executor_request(payload)).hexdigest()
            )
            payload["messages"] = payload.pop("input")
            assert payload == original
            value = {"prompt": "formatted"}
        else:
            assert route == "/v1/chat/completions"
            value = {
                "usage": {"prompt_tokens": 100, "completion_tokens": 10},
                "choices": [{"message": {"content": text}, "finish_reason": finish}],
            }
        return io.BytesIO(json.dumps(value).encode())

    monkeypatch.setattr(local.local_http, "open", local_response)
    advisor = local.WorkerAdvisor(mode, time.time() + 40, lambda kind, **e: events.append(e))
    result = advisor.prepare(original, "test-id")
    assert canonical_executor_request(original) == frozen
    assert events[0]["status"] == status
    if status == "active":
        assert result["messages"][:-1] == original["messages"]
        assert text in result["messages"][-1]["content"] and result["tools"] == original["tools"]
    else:
        assert result is original
    assert ("/v1/chat/completions" in routes) == (status != "context_limit")
    next_request = advisor.prepare(original, "next")
    if status == "active":
        assert "test-id" in next_request["messages"][-1]["content"]
    else:
        assert next_request is original
    assert len(events) == 1


def test_off_and_outage_leave_worker_available(tmp_path, monkeypatch):
    work = tmp_path / "research"
    work.mkdir()
    manifest = tmp_path / "research.json"
    events = []
    manifest.write_text("{}")
    assert local.WorkerAdvisor.for_study(work, time.time() + 15, None) is None
    manifest.write_text('{"scientific_taste":{"local_advisor":"active"}}')
    advisor = local.WorkerAdvisor.for_study(work, time.time() + 15, lambda k, **e: events.append(e))

    def offline(*args, **kwargs):
        raise ConnectionRefusedError

    monkeypatch.setattr(local.local_http, "open", offline)
    current = {"messages": [{"role": "user", "content": "Question"}]}
    assert advisor.prepare(current, "initial") is current and not events
    current["messages"].extend([
        {"role": "assistant", "tool_calls": [{"id": "read", "function": {
            "name": "read_file", "arguments": {"path": "measurements.csv"}}}]},
        {"role": "tool", "tool_call_id": "read", "content": "seconds,mm\n0,2.5"},
    ])
    assert advisor.prepare(current, "test") is current
    assert events[0]["status"] == "unavailable" and "advice" not in events[0]


def test_resolution_check_keeps_useful_advice_and_labels_subthreshold_value():
    proposal = {
        "name": "propose_research_direction",
        "arguments": {
            "direction": {
                "resolution": {
                    "predicted_difference": 0.0006,
                    "measurement_resolution": 0.01,
                    "unit": "relative period",
                },
                "controls": ["Keep the small-angle comparison."],
            }
        },
    }
    text = "Action:\n" + json.dumps(proposal)
    check = local.check_resolution(text)
    assert check["ratio"] == pytest.approx(0.06)
    message = local.decision_message(text, check)
    assert text in message and "0.06" in message
    assert local.check_resolution("Try a small-angle control.") is None
    proposal["arguments"]["direction"]["resolution"]["measurement_resolution"] = 0
    assert local.check_resolution(json.dumps(proposal)) is None


def test_protected_report_budget_is_reserved_for_worker_and_reviewer(tmp_path):
    work = tmp_path / "research"
    work.mkdir()
    (tmp_path / "research.json").write_text('{"scientific_taste":{"local_advisor":"active"}}')
    turn = tmp_path / "turn-report-001-draft"
    turn.mkdir()
    (turn / "purpose.json").write_text('{"role":"report_writer"}')
    assert local.WorkerAdvisor.for_study(work, time.time() + 60, None, study_turn=turn) is None
