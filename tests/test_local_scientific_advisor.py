import hashlib
import io
import json
import time

import pytest

from conjecture_solver import local_advisor as local
from conjecture_solver.advisor_observation import canonical_executor_request


def decision_receipt(call_id="choice", first="model A"):
    return [
        {"role": "assistant", "tool_calls": [{"id": call_id, "function": {
            "name": "research_direction", "arguments": {"action": "propose"},
        }}]},
        {"role": "tool", "tool_call_id": call_id, "content": json.dumps({"nodes": [
            {"kind": "direction", "status": "open", "mechanism": first, "test": "test A"},
            {"kind": "direction", "status": "open", "mechanism": "model B", "test": "test B"},
        ]})},
    ]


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


@pytest.mark.parametrize("policy", ["reviewed", "science_first"])
def test_off_and_outage_leave_worker_available(tmp_path, monkeypatch, policy):
    work = tmp_path / "research"
    work.mkdir()
    manifest = tmp_path / "research.json"
    events = []
    manifest.write_text("{}")
    assert local.WorkerAdvisor.for_study(work, time.time() + 15, None) is None
    manifest.write_text(json.dumps({"workflow_policy": policy,
                                    "scientific_taste": {"local_advisor": "active"}}))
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
    assert advisor.prepare(current, "read") is current and not events
    current["messages"].extend(decision_receipt())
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


@pytest.mark.parametrize(
    ("command", "output", "expected"),
    [
        ("grep -inE 'Hall|shock' paper2023.txt", "Exit code: 0\nHall", "paper2023.txt"),
        ("cat SOURCES.txt; cat athena/TOOL.md", "Exit code: 0\nsource list", None),
        ("grep 'shock' paper2023.txt", "Exit code: 1\n", None),
        ("cat paper2023.txt", "Exit code: 0\n", None),
    ],
)
def test_terminal_scientific_source_needs_a_successful_material_read(
    command, output, expected
):
    assert local.terminal_scientific_source(command, output) == expected


def test_scientific_boundary_recognizes_native_terminal_and_proposal_receipts():
    messages = [
        {
            "role": "assistant",
            "tool_calls": [{
                "id": "source",
                "function": {
                    "name": "terminal",
                    "arguments": {"command": "grep 'shock' paper2023.txt"},
                },
            }],
        },
        {"role": "tool", "tool_call_id": "source", "content": "Exit code: 0\nshock"},
    ]
    assert local.scientific_boundary(messages) == {
        "source_tool": "terminal", "path": "paper2023.txt", "call_id": "source",
    }
    messages.extend([
        {
            "role": "assistant",
            "tool_calls": [{
                "id": "proposal",
                "function": {"name": "research_direction", "arguments": {"action": "propose"}},
            }],
        },
        {"role": "tool", "tool_call_id": "proposal", "content": '{"ok": true}'},
    ])
    assert local.scientific_boundary(messages)["call_id"] == "proposal"


def test_protected_report_budget_is_reserved_for_worker_and_reviewer(tmp_path):
    work = tmp_path / "research"
    work.mkdir()
    (tmp_path / "research.json").write_text('{"scientific_taste":{"local_advisor":"active"}}')
    turn = tmp_path / "turn-report-001-draft"
    turn.mkdir()
    (turn / "purpose.json").write_text('{"role":"report_writer"}')
    assert local.WorkerAdvisor.for_study(work, time.time() + 60, None, study_turn=turn) is None

@pytest.mark.parametrize("over_limit", [False, True, "latency"])
def test_paging_reads_original_counterevidence_and_preserves_worker_request(
    tmp_path, monkeypatch, over_limit,
):
    work = tmp_path / "research"
    work.mkdir()
    (tmp_path / "research.json").write_text('{"scientific_taste":{"local_advisor":"active"}}')
    events, renders, generations = [], [], []
    advisor = local.WorkerAdvisor.for_study(work, time.time() + 50, lambda _, **e: events.append(e))
    old = ("old observation\n" * 1000
           + "hidden_counterexample: gap = 0.5 mm; not Hall evidence.\n"
           + "end observation\n" * 1000)
    latest = "Exit code: 0\n" + "raw scientific material " * 350
    def read(call_id, path, output):
        return [
            {"role": "assistant", "tool_calls": [{"id": call_id, "function": {
                "name": "terminal", "arguments": json.dumps({"command": "cat " + path}),
            }}]},
            {"role": "tool", "tool_call_id": call_id, "content": output},
        ]
    original = {"model": "executor", "tools": [{"function": {"name": "terminal"}}],
                "messages": [{"role": "system", "content": "All rules"},
                             {"role": "user", "content": "Research goal"},
                             *read("read1", "SOURCES.txt", old),
                             *read("read2", "data.csv", latest), *decision_receipt()]}
    copy = canonical_executor_request(original)
    def fake(req, timeout):
        if req.selector == "/props":
            value = {"default_generation_settings": {
                        "n_ctx": 131072 if over_limit == "latency" else 4096},
                     "model_path": local.MODEL + ".gguf"}
        elif req.selector == "/apply-template":
            obs = json.loads(json.loads(req.data)["messages"][1]["content"])
            if obs["observation_schema"] == "full_executor_request_v1":
                payload = obs["executor_request"]
                assert payload["tools"] == original["tools"]
                assert payload["input"] == original["messages"]
            else:
                assert obs["observation_schema"] == "paged_executor_request_v1"
                assert "executor_request" not in obs
                assert obs["serialized_wire_payload_complete_in_prompt"] is False
                assert "hidden_counterexample" not in json.dumps(obs)
            renders.append(obs)
            value = {"prompt": "complete"}
        elif req.selector == "/tokenize":
            value = {"tokens": [1] * (
                (62000 if over_limit == "latency" else 3500)
                if over_limit and len(renders) == 1 else 100)}
        else:
            chat = json.loads(req.data)
            generations.append(chat)
            advice = "Use the 0.5 mm counterexample; Hall attribution is not established."
            content = advice
            def control(operation, **args):
                return json.dumps(dict(operation=operation, **dict({
                    "source_id": "", "offset": 0, "max_bytes": 2048, "query": "", "limit": 4,
                }, **args)))
            if over_limit and len(generations) == 1:
                content = control("search_advisor_sources", query="hidden_counterexample")
            elif over_limit and len(generations) == 2:
                search = next(json.loads(row["content"])["advisor_archive_result"]
                              for row in reversed(chat["messages"])
                              if "advisor_archive_result" in row.get("content", ""))
                hit = search["matches"][0]
                assert "0.5 mm" in hit["text"]
                content = control("read_advisor_source", source_id=hit["source_id"],
                                  offset=hit["offset"])
            elif over_limit and len(generations) == 3:
                raw_page = next(json.loads(row["content"])["advisor_archive_result"]
                                for row in reversed(chat["messages"])
                                if "advisor_archive_result" in row.get("content", ""))
                assert "gap = 0.5 mm; not Hall evidence" in raw_page["text"]
                final_phase = (chat["response_format"]["json_schema"]["name"]
                               == "paged_advisor_advice_v1")
                content = json.dumps({"advice": advice}) if final_phase else control("finish")
            elif over_limit:
                content = json.dumps({"advice": advice})
            value = {"usage": {"prompt_tokens": 100, "completion_tokens": 12}, "choices": [{
                "finish_reason": "stop", "message": {"content": content},
            }]}
        return io.BytesIO(json.dumps(value).encode())
    monkeypatch.setattr(local.local_http, "open", fake)
    result = advisor.prepare(original, "r")
    assert canonical_executor_request(original) == copy
    assert renders[0]["executor_request"]["input"] == original["messages"]
    if over_limit:
        assert len(generations) == (4 if over_limit == "latency" else 3)
        assert [c["name"] for c in events[0]["retrieval_calls"]] == [
            "search_advisor_sources", "read_advisor_source",
        ]
        saved = json.loads((work / events[0]["complete_request_path"]).read_text())
        assert saved["input"] == original["messages"] and saved["tools"] == original["tools"]
        assert events[0]["original_prompt_tokens_preflight"] == (
            62000 if over_limit == "latency" else 3500)
        assert events[0]["paging_trigger"] == (
            "local_prefill_time_budget" if over_limit == "latency" else "physical_context_limit")
        assert events[0]["executor_request_sha256"] == hashlib.sha256(
            canonical_executor_request(saved)).hexdigest()
        assert events[0]["usage"]["prompt_tokens"] == (400 if over_limit == "latency" else 300)
        assert "partly supplied or unread" in result["messages"][-1]["content"]
    else:
        assert len(renders) == 1 and not (work / "tool_logs").exists()
    assert result["messages"][:-1] == original["messages"]
    assert result["tools"] == original["tools"]
    with pytest.raises(ValueError, match="first"):
        advisor.review_batch([])
    assert events[0]["original_chat_sha256"] == hashlib.sha256(copy).hexdigest()

def test_same_decision_is_deduplicated_across_turns_and_new_evidence_can_reopen(
    tmp_path, monkeypatch,
):
    work = tmp_path / "research"
    work.mkdir()
    (tmp_path / "research.json").write_text('{"scientific_taste":{"local_advisor":"shadow"}}')
    events = []
    def make():
        return local.WorkerAdvisor.for_study(work, time.time()+50, lambda _, **e: events.append(e))
    def respond(req, timeout):
        routes = {
            "/props": {"default_generation_settings": {"n_ctx": 4096},
                       "model_path": local.MODEL+".gguf"},
            "/apply-template": {"prompt": "compare options"},
            "/tokenize": {"tokens": [1]*100},
            "/v1/chat/completions": {"usage": {"prompt_tokens": 100}, "choices": [
                {"message": {"content": "Use a matched control."}, "finish_reason": "stop"},
            ]},
        }
        return io.BytesIO(json.dumps(routes[req.selector]).encode())
    monkeypatch.setattr(local.local_http, "open", respond)
    messages = [{"role": "user", "content": "Determine the discriminating test."}]
    request = {"messages": messages, "tools": []}
    advisor = make()
    advisor.prepare(request, "start")
    assert not events
    messages.extend(decision_receipt())
    advisor.prepare(request, "a")
    messages.extend(decision_receipt("reread"))
    advisor.prepare(request, "b")
    make().prepare(request, "c")
    assert [e["status"] for e in events] == ["shadow"]
    measured = {"rows": [{"id": "exp_1", "execution": "succeeded", "metrics": {
        "gap_mm": {"status": "available", "value": 0.5},
    }}]}
    messages.extend([
        {"role": "assistant", "tool_calls": [{"id": "measure", "function": {
            "name": "research_direction", "arguments": {"action": "measure"},
        }}]},
        {"role": "tool", "tool_call_id": "measure", "content": json.dumps(measured)},
    ])
    advisor.prepare(request, "d")
    make().prepare(request, "e")
    assert [e["scientific_boundary"]["kind"] for e in events] == [
        "competing_directions", "measured_result",
    ]

def test_new_competitors_after_a_previously_reviewed_measurement_can_trigger():
    receipt = decision_receipt()
    tree = json.loads(receipt[1]["content"])
    tree["nodes"][0]["observations"] = [{
        "experiment": "exp_prior", "status": "checked_observation",
        "observed_metrics": {"position_mm": 0.5},
    }]
    receipt[1]["content"] = json.dumps(tree)
    first = local.decision_boundary(receipt)
    assert first["kind"] == "measured_result"
    second = local.decision_boundary(receipt, {first["decision_sha256"]}, first["evidence"])
    assert second["kind"] == "competing_directions"
    seen = {first["decision_sha256"], second["decision_sha256"]}
    assert local.decision_boundary(receipt, seen, first["evidence"]) is None
    tree["nodes"][1]["test"] = "New physical intervention"
    receipt[1]["content"] = json.dumps(tree)
    new = local.decision_boundary(receipt, seen, first["evidence"])
    assert new["kind"] == "competing_directions"
    assert new["decision_sha256"] not in seen
