"""Decision-level regressions use synthetic forecasts and a real diffusion receipt process."""

import copy
import importlib.util
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from conjecture_solver.research_service import ResearchService
from conjecture_solver.scientific_cognition import (
    cognition_checkpoint,
    cognition_command,
    cognition_schema,
    context_projection,
    director_frontier,
    helper_context,
)
from conjecture_solver.scientific_state import SourceView

SPEC = importlib.util.spec_from_file_location(
    "cognitive_demo",
    Path(__file__).resolve().parents[1] / "development/harness/fixtures/scientific_taste/demo.py",
)
DEMO = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DEMO)


class Study:
    def __init__(self):
        now = time.time()
        self.manifest = {
            "hypothesis": "Estimate the damping coefficient.",
            "operator_protocol": "Physical constraint: mass conservation\nPreference: hidden",
            "created_at": now - 120,
            "deadline": now + 180,
        }
        self.records = {"experiments": [], "reviews": [], "notebook": [{"id": "note_initial"}]}
        self.mode = "active"
        self.taste = dict(issues={}, mechanisms={}, searches={}, feedback={})

    def frozen_taste_config(self):
        return SimpleNamespace(legacy_modes={})

    def _all(self, kind):
        return self.records.get(kind, [])

    def global_evidence_holds(self):
        return {}

    def _taste_load(self):
        return self.taste

    def taste_config(self):
        return SimpleNamespace(mode=self.mode)


def command(study, store, module, op, **payload):
    return cognition_command(module, op, payload, store, service=study)


def test_verified_diffusion_receipt_replay_and_tamper(tmp_path):
    # The process runs an actual solver. record_verdict is exercised via the demo's
    # explicitly labelled mock reviewer; this test cannot establish a scientific effect.
    path = tmp_path / "diffusion"
    DEMO.run_demo(path, mock_review=True)
    service = ResearchService(path)
    store = {}
    modules = {"progress", "stagnation", "context", "isolation", "visibility"}
    data = cognition_checkpoint(service, store, modules)
    facts = data["progress"]["verified"]
    assert any(r["kind"] == "supported_claim" for r in facts.values()), data
    assert "resolved_issue/issue_decay" in facts
    assert data["progress"]["provisional_splits"]
    assert data["director_review_key"] is None
    before = copy.deepcopy(store)
    cognition_checkpoint(service, store, modules)
    assert store == before
    obs = helper_context(service, store, modules)
    assert obs["observations"]
    assert set(obs) == {"goal", "observations", "constraints"}
    full = context_projection(service, store, modules, audience="review")
    assert any(r["kind"] == "verified_fact" for r in full["entries"])
    assert any(r["kind"] == "tentative_explanation" for r in full["entries"])
    assert "entries" not in obs
    experiment = service._all("experiments")[0]["id"]
    artifact = path / "experiments" / experiment / "workspace" / "result.json"
    artifact.write_text('{"amplitude": 1000}')
    # Even between checkpoints no stale scalar reaches a new isolated helper.
    assert helper_context(service, store, modules)["observations"] == []
    data = cognition_checkpoint(service, store, modules)
    assert data["progress"]["verified"] == {}
    assert data["progress"]["errors"]
    assert store["cognitive_history"][-1]["withdrawn"]


def test_plateau_uses_opportunity_and_deduplicated_parallel_execution():
    service, store = Study(), {}
    t = service.manifest["created_at"]
    service.taste["searches"]["s"] = dict(
        selected="current",
        candidates=[
            {"candidate_id": "cheap_but_ineligible", "estimated_seconds": 1},
            {"candidate_id": "other", "estimated_seconds": 30},
        ],
        ranking=[
            dict(candidate="cheap_but_ineligible", eligible=False),
            dict(candidate="other", eligible=True),
        ],
    )

    def run(i, a, b):
        return dict(id=i, status="succeeded", started_at=t + a, finished_at=t + b)

    service.records["experiments"] = [run("x", 0, 20), run("y", 2, 20)]
    assert not cognition_checkpoint(service, store, {"stagnation"})["director_review_key"]
    service.records["experiments"].append(run("z", 20, 40))
    report = cognition_checkpoint(service, store, {"stagnation"})
    assert report["execution_seconds_without_new_frontier"] == 40
    assert report["alternative_seconds"] == 30
    event = report["director_review_key"]
    assert (
        event
        and cognition_checkpoint(service, store, {"stagnation"})["director_review_key"] == event
    )
    assert director_frontier(service, store, {"stagnation"})["observed_plateau_seconds"] == 40
    service.records["reviews"].append(dict(id="review_z", status="queued", experiments=["z"]))
    assert not cognition_checkpoint(service, store, {"stagnation"})["director_review_key"]
    assert not cognition_checkpoint(service, store, {"progress"})["director_review_key"]


def test_forecast_conditional_on_real_issues_remaining_budget_and_outcome_uncertainty():
    service, store = Study(), {}
    service.taste["issues"]["issue_a"] = dict(status="open", priority="P0")

    def route(kind, p, seconds):
        return dict(
            strategy=kind,
            operation="execute " + kind,
            rationale="Effects conditional on assay",
            seconds=seconds,
            switch_seconds=2.0,
            scenarios=[
                dict(outcome="resolved", probability=p, resolves=["issue_a"]),
                dict(outcome="inconclusive", probability=1 - p, resolves=[]),
            ],
        )

    routes = [
        route("deepen", 0.1, 10.0),
        route("change_method", 0.85, 20.0),
        route("reframe", 0.3, 20.0),
        route("explore", 1.0, 5000.0),
    ]
    comparison = command(service, store, "strategy", "compare", routes=routes)
    assert comparison["preferred"] == "change_method" and comparison["robust_preference"]
    assert not comparison["routes"][3]["eligible"]
    assert comparison["routes"][1]["downside"] > 0
    assert (
        director_frontier(service, store, {"strategy"})["strategy"]["preferred"] == "change_method"
    )
    service.manifest["deadline"] = time.time() + 14.0
    assert command(service, store, "strategy", "status")["preferred"] == "deepen"
    service.manifest["deadline"] = time.time() + 10.0
    assert command(service, store, "strategy", "status")["preferred"] is None
    bad = copy.deepcopy(routes)
    bad[0]["scenarios"][0]["resolves"] = ["invented"]
    with pytest.raises(ValueError, match="unknown issue"):
        command(service, store, "strategy", "compare", routes=bad)


def test_ace_lineage_counters_batch_atomicity_scoped_semantic_refinement_and_phase_schedule():
    service, store = Study(), {}
    trace = dict(
        task="Measure damping",
        action="fit time series",
        observed_result="usable first pass",
        sources=["notebook/note_initial"],
    )
    tid = command(service, store, "context", "trace", **trace)["trace"]
    rid = command(
        service,
        store,
        "context",
        "reflect",
        trace=tid,
        diagnosis="Baseline lacked control",
        lesson="Vary the boundary condition",
        boundary="Small amplitudes only",
    )["reflection"]

    def edit(name, text):
        return dict(
            operation="add",
            item=name,
            expected_revision=0,
            kind="tentative_explanation",
            text=text,
            scope="linear regime",
            stance="conditional",
            embedding=dict(encoder="fixture", values=[0.0, 1.0]),
        )

    a, b = (
        edit("alpha", "Linear damping governs decay"),
        edit("beta", "The decay tracks linear drag"),
    )
    delta = command(service, store, "context", "curate", reflection=rid, edits=[a, b])
    assert delta["semantic_neighbors"]["beta"][0]["item"] == "alpha"
    assert command(service, store, "context", "curate", reflection=rid, edits=[a, b]) == delta
    command(service, store, "context", "trace", **trace, helpful=["beta"])
    command(service, store, "context", "trace", **trace, helpful=["beta"])
    assert len(store["playbook"]["items"]["beta"]["helpful"]) == 1
    merge = b | dict(
        operation="merge",
        expected_revision=1,
        merge_into="alpha",
        target_revision=1,
        equivalence_reason="Both normalize the same linear term under these conditions",
    )
    command(service, store, "context", "curate", reflection=rid, edits=[merge])
    assert len(store["playbook"]["items"]["alpha"]["helpful"]) == 1
    snap = copy.deepcopy(store)
    with pytest.raises(ValueError, match="Stale"):
        command(
            service,
            store,
            "context",
            "curate",
            reflection=rid,
            edits=[
                edit("gamma", "Novel alternate explanation"),
                a | dict(operation="revise", expected_revision=1),
            ],
        )
    assert store == snap
    with pytest.raises(ValueError):
        command(
            service,
            store,
            "context",
            "curate",
            reflection=rid,
            edits=[a | dict(kind="verified_fact")],
        )
    store["cognitive_state"] = dict(stage="stagnation", verified={})
    modules = {"context", "visibility"}
    assert not any(
        r["id"] == "alpha" for r in context_projection(service, store, modules)["entries"]
    )
    assert any(
        r["id"] == "alpha"
        for r in context_projection(service, store, modules, audience="review")["entries"]
    )
    assert helper_context(service, store, modules) == dict(
        goal=service.manifest["hypothesis"], constraints=["mass conservation"], observations=[]
    )
    assert "trace" in cognition_schema("context")


def test_shadow_ledger_access_requires_correct_source_lane():
    service = Study()
    service.mode = "shadow"
    service.taste["issues"]["shadow_issue"] = dict(status="open", priority="P0")
    for lane, expected in (("shadow", "shadow_issue"), ("active", "root")):
        store = {}
        cognition_checkpoint(SourceView(service, lane), store, {"stagnation"})
        assert expected in store["cognitive_state"]["open_issues"]


def test_worker_only_plateau_excludes_idle_and_failed_turns(tmp_path):
    import json

    service = Study()
    service.root = tmp_path
    logs = tmp_path / "supervisor"
    logs.mkdir()
    t = service.manifest["created_at"]
    times = [
        dict(kind="worker_started", directory=str(logs / "turn-00001"), time=t + 5),
        dict(kind="worker_exit_checkpoint", returncode=0, time=t + 55),
        dict(kind="worker_started", directory=str(logs / "turn-00002"), time=t + 75),
        dict(kind="worker_exit_checkpoint", returncode=1, time=t + 100),
    ]
    (logs / "events.jsonl").write_text("\n".join(json.dumps(r) for r in times) + "\n")
    store = {}
    state = cognition_checkpoint(service, store, {"stagnation"})
    assert state["director_review_key"]
    assert state["execution_seconds_without_new_frontier"] == 50
    assert store["cognitive_state"]["terminal_receipts"] == {}
    assert store["cognitive_state"]["verified"] == {}


def test_registered_measurement_can_be_projected_without_legacy_search(tmp_path):
    path = tmp_path / "result"
    DEMO.run_demo(path, mock_review=False)
    service = ResearchService(path)
    eid = service._all("experiments")[0]["id"]
    store = {}
    registered = command(
        service,
        store,
        "isolation",
        "observe",
        experiment=eid,
        metrics={"amplitude": ["result.json", "amplitude"]},
    )
    view = helper_context(service, store, {"isolation"})
    assert view["observations"] == registered["observations"]
    assert view["observations"][0]["value"] == pytest.approx(0.725892638682465)
    # No history, unreviewed explanation or plan is necessary to make a raw observation visible.
    assert "playbook" not in view and "explanation" not in str(view)


def _ideation_jobs(tmp_path):
    from conjecture_solver.research_service import put
    from tests.test_research_helpers import assignment, request

    study = ResearchService.create(
        tmp_path / "study",
        "Why does a pendulum period change?",
        scientific_taste={"extensions": {"isolation": "active", "visibility": "active"}},
    )
    study.freeze_protocol(
        "Physical constraint: conserve energy\nDraft prior: PRIVATE_PARENT_MECHANISM"
    )
    put(study.root / "research.json", dict(study.manifest, director_policy={"enabled": True}))
    (study.work / "calc.py").write_text("# PRIVATE_PARENT_MECHANISM")
    req = request(study, independent_ideas=True)
    specs = [
        assignment(req["id"], "first.txt", timeout_seconds=60.0),
        assignment(req["id"], "second.txt", timeout_seconds=80.0),
    ]
    jobs = study.assign_helpers(specs, [], director="fixture")
    return study, jobs


def test_dispatched_view_pair_uses_only_fresh_text_over_loopback_http(tmp_path):
    import json
    import threading
    from contextlib import suppress
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    pytest.importorskip("smolagents")
    calls = []
    request_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with request_lock:
                calls.append(data)
                attempt = len(calls)
            if attempt == 1:
                self.send_error(503, "Synthetic retryable transport response")
                return
            answer = json.dumps(
                dict(
                    id="local-test",
                    object="chat.completion",
                    created=0,
                    model=data["model"],
                    usage=dict(prompt_tokens=12, completion_tokens=7, total_tokens=19),
                    choices=[
                        dict(
                            index=0,
                            finish_reason="stop",
                            message=dict(
                                role="assistant",
                                content="Measure oscillation amplitude and damping.",
                            ),
                        )
                    ],
                )
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            with suppress(BrokenPipeError):
                self.wfile.write(answer)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    service, jobs = _ideation_jobs(tmp_path)
    try:
        cfg = tmp_path / "local-only.json"
        cfg.write_text(
            json.dumps(
                dict(
                    backend="builtin",
                    base_url=f"http://127.0.0.1:{server.server_port}/v1",
                    model="fixture",
                )
            )
        )
        launched = service.dispatch_helpers(
            dict(backend="builtin", model="fixture", provider_config=str(cfg))
        )
        assert set(launched) == set(jobs)
        limit = time.monotonic() + 70
        while time.monotonic() < limit:
            records = [service._read("helper_tasks", i) for i in jobs]
            if all(r["status"] not in {"running", "queued"} for r in records):
                break
            time.sleep(0.05)
        assert all(r["status"] == "completed" for r in records), records
        assert not service.dispatch_helpers(
            dict(backend="builtin", model="fixture", provider_config=str(cfg))
        )
        assert len(calls) == 3  # One retry on a local transport error, two completed generations.
        assert all(not c.get("tools") and "previous_response_id" not in c for c in calls)
        assert all([m["role"] for m in c["messages"]] == ["system", "user"] for c in calls)
        assert {c["model"] for c in calls} == {"fixture"}
        messages = [json.dumps(c["messages"]) for c in calls[1:]]
        assert sum("PRIVATE_PARENT_MECHANISM" in m for m in messages) == 1
        assert sum("current_phase_focus" in m for m in messages) == 1
        assert {r["timeout_seconds"] for r in records} == {60}
        for r in records:
            assert r["result"]["artifacts"]["ideas.md"]["bytes"] > 0
            assert r["usage"]["usage_by_thread"]["turn-00001"]["input_tokens"] == 12
    finally:
        service.cancel_helpers("End local fixture")
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize(
    "condition,expected",
    [
        ("native", "blocked"),
        ("provider_tool", "blocked"),
        ("deadline", "timed_out"),
        ("cancel", "cancelled"),
    ],
)
def test_ideation_has_no_agent_fallback_and_honors_hard_stop(
    tmp_path, monkeypatch, condition, expected
):
    import json

    from conjecture_solver import workspace_agent as agent
    from conjecture_solver.research_service import put
    from conjecture_solver.scientific_ideas import run_no_tools

    s, jobs = _ideation_jobs(tmp_path)
    row = s._read("helper_tasks", jobs[1])
    row["deadline"] = time.time() + (0.15 if condition == "deadline" else 20)
    row["cancel_requested"] = condition == "cancel"
    put(s.root / "helper_tasks" / (row["id"] + ".json"), row)
    cfg = tmp_path / "test-provider.json"
    cfg.write_text(
        json.dumps(dict(model="fixture", base_url="http://127.0.0.1", backend="builtin"))
    )

    class Fake:
        def generate(self, messages):
            assert condition in {"provider_tool", "deadline"}
            if condition == "deadline":
                time.sleep(4)
                raise AssertionError("Hard deadline did not interrupt")
            return SimpleNamespace(content=None, tool_calls=[{"name": "arithmetic"}])

    monkeypatch.setattr(agent, "model_for", lambda *args, **kwargs: Fake())
    start = time.monotonic()
    result = run_no_tools(
        s,
        row,
        dict(
            backend="codex" if condition == "native" else "builtin",
            provider_config=str(cfg),
            model="fixture",
        ),
        None,
    )
    assert result["status"] == expected
    assert time.monotonic() - start < 3
    assert not (s.root / row["workspace"] / "ideas.md").exists()
