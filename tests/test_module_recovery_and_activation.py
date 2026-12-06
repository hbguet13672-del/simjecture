"""Native-path regressions with real local receipts and labelled review fixtures."""

import json
import time
from types import SimpleNamespace

import pytest

from conjecture_solver import scientific_memory as memory
from conjecture_solver import workspace_agent as wa
from conjecture_solver.research_service import Lab, ResearchService, put, sha
from conjecture_solver.scientific_state import Journal, module_status
from conjecture_solver.scientific_workflow import ScientificWorkflow
from conjecture_solver.workspace_sessions import load_session
from tests.test_autonomous_exploration import direction
from tests.test_goal_exploration import problem, proposal
from tests.test_goal_harness_integration import combined_study
from tests.test_harness_workflow import Decisions, finish, study
from tests.test_research_taste import demo, feedback, register, search
from tests.test_workspace_protocol import api as protocol_api
from tests.test_workspace_protocol import response


def test_rejected_source_cache_recovers_after_restart_and_validates_before_commit(tmp_path):
    service = study(tmp_path, progress="active", context="active")
    primary = service.work / "paper.txt"
    primary.write_text("At 100 ns the measured temperature was 20 eV.")
    calls = []
    correct = False

    def ask(task, schema, data):
        if data["source"] != "paper.txt":
            return {"records": []}
        calls.append(data)
        return dict(
            records=[
                dict(
                    id="temperature",
                    kind="observation",
                    quantity="temperature",
                    value=20.0,
                    unit="eV",
                    uncertainty="not_reported",
                    conditions={"time_ns": 100.0},
                    source="paper.txt" if correct else "another_source.txt",
                    quote="A paraphrase of the measurement",
                    locator="paragraph 1",
                )
            ]
        )

    flow = ScientificWorkflow(service, ask, time.time() + 60)
    flow.observe_source(primary)
    with pytest.raises(ValueError, match="source identity"):
        flow.prepare_inputs()
    assert not flow._state().get("input_sources", {}).get("paper.txt")
    assert flow._state()["rejected_results"]
    assert not Journal(service, "active").snapshot("cognition")[1].get("scientific_inputs")
    correct = True
    recovered = ScientificWorkflow(service, ask, time.time() + 60)
    recovered.prepare_inputs()
    assert recovered._state()["input_sources"]["paper.txt"]["complete"]
    assert len(calls) == 3 and calls[-1]["validation_error"]
    assert len(Journal(service, "active").snapshot("cognition")[1]["scientific_inputs"]) == 1


def test_legacy_invalid_cached_source_is_revalidated(tmp_path):
    service = study(tmp_path, context="active")
    primary = service.work / "paper.txt"
    primary.write_text("A real primary source.")
    flow = ScientificWorkflow(service, lambda *a: {"records": []}, time.time() + 60)
    flow.observe_source(primary)
    # A previous version cached a shape-valid but semantically invalid result.
    original = flow._request

    def old_result(task, cls, data, **kwargs):
        if data["source"] == "paper.txt":
            from conjecture_solver.scientific_workflow import _key

            key = _key([task, cls.model_json_schema(), data])
            raw = dict(
                records=[
                    dict(
                        id="fake",
                        kind="observation",
                        quantity="temperature",
                        value=20.0,
                        unit="eV",
                        uncertainty="not_reported",
                        conditions={},
                        source="another_source.txt",
                        quote="A fake quotation",
                        locator="paragraph 1",
                    )
                ]
            )
            flow._save(
                "fixture.old_cache",
                {},
                lambda s: s.setdefault("model_results", {}).update({key: raw}),
            )
        return original(task, cls, data, **kwargs)

    flow._request = old_result
    flow.prepare_inputs()
    assert flow._state()["input_sources"]["paper.txt"]["complete"]
    assert flow._state()["rejected_results"]


def test_lab_selection_precommit_is_idempotent_and_recovers_before_admission(tmp_path):
    service = study(tmp_path, experience="active", progress="active")
    service.explore(
        "propose",
        {
            "directions": [
                direction("one"),
                direction(
                    "two",
                    question="Does the spectral mode alter damping?",
                    test="Compare two Fourier modes",
                ),
            ]
        },
    )
    lab = Lab(service.root)
    tree = lab.explore("select", {"direction": "one", "reason": "Two distinct transport options"})
    saved = Journal(service, "active").snapshot("memory")[1]
    assert len(saved["precommits"]) == 1
    assert len(Journal(service, "active").snapshot("workflow")[1]["decisions"]) == 1
    lab.explore("select", {"direction": "one", "reason": "A retry must preserve the first reason"})
    assert Journal(service, "active").snapshot("memory")[1] == saved
    # Simulate death between the native selection and its supporting hook.
    from conjecture_solver.scientific_state import transact

    transact(
        service,
        "active",
        "workflow",
        "fixture.interrupted_hook",
        {},
        lambda s: s.update(decisions={}),
    )
    (service.work / "calc.py").write_text(
        "from pathlib import Path\nPath('x.json').write_text('{}')"
    )
    receipt = service.run(
        "calc.py", outputs=["x.json"], timeout=5, stage="exploration", plan=tree["plan"]
    )
    finish(service, receipt["id"])
    assert len(Journal(service, "active").snapshot("workflow")[1]["decisions"]) == 1
    assert Journal(service, "active").snapshot("memory")[1]["precommits"] == saved["precommits"]


def settlement_study(tmp_path):
    service = combined_study(tmp_path)
    service.explore(
        "decompose",
        dict(
            operation="initial",
            rationale="Transport and limits",
            subproblems=[problem("spatial"), problem("limits")],
            goal_criteria={
                "contrast": dict(
                    description="Measured contrast",
                    weight=1.0,
                    complete_when="Receipt-bound contrast",
                )
            },
        ),
    )
    service.explore(
        "propose",
        {
            "directions": [
                proposal("one"),
                proposal(
                    "two",
                    "limits",
                    question="Does topology change decay?",
                    mechanism="Topology changes mode transport",
                    test="Compare topologies at fixed time",
                    observable="Topology sensitivity",
                ),
            ]
        },
    )
    (service.work / "calc.py").write_text(
        "from pathlib import Path\nPath('result.json').write_text('{\"amplitude\":0.5}')"
    )
    for name in ["one", "two"]:
        tree = service.explore("select", {"direction": name, "reason": "Test a distinct contrast"})
        row = service.run(
            "calc.py", outputs=["result.json"], timeout=5, stage="exploration", plan=tree["plan"]
        )
        finish(service, row["id"])
    return service


def test_bad_decision_does_not_block_healthy_settlement_or_resume(tmp_path):
    service = settlement_study(tmp_path)
    decisions = Journal(service, "active").snapshot("workflow")[1]["decisions"]
    bad = sorted(decisions)[0]
    calls = []
    correct = False

    def ask(task, schema, data):
        did = next(i for i, d in decisions.items() if d["direction"] == data["direction"]["id"])
        calls.append(did)
        eid = data["receipts"][0]["id"]
        value = dict(
            finding="Measured local amplitude",
            diagnosis="Bounded computation",
            lesson="Use matched controls",
            boundary="This calculation only",
            contributions=[],
            completion=dict(
                trajectory=["Measured 0.5"],
                result="Local calculation",
                status="observed",
                evidence_refs=[eid],
            ),
        )
        if did == bad:
            value["finding"] = "Measured local amplitude" if correct else ""
        return value

    flow = ScientificWorkflow(service, ask, time.time() + 90)
    flow.settle()
    assert len(flow._state()["settled"]) == 1
    assert bad in flow._state()["settlement_errors"]
    assert set(flow.queue_settlements()) == {bad}
    correct = True
    recovered = ScientificWorkflow(service, ask, time.time() + 90)
    recovered.resume_pending()
    assert len(recovered._state()["settled"]) == 2
    assert recovered._state()["pending_settlements"] == {}
    assert recovered._state()["settlement_errors"] == {}


@pytest.mark.parametrize("failure", ["format", "range", "evidence", "criterion", "commit", None])
def test_goal_scoring_is_optional_during_settlement_and_resume(tmp_path, monkeypatch, failure):
    service = settlement_study(tmp_path)
    calls = []

    def ask(task, schema, data):
        calls.append(data["direction"]["id"])
        eid = data["receipts"][0]["id"]
        rating = dict(
            completion=0.1,
            evidence_refs=["exp_missing" if failure == "evidence" else eid],
            finding="A bounded original-goal contrast",
        )
        if failure == "range":
            rating["completion"] = 1.5
        progress = (
            "not an assessment" if failure == "format" else
            {"criterion_scores": {"undefined" if failure == "criterion" else "contrast": rating}}
        )
        return dict(
            finding="Measured local amplitude", diagnosis="Bounded computation",
            lesson="Use matched controls", boundary="This calculation only", contributions=[],
            completion=dict(trajectory=["Measured 0.5"], result="Local calculation",
                            status="observed", evidence_refs=[eid]),
            goal_progress=progress,
        )

    explore = service.explore

    def apply(action="tree", *args, **kwargs):
        if action == "score_goal" and failure == "commit":
            raise ValueError("Scoring evidence changed before commit")
        return explore(action, *args, **kwargs)

    monkeypatch.setattr(service, "explore", apply)
    flow = ScientificWorkflow(service, ask, time.time() + 90)
    flow.settle()
    state = flow._state()
    assert len(state["settled"]) == len(calls) == 2
    assert not state.get("settlement_errors")
    assert not flow.queue_settlements()
    score = service.explore()["free_exploration"]["completion"]["provisional_score"]
    assert score == (10 if failure is None else 0)
    if failure:
        assert len(state["skipped_goal_scores"]) == 2
        expected = {"format": "format", "range": "format", "evidence": "evidence",
                    "criterion": "evidence", "commit": "commit"}[failure]
        assert {item["phase"] for item in state["skipped_goal_scores"].values()} == {expected}
    resumed = ScientificWorkflow(
        service, lambda *args: pytest.fail("Scoring must not trigger another model call"),
        time.time() + 90,
    )
    resumed.resume_pending()
    assert len(resumed._state()["settled"]) == 2
    assert len(service._all("experiments")) == 2


def test_partial_context_commit_replays_without_duplicate_learning(tmp_path, monkeypatch):
    service = study(tmp_path, context="active", progress="active", experience="active")
    first = direction("amplitude")
    service.explore("propose", {"directions": [first]})
    decisions = Decisions(first)
    flow = ScientificWorkflow(service, decisions, time.time() + 90)
    flow.prepare_selection("amplitude")
    selected = service.explore("select", dict(direction="amplitude", reason="Compare transport"))
    (service.work / "calc.py").write_text(
        "from pathlib import Path\nPath('result.json').write_text('{\"amplitude\":0.5}')"
    )
    row = service.run(
        "calc.py", outputs=["result.json"], timeout=5, stage="exploration", plan=selected["plan"]
    )
    finish(service, row["id"])
    original = flow._curate

    def interrupted(curation):
        original(curation)
        raise OSError("Stopped after the context delta committed")

    monkeypatch.setattr(flow, "_curate", interrupted)
    flow.settle()
    assert len(flow.queue_settlements()) == 1
    count = len(decisions.calls)
    recovered = ScientificWorkflow(service, decisions, time.time() + 90)
    recovered.settle()
    assert not recovered.queue_settlements()
    assert len(decisions.calls) == count
    context = Journal(service, "active").snapshot("cognition")[1]["playbook"]
    assert len(context["items"]) == len(context["traces"]) == len(context["deltas"]) == 1
    assert len(Journal(service, "active").snapshot("memory")[1]["experiences"]) == 1


@pytest.fixture
def api():
    yield from protocol_api.__wrapped__()


def test_expired_worker_queues_and_next_turn_resumes_after_durable_checkpoint(
    tmp_path, api, monkeypatch
):
    url, _, responses = api
    config = dict(model="local", base_url=url)
    session = tmp_path / "session"
    responses.append(
        response(("write", "write_file", {"path": "result.txt", "content": "measured"}))
    )
    expired = False
    queued, resumed = [], []
    real_time = time.time

    class Workflow:
        def visibility(self, request):
            return request

        def observe_call(self, arguments):
            pass

        def resume_pending(self):
            resumed.append(bool(load_session(session, config).get("history")))

        def queue_settlements(self):
            queued.append(bool(load_session(session, config)["history"]))

        def settle(self):
            pass

    monkeypatch.setattr(ScientificWorkflow, "native", lambda *a, **kw: Workflow())
    original = wa.model_for

    def model_for(*args, **kwargs):
        model = original(*args, **kwargs)
        generate = model.generate

        def expire(*a, **kw):
            nonlocal expired
            value = generate(*a, **kw)
            expired = True
            return value

        model.generate = expire
        return model

    monkeypatch.setattr(wa, "model_for", model_for)
    monkeypatch.setattr(
        wa,
        "time",
        SimpleNamespace(
            time=lambda: real_time() + (60 if expired else 0),
            monotonic=time.monotonic,
            sleep=time.sleep,
        ),
    )
    with pytest.raises(TimeoutError, match="Turn deadline reached"):
        wa.run_agent("Measure", tmp_path, config, session_dir=session, wall_seconds=30)
    assert queued[-1] and (tmp_path / "result.txt").read_text() == "measured"
    monkeypatch.setattr(wa, "model_for", original)
    monkeypatch.setattr(wa, "time", time)
    responses.append(response(("done", "final_answer", {"answer": "done"})))
    assert wa.run_agent("Resume", tmp_path, config, session_dir=session, wall_seconds=30) == "done"
    assert resumed[-1]


def test_oed_calibration_from_real_receipts_changes_selection_and_rejects_tampering(tmp_path):
    service = ResearchService.create(
        tmp_path / "study",
        "Transport mechanism",
        wall_seconds=300,
        execution_backend="process-cooperative",
        scientific_taste=dict(mode="active", extensions={"oed": "active"}),
    )
    service.freeze_protocol("Synthetic regression measurements, not a physical experiment")
    (service.work / "diffusion.py").write_text(demo.CALCULATION)
    register(service)
    candidates = ["candidate_modes", "candidate_calibration"]
    mechanisms = list(service._taste_load()["mechanisms"])
    designs, sources = [], []
    (service.work / "calibration.py").write_text(
        "import sys,json\nfrom pathlib import Path\n"
        "Path('cal.json').write_text(json.dumps({'value':float(sys.argv[1]),'noise':0.05}))"
    )
    for index, candidate in enumerate(candidates):
        laws = {}
        for model, mechanism in enumerate(mechanisms):
            values = [0.5, 0.51] if index == 0 or model == 0 else [1.5, 1.51]
            ids = []
            for replicate, value in enumerate(values):
                row = service.run(
                    "calibration.py",
                    args=[str(value), str(index), str(model), str(replicate)],
                    outputs=["cal.json"],
                    timeout=5,
                    stage="evidence",
                )
                finish(service, row["id"])
                ids.append(row["id"])
                sources.append(row["id"])
            laws[mechanism] = dict(
                experiments=ids,
                metric_path=["cal.json", "value"],
                noise_path=["cal.json", "noise"],
                conditions="Identical synthetic regression regime",
            )
        designs.append(
            dict(
                candidate=candidate,
                metric="amplitude",
                metric_path=["result.json", "amplitude"],
                laws=laws,
            )
        )
    legacy = search(service)
    spec = dict(
        search=legacy["search_id"],
        designs=designs,
        prior={m: 0.5 for m in mechanisms},
        prior_source="Explicit symmetric fixture prior",
        model_space="Two synthetic exclusive laws; no external physical interpretation",
        budget=60.0,
    )
    result = service.taste("extension", dict(module="oed", action="calibrate", inputs=spec))["data"]
    assert result["recommended"] == candidates[1] != legacy["recommended"]
    assert len(result["calibration_receipts"]) == 8
    source = service.root / "experiments" / sources[0] / "workspace/cal.json"
    original = source.read_text()
    source.write_text('{"value":100,"noise":0.05}')
    with pytest.raises(ValueError):
        service.taste(
            "select", dict(search=legacy["search_id"], reason="Reject changed calibration")
        )
    source.write_text(original)
    selected = service.taste(
        "select", dict(search=legacy["search_id"], reason="Use calibrated information")
    )
    assert selected["candidate"] == candidates[1]
    assert module_status(service)["oed"]["registered_designs"] == 1
    row = service.run(**selected["run_arguments"])
    finish(service, row["id"])
    feedback(service, row)
    service.taste_checkpoint()
    observations = Journal(service, "active").snapshot("ideas")[1]["bayesian_observations"]
    assert observations[row["id"]]["status"] == "posterior_updated"
    service.taste_checkpoint()
    assert Journal(service, "active").snapshot("ideas")[1]["bayesian_observations"] == observations


def test_native_selection_registers_new_predictive_file_and_keeps_it_frozen(tmp_path):
    service = study(tmp_path, progress="active", oed="active")
    first = direction("amplitude")
    service.explore("propose", {"directions": [first]})
    flow = ScientificWorkflow(service, Decisions(first), time.time() + 90)
    portfolio = flow.prepare_selection("amplitude")
    assert module_status(service)["oed"]["status"] == "awaiting_predictive_inputs"
    designs = {}
    for name, filename, probability in [
        ("amplitude", "result.json", 0.6),
        ("spectral", "spectrum.json", 0.95),
    ]:
        designs[name] = dict(
            metric="amplitude",
            metric_path=[filename, "amplitude"],
            boundaries=[0.7],
            laws={
                m: dict(
                    mass=mass,
                    provenance="Explicit synthetic analytic law for this regression",
                    conditioning="No earlier model observations",
                )
                for m, mass in [
                    ("diffusion", [probability, 1 - probability]),
                    ("damping", [1 - probability, probability]),
                ]
            },
        )
    raw = dict(
        provenance="Labelled synthetic analytic model",
        analytic_model=dict(
            equations="Categorical laws",
            parameter_prior="Symmetric model mass",
            observation_noise="Included in bin probabilities",
            marginalization="Exact sum",
            domain="Regression fixture",
        ),
        prior={"diffusion": 0.5, "damping": 0.5},
        prior_source="Fixture symmetry",
        model_space="Two synthetic exclusive laws",
        cost_unit="wall_seconds",
        criterion="gain_within_budget",
        designs=designs,
    )
    path = service.work / "predictive_designs.json"
    path.write_text(json.dumps(raw))
    service.explore(
        "select", dict(direction="spectral", reason="Use the prospective information ranking")
    )
    ideas = Journal(service, "active").snapshot("ideas")[1]
    assert (
        ideas["bayesian_designs"][portfolio["search_id"]]["recommended"]
        == portfolio["candidates"]["spectral"]
    )
    raw["prior"] = {"diffusion": 0.9, "damping": 0.1}
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="frozen"):
        service.explore(
            "select", dict(direction="spectral", reason="Cannot replace a frozen prior")
        )


def test_reviewed_memory_use_updates_recall_and_withdraws_with_evidence(tmp_path, monkeypatch):
    service = study(tmp_path, experience="active", progress="active", value_feedback="active")
    # Existing review fixture labels provenance explicitly; the local experiment is real.
    from tests.test_harness_memory_evaluation import record

    source_store = {}
    record(source_store, "used", review="yes")
    record(source_store, "unused", review="yes")
    verdict = memory._verdict

    def reviewed_fixture(row, service):
        if row["id"] in {"used", "unused"}:
            return dict(
                outcome="success",
                source=dict(
                    review="fixture_review", authority="explicit independent regression fixture"
                ),
            )
        return verdict(row, service)

    monkeypatch.setattr(memory, "_verdict", reviewed_fixture)
    from conjecture_solver.scientific_state import transact

    transact(
        service, "active", "memory", "fixture.learning_pool", {}, lambda s: s.update(source_store)
    )
    service.explore(
        "propose",
        {
            "directions": [
                direction("test"),
                direction(
                    "other",
                    test="Fit a distinct spectral mode",
                    question="Does mode number change damping?",
                ),
            ]
        },
    )
    tree = service.explore(
        "select", dict(direction="test", reason="Apply reviewed control", memory_refs=["used"])
    )
    did = next(iter(Journal(service, "active").snapshot("workflow")[1]["decisions"]))
    (service.work / "calc.py").write_text(
        "from pathlib import Path\nPath('result.json').write_text('{\"amplitude\":0.5}')"
    )
    row = service.run(
        "calc.py", outputs=["result.json"], timeout=5, stage="exploration", plan=tree["plan"]
    )
    finish(service, row["id"])
    flow = ScientificWorkflow(service, Decisions(direction("test")), time.time() + 60)
    # This fixture's contribution targets the pre-existing issue used by Decisions.
    service.taste(
        "issue",
        dict(
            issue=dict(
                issue_id="contrast",
                question="A local contrast",
                evidence_gap="Pending review",
                resolution_criteria=["Inspect the actual result"],
            ),
            reason="Fixture scope",
        ),
    )
    flow.settle()
    assert not Journal(service, "active").snapshot("memory")[1].get("usage_feedback")
    cognition = Journal(service, "active").snapshot("cognition")[1]
    frozen = service.root / "report_reviews/fixture"
    frozen.mkdir(parents=True)
    put(
        frozen / "packet.json",
        dict(knowledge_contributions=[cognition["knowledge_contributions"]["bounded_amplitude"]]),
    )
    request = dict(
        id="report_fixture",
        status="resolved",
        resolved_at=time.time(),
        packet=str((frozen / "packet.json").relative_to(service.root)),
        packet_sha256=sha(frozen / "packet.json"),
        assessment=dict(
            decision="accepted",
            knowledge_assessments=[
                dict(
                    contribution="bounded_amplitude",
                    decision="supported_within_scope",
                    rationale="Explicit fixture review of the real value",
                )
            ],
        ),
    )
    (service.root / "report_requests").mkdir(exist_ok=True)
    put(service.root / "report_requests/report_fixture.json", request)
    flow.settle()
    store = Journal(service, "active").snapshot("memory")[1]
    assert len(store["usage_feedback"]["used"]) == 1
    assert memory._priority(store, "used") == pytest.approx(0.05)
    base = memory.recall(
        store,
        dict(scenario="period", conditions={}),
        3,
        embed=lambda texts: [[1.0] for _ in texts],
        use_feedback=False,
    )
    ranked = memory.recall(
        store, dict(scenario="period", conditions={}), 3, embed=lambda texts: [[1.0] for _ in texts]
    )
    baseline_ids = [r["experience"]["id"] for r in base["trajectories"]]
    assert baseline_ids.index("unused") < baseline_ids.index("used")
    assert ranked["trajectories"][0]["experience"]["id"] == "used"
    service.taste_checkpoint()
    assert len(Journal(service, "active").snapshot("memory")[1]["usage_feedback"]["used"]) == 1
    (service.root / "experiments" / row["id"] / "workspace/result.json").write_text(
        '{"amplitude":50}'
    )
    service.taste_checkpoint()
    assert Journal(service, "active").snapshot("memory")[1]["usage_feedback"] == {}
    assert did in store["memory_uses"]
