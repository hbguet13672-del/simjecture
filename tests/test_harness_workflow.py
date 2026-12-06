"""Engineering regressions: real native computation, scripted structured model decisions.

These tests exercise scientific data flow, not module effectiveness or ablation.
"""

import copy
import json
import time

import pytest

from conjecture_solver.research_service import ResearchService, put, sha
from conjecture_solver.scientific_cognition import cognition_command
from conjecture_solver.scientific_contracts import raw_inputs
from conjecture_solver.scientific_state import Journal
from conjecture_solver.scientific_workflow import ScientificWorkflow
from tests.test_autonomous_exploration import direction


def study(tmp_path, **extensions):
    s = ResearchService.create(
        tmp_path / "study",
        "Distinguish diffusion and local damping",
        wall_seconds=360,
        completion_policy="explore",
        execution_backend="process-cooperative",
        scientific_taste={"mode": "active", "extensions": extensions},
        workflow_policy="reviewed",
    )
    put(s.root / "research.json", {**s.manifest, "director_policy": {"enabled": True}})
    s.freeze_protocol(
        "Physical constraint: conserve total mass\nPreserve the original research question"
    )
    return s


def prediction(mechanism, lower, upper):
    return dict(
        mechanism=mechanism,
        observable="normalized amplitude",
        expected=mechanism + " range",
        conditions="fixed time and periodic geometry",
        numerical_controls=["two grids"],
        discriminator="nonoverlapping preregistered amplitude ranges",
        metric="amplitude",
        lower=lower,
        upper=upper,
    )


def portfolio(first):
    first = dict(
        first,
        issue_id="contrast",
        metrics={"amplitude": ["result.json", "amplitude"]},
        measurement_definitions={
            "amplitude": dict(unit="1", definition="normalized Fourier amplitude")
        },
        predictions=[prediction("diffusion", 0.4, 0.6), prediction("damping", 0.8, 1.0)],
    )
    second = direction(
        "spectral",
        issue_id="contrast",
        title="Full spectral decay",
        mechanism="Recover decay rates from the full diffusion spectrum and a matched control",
        observable="ratio of two mode decay rates",
        test="Fit two Fourier harmonics under equal elapsed time",
        distinctness="Estimate a spectral scaling law rather than single-mode amplitude",
        predictions=[prediction("diffusion", 0.4, 0.6), prediction("damping", 0.8, 1.0)],
        metrics={"amplitude": ["spectrum.json", "amplitude"]},
    )
    control = [
        dict(name="two periodic grids", kind="numerical", arrangement="Double spatial resolution")
    ]
    return dict(
        issues=[
            dict(
                issue=dict(
                    issue_id="contrast",
                    question="Which transport mechanism fits the controlled mode?",
                    priority="P0",
                    evidence_gap="No matched amplitude yet",
                    resolution_criteria=["Separate calibrated predictions with controls"],
                ),
                reason="Core uncertainty",
            )
        ],
        mechanisms=[
            dict(
                mechanism_id=m,
                target="contrast",
                explanation=e,
                applicable_conditions="periodic linear regime",
                observable_predictions=[m + " range"],
                coexistence="Mixtures and unknown explanations remain possible",
            )
            for m, e in [
                ("diffusion", "spatial gradients cause transport"),
                ("damping", "local amplitude loss"),
            ]
        ],
        designs=[
            dict(
                direction=d,
                controls=control,
                score=dict(
                    D=0.9,
                    I=1.0,
                    U=0.8,
                    F=0.8,
                    reasons={k: "matched controlled prediction" for k in "DIUF"},
                ),
                cheaper_alternative="Reuse the prior computed control before an additional run",
            )
            for d in [first, second]
        ],
        selected_direction=first["id"],
        selection_reason="The first controlled contrast addresses the core uncertainty",
    )


class Decisions:
    """Script only semantic model outputs; all host storage, tools and numbers are real."""

    def __init__(self, first):
        self.first = first
        self.calls = []
        self.experiment = None

    def __call__(self, task, schema, data):
        self.calls.append(task)
        title = schema["title"]
        if title == "ScientificInputs":
            if "measured" not in data["text"]:
                return {"records": []}
            return {
                "records": [
                    dict(
                        id="temperature",
                        kind="observation",
                        quantity="temperature",
                        value=20.0,
                        unit="eV",
                        uncertainty="2 eV",
                        conditions={"time_ns": 100.0},
                        source=data["source"],
                        quote="At 100 ns the measured temperature was 20 ± 2 eV.",
                        locator="paragraph 1",
                    )
                ]
            }
        if title == "Portfolio":
            return portfolio(self.first)
        if title == "ReflectedOutcome":
            eid = data["receipts"][0]["id"]
            self.experiment = eid
            contribution = dict(
                id="bounded_amplitude",
                kind="conditional_result",
                statement="The normalized amplitude is 0.5",
                scope="This controlled computation only",
                assumptions=["periodic linear problem"],
                limitations=["No identification of the laboratory cause"],
                issue_id="contrast",
                experiments=[eid],
                metrics={"amplitude": ["result.json", "amplitude"]},
                next_decision="Prioritize the gradient-dependent mechanism",
            )
            return dict(
                finding="Measured 0.5 in the controlled calculation",
                diagnosis="The observed value separates the proposed intervals",
                lesson="Use matched conditions before mechanism attribution",
                boundary="Controlled simulation, not the device",
                contributions=[contribution],
                completion=dict(
                    trajectory=["Computed amplitude=0.5"],
                    result="A bounded diagnostic result is awaiting independent scoped review",
                    status="observed",
                    evidence_refs=[eid],
                    contribution_ref="bounded_amplitude",
                ),
            )
        if title == "CuratedOutcome":
            reflection = data.get("reflection")
            if reflection:
                return dict(
                    curation=dict(
                        reflection=reflection,
                        edits=[
                            dict(
                                operation="add",
                                item="matched_control",
                                expected_revision=0,
                                kind="decision_experience",
                                text="Compare mechanisms under matched conditions",
                                scope="Linear transport experiments",
                                stance="conditional",
                            )
                        ],
                    ),
                    extractions=[],
                )
            return dict(curation=None, extractions=[])
        raise AssertionError(title)


def finish(s, eid):
    until = time.monotonic() + 10
    while time.monotonic() < until:
        r = s._read("experiments", eid)
        if r["status"] not in {"running", "queued"}:
            assert r["status"] == "succeeded"
            return r
        time.sleep(0.02)
    pytest.fail("Native experiment did not finish")


@pytest.mark.parametrize("explicit_plan", [False, True])
def test_complete_decision_flow_and_scoped_review_without_root_approval(tmp_path, explicit_plan):
    s = study(
        tmp_path, progress="active", context="active", experience="active", reactivation="active"
    )
    initial = direction("amplitude")
    s.explore("propose", {"directions": [initial]})
    plan = s.note(initial["test"], kind="next_test")["id"] if explicit_plan else None
    decisions = Decisions(initial)
    flow = ScientificWorkflow(s, decisions, time.time() + 120)
    prepared = flow.before_action("prepare", {"direction": "amplitude"})
    assert prepared["newly_prepared"] and len(prepared["candidates"]) == 2
    assert len(s._taste_load()["searches"]) == 1
    calls = len(decisions.calls)
    assert not flow.before_action("prepare", {"direction": "amplitude"}).get("newly_prepared")
    assert len(decisions.calls) == calls
    selected = s.explore(
        "select",
        {
            "direction": "amplitude",
            "reason": "Use the first controlled contrast",
            **({"plan": plan} if plan else {}),
        },
    )
    if explicit_plan:
        assert selected["plan"] == plan
    flow.after_action("select", selected, {"reason": "Use the controlled contrast"})
    (s.work / "calc.py").write_text(
        "import json\nfrom pathlib import Path\n"
        "Path('result.json').write_text(json.dumps({'amplitude':0.5}))"
    )
    r = s.run(
        "calc.py",
        args=[],
        inputs=[],
        outputs=["result.json"],
        timeout=5,
        stage="exploration",
        plan=selected["plan"],
    )
    r = finish(s, r["id"])
    assert r["scientific_taste"]["matches_selected_command"]
    assert r["scientific_taste"]["current_at_admission"]
    flow.settle()
    cognitive = Journal(s, "active").snapshot("cognition")[1]
    assert (
        len(cognitive["playbook"]["traces"])
        == len(cognitive["playbook"]["reflections"])
        == len(cognitive["playbook"]["items"])
        == 1
    )
    assert cognitive["cognitive_state"]["verified"] == {}
    assert cognitive["cognitive_state"]["provisional_knowledge"]["bounded_amplitude"]["metrics"][
        "amplitude"
    ] == ["result.json", "amplitude"]
    assert len(s._taste_load()["feedback"]) == 1
    experience = next(iter(Journal(s, "active").snapshot("memory")[1]["experiences"].values()))
    assert experience["outcome"] == "pending"
    count = len(decisions.calls)
    flow.settle()
    assert len(decisions.calls) == count

    (s.work / "RESULTS.md").write_text(
        "The controlled amplitude was 0.5. Laboratory attribution remains unresolved."
    )
    frozen, packet = s.freeze_report()
    assert packet["knowledge_contributions"][0]["id"] == "bounded_amplitude"
    # Explicit independent-review fixture: report acceptance alone does NOT award knowledge.
    request = dict(
        id="report_fixture",
        status="resolved",
        resolved_at=time.time(),
        packet=str((frozen / "packet.json").relative_to(s.root)),
        packet_sha256=sha(frozen / "packet.json"),
        assessment=dict(decision="accepted", summary="Fixture scoped review", issues=[]),
    )
    (s.root / "report_requests").mkdir(exist_ok=True)
    put(s.root / "report_requests/report_fixture.json", request)
    s.taste_checkpoint()
    assert not Journal(s, "active").snapshot("cognition")[1]["cognitive_state"]["scoped_knowledge"]
    request["assessment"]["knowledge_assessments"] = [
        dict(
            contribution="bounded_amplitude",
            decision="supported_within_scope",
            rationale="The host output contains 0.5; the scope is the controlled calculation only",
        )
    ]
    put(s.root / "report_requests/report_fixture.json", request)
    flow.settle()
    state = Journal(s, "active").snapshot("cognition")[1]["cognitive_state"]
    assert state["scoped_knowledge"]["bounded_amplitude"]["status"] == "supported_within_scope"
    assert not state["verified"]
    experience = next(iter(Journal(s, "active").snapshot("memory")[1]["experiences"].values()))
    assert experience["outcome"] == "success"
    assert experience["source"]["kind"] == "reviewed_scoped_contribution"
    # Replacing the actual numeric artifact withdraws scoped knowledge and memory authority.
    (s.root / "experiments" / r["id"] / "workspace/result.json").write_text('{"amplitude":50}')
    flow.settle()
    assert not Journal(s, "active").snapshot("cognition")[1]["cognitive_state"]["scoped_knowledge"]
    experience = next(iter(Journal(s, "active").snapshot("memory")[1]["experiences"].values()))
    assert experience["outcome"] == "pending"


def test_primary_observations_reach_raw_view_and_exclude_historical_explanations(tmp_path):
    s = study(tmp_path, isolation="active", context="active")
    primary = s.work / "paper.txt"
    primary.write_text(
        "At 100 ns the measured temperature was 20 ± 2 eV.\n"
        "The preferred mechanism is HIDDEN_EXPLANATION."
    )
    flow = ScientificWorkflow(s, Decisions(direction("trial")), time.time() + 60)
    flow.observe_source(primary)
    flow.prepare_inputs()
    from conjecture_solver.scientific_cognition import isolated_context

    view = isolated_context(s, Journal(s, "active").snapshot("cognition")[1])
    assert view["observations"][0]["value"] == 20
    assert view["observations"][0]["unit"] == "eV"
    assert view["observations"][0]["conditions"] == {"time_ns": 100.0}
    assert "HIDDEN_EXPLANATION" not in json.dumps(view)
    assert "conserve total mass" in view["constraints"]
    primary.write_text("Changed primary source")
    assert raw_inputs(s)[0] == []


def test_source_extraction_resumes_completed_pages_and_ignores_unread_downloads(tmp_path):
    s = study(tmp_path, isolation="active", context="active")
    primary = s.work / "paper.txt"
    original = "At 100 ns the measured temperature was 20 eV.\n\n" * 1200
    primary.write_text(original)
    literature = s.work / "literature"
    literature.mkdir()
    unread = literature / "unread.txt"
    unread.write_text("A downloaded paper that has not been read for this decision.")
    successful, attempted = [], []
    failed_once = False

    def extract(task, schema, data):
        nonlocal failed_once
        assert schema["title"] == "ScientificInputs"
        attempted.append((data["source"], data["offset"]))
        # Models can time out on dense 48K-character extraction responses even
        # though the request fits their context window.
        if len(data["text"]) > 16000:
            raise TimeoutError("Extraction response did not fit the provider time allowance")
        if data["source"] == "paper.txt" and data["offset"] and not failed_once:
            failed_once = True
            raise TimeoutError("A transient provider interruption on a later page")
        successful.append(data)
        return {"records": []}

    flow = ScientificWorkflow(s, extract, time.time() + 60)
    flow.observe_source(primary)
    with pytest.raises(TimeoutError):
        flow.prepare_inputs()
    checkpoint = flow._state()["input_sources"]["paper.txt"]
    assert 0 < checkpoint["offset"] < len(original) and not checkpoint["complete"]
    # A new Worker process must retain the observed-source queue as well as
    # completed page offsets; rereading every input after a checkpoint is wasteful.
    flow = ScientificWorkflow(s, extract, time.time() + 60)
    flow.prepare_inputs()
    pages = [d for d in successful if d["source"] == "paper.txt"]
    assert "".join(d["text"] for d in pages) == original
    assert attempted.count(("paper.txt", 0)) == 1
    assert flow._state()["input_sources"]["paper.txt"]["complete"]
    assert all(source != "literature/unread.txt" for source, _ in attempted)
    # An explicit read still makes the complete downloaded source eligible.
    flow.observe_source(unread)
    flow.prepare_inputs()
    assert any(d["source"] == "literature/unread.txt" for d in successful)


def test_frozen_portfolio_executes_without_waiting_for_another_source_extraction(tmp_path):
    from conjecture_solver.workspace_agent import agent_tools

    s = study(tmp_path, context="active")
    first = direction("amplitude")
    s.explore("propose", {"directions": [first]})
    decisions = Decisions(first)

    def decide(task, schema, data):
        if schema["title"] == "ScientificInputs" and data["source"] == "extra.txt":
            raise TimeoutError("A later source must not block this already frozen choice")
        return decisions(task, schema, data)

    flow = ScientificWorkflow(s, decide, time.time() + 60)
    flow.prepare_selection("amplitude")
    extra = s.work / "extra.txt"
    extra.write_text("A complete pending source for a later context update.\n" * 2000)
    flow.observe_source(extra)
    tools = {t.name: t for t in agent_tools(s.work, flow.deadline, scientific_workflow=flow)}
    json.loads(
        tools["research_direction"].forward(
            "select",
            {"direction": "amplitude", "reason": "Execute the prepared controlled comparison"},
        )
    )
    (s.work / "calc.py").write_text(
        "from pathlib import Path\nPath('result.json').write_text('{\"amplitude\":0.5}')"
    )
    record = json.loads(
        tools["run_direction_probe"].forward(
            "amplitude",
            "calc.py",
            [],
            ["result.json"],
            5,
            stage="exploration",
        )
    )
    finish(s, record["id"])
    assert s._read("experiments", record["id"])["status"] == "succeeded"
    assert "extra.txt" in flow._state()["observed_sources"]
    assert "extra.txt" not in flow._state().get("input_sources", {})
    assert extra.read_text().startswith("A complete pending source")


def test_visibility_rebases_old_interpretation_but_keeps_complete_recent_tool_groups(tmp_path):
    s = study(tmp_path, visibility="active")
    flow = ScientificWorkflow(s, lambda *a: None, time.time() + 60)
    messages = [
        dict(role="system", content="native instructions"),
        dict(role="user", content="HIDDEN_OLD_PREFERENCE"),
        dict(
            role="assistant",
            content="",
            tool_calls=[
                dict(id="recent", type="function", function=dict(name="read_file", arguments="{}"))
            ],
        ),
        dict(role="tool", tool_call_id="recent", content="current output"),
    ]
    view = flow.visibility({"messages": copy.deepcopy(messages)})
    assert "HIDDEN_OLD_PREFERENCE" not in json.dumps(view)
    assert view["messages"][-1]["tool_call_id"] == "recent"
    messages.extend(
        [
            dict(
                role="assistant",
                content="",
                tool_calls=[
                    dict(id="next", type="function", function=dict(name="terminal", arguments="{}"))
                ],
            ),
            dict(role="tool", tool_call_id="next", content="new computation"),
        ]
    )
    view = flow.visibility({"messages": copy.deepcopy(messages)})
    assert {m.get("tool_call_id") for m in view["messages"] if m["role"] == "tool"} == {
        "recent",
        "next",
    }
    assert "HIDDEN_OLD_PREFERENCE" in json.dumps(messages)


def test_uncertain_strategy_rank_uses_probability_simplex_bounds(tmp_path):
    s = study(tmp_path, strategy="active")
    s.taste(
        "issue",
        dict(
            issue=dict(
                issue_id="contrast",
                question="Which mechanism?",
                evidence_gap="No measurement",
                resolution_criteria=["Controlled separation"],
            ),
            reason="Original core",
        ),
    )
    routes = [
        dict(
            strategy=k,
            operation="Scientific operation " + k,
            rationale="Conditional mechanism information",
            seconds=1.0,
            switch_seconds=0.0,
            scenarios=[
                dict(
                    outcome="informative",
                    probability=0.5,
                    probability_lower=0.1,
                    probability_upper=0.9,
                    resolves=["contrast"],
                ),
                dict(
                    outcome="ambiguous",
                    probability=0.5,
                    probability_lower=0.1,
                    probability_upper=0.9,
                    resolves=[],
                ),
            ],
        )
        for k in ["deepen", "change_method", "reframe", "explore"]
    ]
    result = cognition_command("strategy", "compare", {"routes": routes}, {}, service=s)
    assert result["routes"][0]["expected_gain_range"] == pytest.approx([0.4, 3.6])
    assert not result["robust_preference"]


def test_native_tree_tools_compare_before_execution_and_capture_the_actual_choice(tmp_path):
    from conjecture_solver.workspace_agent import agent_tools

    s = study(tmp_path, progress="active", experience="active")
    first = direction("amplitude")
    flow = ScientificWorkflow(s, Decisions(first), time.time() + 90)
    tools = {t.name: t for t in agent_tools(s.work, flow.deadline, scientific_workflow=flow)}
    assert json.loads(tools["propose_research_direction"].forward(first))["ok"]
    result = json.loads(tools["research_direction"].forward("prepare", {"direction": "amplitude"}))
    assert result["selection_pending"]
    assert s.explore("tree")["active"] is None
    assert len(result["portfolio"]["candidates"]) == 2
    selected = json.loads(
        tools["research_direction"].forward(
            "select", {"direction": "amplitude", "reason": "Compared both scientific alternatives"}
        )
    )
    assert selected["active"] == "amplitude"
    (s.work / "calc.py").write_text(
        "from pathlib import Path\nPath('result.json').write_text('{\"amplitude\":0.5}')"
    )
    row = json.loads(
        tools["run_direction_probe"].forward(
            "amplitude", "calc.py", [], ["result.json"], 5, stage="exploration"
        )
    )
    finish(s, row["id"])
    flow.settle()
    assert s.measurement_context()[0]["values"]["amplitude"] == 0.5
    assert len(Journal(s, "active").snapshot("memory")[1]["experiences"]) == 1


def test_native_public_search_is_available_to_scimon_without_operator_registration(
    tmp_path, monkeypatch
):
    from datetime import UTC, datetime

    from conjecture_solver.literature import LiteratureSearchRecord, PublicLiteratureSearchClient
    from conjecture_solver.workspace_agent import agent_tools

    s = study(tmp_path, novelty="active")
    result = LiteratureSearchRecord(
        id="literature_search_1234567890abcdef",
        hypothesis_sha256="0" * 64,
        query="plasma shocks",
        purpose="Find competing transport mechanisms",
        requested_results=3,
        status="completed",
        provider_status={"openalex": "ok:0"},
        searched_at=datetime.now(UTC),
    )
    monkeypatch.setattr(PublicLiteratureSearchClient, "search", lambda *a, **k: result)
    flow = ScientificWorkflow(s, lambda *a: None, time.time() + 30)
    tools = {t.name: t for t in agent_tools(s.work, flow.deadline, scientific_workflow=flow)}
    tools["search_literature"].forward("plasma shocks", "Find competing transport mechanisms", 3)
    receipt = s.taste(
        "extension",
        dict(module="novelty", action="search_sources", inputs={"query": "plasma shocks"}),
    )["data"]
    assert receipt["id"] == result.id and receipt["status"] == "completed"
    assert not receipt["diagnostics"]["supports_absence_or_novelty_claim"]


def test_condition_change_reactivates_in_host_loop_without_a_model_call(tmp_path):
    s = study(tmp_path, reactivation="active")
    row = dict(
        id="larger_sample",
        task_id="transport",
        scenario="Resolve a noisy spectrum",
        core_proposition="A resolved spectral slope can discriminate mechanisms",
        candidates={"wait": "Wait for more samples", "measure": "Measure resolved spectrum"},
        choice="wait",
        rationale="Too few samples",
        trajectory=["Observed two samples"],
        result="Currently untestable",
        boundaries="Need ten independent samples",
        conditions={"resources": {"samples": 2.0}},
        applicable_when={"min_resources": {"samples": 10.0}},
        status="resource_blocked",
    )
    # Record-only fixture: no review or fabricated scientific success is attached.
    from conjecture_solver.scientific_memory import record_experience
    from conjecture_solver.scientific_state import transact

    transact(
        s,
        "active",
        "memory",
        "fixture.record",
        {},
        lambda store: record_experience(store, row, service=s),
    )
    s.taste("science", {"action": "conditions", "inputs": {"resources": {"samples": 2.0}}})
    s.taste_checkpoint()
    s.taste("science", {"action": "conditions", "inputs": {"resources": {"samples": 10.0}}})
    s.taste_checkpoint()
    memory = Journal(s, "active").snapshot("memory")[1]
    assert len(memory["reactivations"]) == 1
    revived = next(iter(memory["reactivations"].values()))
    assert revived["experience"] == "larger_sample" and revived["status"] == "eligible_for_retest"
    assert memory["experiences"]["larger_sample"]["outcome"] == "pending"


def test_scientific_workflow_never_attaches_to_the_report_writer(tmp_path):
    s = study(tmp_path, context="active", visibility="active")
    report_turn = tmp_path / "report"
    report_turn.mkdir()
    put(report_turn / "purpose.json", {"role": "report_writer"})
    assert (
        ScientificWorkflow.native(
            s.work, {}, None, time.time() + 30, lambda *a, **k: None, study_turn=report_turn
        )
        is None
    )


def test_probability_design_added_after_portfolio_guides_real_selection_and_posterior(tmp_path):
    s = study(tmp_path, progress="active", experience="active", oed="active")
    first = direction("amplitude")
    s.explore("propose", {"directions": [first]})
    flow = ScientificWorkflow(s, Decisions(first), time.time() + 90)
    prepared = flow.before_action("prepare", {"direction": "amplitude"})
    laws = {}
    for name, path, probability in [
        ("amplitude", "result.json", 0.95),
        ("spectral", "spectrum.json", 0.6),
    ]:
        laws[name] = dict(
            metric="amplitude",
            metric_path=[path, "amplitude"],
            boundaries=[0.7],
            laws={
                m: dict(
                    mass=mass,
                    provenance="Explicit synthetic probability law for this engineering fixture",
                    conditioning="No earlier observations",
                )
                for m, mass in [
                    ("diffusion", [probability, 1 - probability]),
                    ("damping", [1 - probability, probability]),
                ]
            },
        )
    predictive = dict(
        provenance="Synthetic analytic model, not empirical scientific validation",
        analytic_model=dict(
            equations="Two model-conditional categorical laws",
            parameter_prior="Equal model mass",
            observation_noise="Already integrated in bin masses",
            marginalization="Exact sum",
            domain="This numerical fixture",
        ),
        prior={"diffusion": 0.5, "damping": 0.5},
        prior_source="Fixture symmetric prior",
        model_space=(
            "Two mutually exclusive synthetic laws; real-world mixtures outside this fixture"
        ),
        cost_unit="wall_seconds",
        criterion="gain_within_budget",
        designs=laws,
    )
    (s.work / "predictive_designs.json").write_text(json.dumps(predictive))
    flow.before_action("prepare", {"direction": "amplitude"})
    ideas = Journal(s, "active").snapshot("ideas")[1]
    assert (
        ideas["bayesian_designs"][prepared["search_id"]]["recommended"]
        == prepared["candidates"]["amplitude"]
    )
    selected = s.explore(
        "select", {"direction": "amplitude", "reason": "Use exact fixture information gain"}
    )
    flow.after_action("select", selected, {"reason": "Highest expected mechanism information"})
    (s.work / "calc.py").write_text(
        "from pathlib import Path\nPath('result.json').write_text('{\"amplitude\":0.5}')"
    )
    row = s.run(
        "calc.py", args=[], inputs=[], outputs=["result.json"], timeout=5, plan=selected["plan"]
    )
    finish(s, row["id"])
    flow.settle()
    posterior = Journal(s, "active").snapshot("ideas")[1]["bayesian_observations"][row["id"]][
        "posterior"
    ]
    assert posterior["diffusion"] == pytest.approx(0.95)
    assert not Journal(s, "active").snapshot("cognition")[1]["cognitive_state"]["verified"]


def test_actual_local_failure_searches_repairs_without_rewriting_scientific_core(tmp_path):
    s = study(tmp_path, repair="active", experience="active")
    first = direction("amplitude")
    s.explore("propose", {"directions": [first]})
    normal = Decisions(first)

    def decisions(task, schema, data):
        if schema["title"] == "ReflectedOutcome":
            eid = data["receipts"][0]["id"]
            core = dict(
                proposition=first["question"],
                mechanism=first["mechanism"],
                domain="periodic linear regime",
                observable=first["observable"],
                falsifier="A controlled amplitude outside the prediction",
                invariant_controls=first["controls"],
            )
            return dict(
                finding=(
                    "The implementation raised an exception; there is no scientific counterexample"
                ),
                diagnosis="A local program defect",
                lesson="Repair implementation while keeping the same scientific question",
                boundary="No physical inference from a failed run",
                contributions=[],
                completion=dict(
                    trajectory=["Native execution failed"],
                    result="Local implementation failure",
                    status="observed",
                    failure_kind="implementation",
                    evidence_refs=[eid],
                ),
                repair=dict(
                    case="local_program",
                    core=core,
                    domains={
                        "implementation": {
                            "original": dict(
                                implementation="Original broken program",
                                test="Same two-grid amplitude comparison",
                                cost=1.0,
                                edit_penalty=0.0,
                            ),
                            "fixed": dict(
                                implementation="Fix the program's invalid variable",
                                test="Same two-grid amplitude comparison",
                                cost=1.0,
                                edit_penalty=1.0,
                            ),
                        }
                    },
                    original={"implementation": "original"},
                    conflicts=[
                        dict(
                            assignments={"implementation": "original"},
                            defect="Recorded exception",
                            source=eid,
                        )
                    ],
                    budget=30.0,
                    unit="wall_seconds",
                ),
            )
        if schema["title"] == "CoreEquivalence":
            return dict(
                preserved=True, rationale="Original physical question and controls retained"
            )
        if schema["title"] == "RepairImplementations":
            candidate = data["repairs"]["proposals"][0]["candidate"]
            child = dict(
                first,
                id="fixed_program",
                parent=first["id"],
                evidence_refs=data["receipts"],
                repair_case="local_program",
                repair_candidate=candidate,
                test=first["test"],
                distinctness="Execution-only correction of a recorded local defect",
            )
            return dict(
                designs=[
                    dict(
                        direction=child,
                        controls=[
                            dict(
                                name="Preserve grids",
                                kind="numerical",
                                arrangement="Original two grids",
                            )
                        ],
                        score=dict(
                            D=None,
                            I=None,
                            U=None,
                            F=None,
                            unknown_reason="Repair requires validation",
                            reasons={k: "Not yet measured" for k in "DIUF"},
                        ),
                        cheaper_alternative="Repair rather than discard the core",
                    )
                ]
            )
        return normal(task, schema, data)

    flow = ScientificWorkflow(s, decisions, time.time() + 90)
    flow.before_action("prepare", {"direction": "amplitude"})
    selected = s.explore(
        "select", {"direction": "amplitude", "reason": "Test the controlled signature"}
    )
    flow.after_action("select", selected, {"reason": "Test the controlled signature"})
    (s.work / "broken.py").write_text("raise ValueError('local implementation defect')")
    row = s.run(
        "broken.py", outputs=["result.json"], timeout=5, stage="exploration", plan=selected["plan"]
    )
    until = time.monotonic() + 10
    while (
        s._read("experiments", row["id"])["status"] in {"queued", "running"}
        and time.monotonic() < until
    ):
        time.sleep(0.02)
    assert s._read("experiments", row["id"])["status"] == "failed"
    flow.settle()
    repaired = next(n for n in s.explore("tree")["nodes"] if n["id"] == "fixed_program")
    assert repaired["mechanism"] == first["mechanism"]
    assert repaired["question"] == first["question"]
    assert repaired["repair_case"] == "local_program"
    memory = next(iter(Journal(s, "active").snapshot("memory")[1]["experiences"].values()))
    assert memory["outcome"] == "failure" and memory["status"] != "proposition_falsified"


def test_independent_views_rejoin_full_sources_and_receive_strong_worker_review(tmp_path):
    from tests.test_research_helpers import assignment, request, result

    s = study(tmp_path, isolation="active", visibility="active")
    (s.work / "calc.py").write_text("# Historical preference HIDDEN_CLOSURE; not a raw observation")
    req = request(s, independent_ideas=True)
    ids = s.assign_helpers(
        [assignment(req["id"], name) for name in ["full.txt", "raw.txt"]], [], director="fixture"
    )
    for task in ids:
        result(s, task)
    s.help_status(req["id"])
    seen = []

    def review(task, schema, data):
        assert schema["title"] == "FullEvidenceReunion"
        assert "HIDDEN_CLOSURE" in data["primary_sources"]["calc.py"]
        assert {p["view"] for p in data["proposals"]} == {"full", "observations"}
        assert data["original_protocol"] == s.manifest["operator_protocol"]
        seen.append(data)
        return dict(
            request=req["id"],
            proposals=[
                dict(
                    helper=i,
                    decision="reject",
                    rationale="The fixture text has no concrete mechanism prediction to execute",
                )
                for i in ids
            ],
        )

    flow = ScientificWorkflow(s, review, time.time() + 60)
    flow.settle()
    flow.settle()
    assert len(seen) == 1
    assert flow._state()["reunions"][req["id"]]["proposals"][0]["decision"] == "reject"
    assert s._all("experiments") == []


def test_legacy_tree_only_selection_keeps_missing_precommit_without_blocking_reflection(tmp_path):
    service = study(tmp_path, progress="active", experience="active")
    initial = direction("amplitude")
    service.explore("propose", {"directions": [initial]})
    flow = ScientificWorkflow(service, Decisions(initial), time.time() + 120)
    flow.before_action("prepare", {"direction": "amplitude"})
    selected = service.explore(
        "select", {"direction": "amplitude", "reason": "Controlled contrast"}
    )
    flow.after_action("select", selected, {"reason": "Controlled contrast"})
    (service.work / "calc.py").write_text(
        "from pathlib import Path\nPath('result.json').write_text('{\"amplitude\":0.5}')"
    )
    run = service.run(
        "calc.py", outputs=["result.json"], stage="exploration", plan=selected["plan"], timeout=5
    )
    finish(service, run["id"])
    # Historical fixture: the old explicit-note path executed without selecting
    # its portfolio search. Preserve that absence rather than backdating a choice.
    legacy = service._taste_load()
    search = next(iter(legacy["searches"].values()))
    search.update(selected=None, plan=None)
    service._taste_save(legacy)
    flow.settle()
    assert flow._state()["feedback_unavailable"]
    assert flow._state()["settled"]
    assert not service._taste_load()["feedback"]
    retained = next(iter(service._taste_load()["searches"].values()))
    assert retained["selected"] is None and retained["plan"] is None


def test_helper_analysis_cannot_enter_primary_observations_or_block_source_preparation(tmp_path):
    from conjecture_solver.scientific_contracts import SourceDatum, register_inputs

    service = study(tmp_path, context="active", isolation="active")
    derived = service.work / "handoff.md"
    derived.write_text("The helper calculated a diagnostic value of 17 mT.")
    (service.root / "helper_imports").mkdir()
    put(service.root / "helper_imports/import.json", {"destination": "handoff.md"})
    datum = SourceDatum(
        id="derived_value",
        kind="observation",
        quantity="field",
        value=17,
        unit="mT",
        source="handoff.md",
        quote=derived.read_text(),
        locator="line 1",
    )
    store = {}
    register_inputs(service, store, [datum])
    assert raw_inputs(service, store) == ([], [])
    calls = []

    def extract(task, schema, data):
        calls.append(data["source"])
        return {"records": []}

    flow = ScientificWorkflow(service, extract, time.time() + 60)
    flow.observe_source(derived)
    assert "handoff.md" not in flow.sources
    # Recovering an old queue must also skip the derived analysis without calling a model.
    flow.sources = {"handoff.md"}
    flow.prepare_inputs()
    assert calls == ["operator_protocol"]


def test_contribution_schema_requires_output_path_pairs():
    from conjecture_solver.scientific_contracts import Contribution

    schema = Contribution.model_json_schema()["properties"]["metrics"]["additionalProperties"]
    assert schema["minItems"] == schema["maxItems"] == 2


def test_retry_of_same_selection_does_not_extract_another_source_page(tmp_path):
    service = study(tmp_path, context="active", isolation="active")
    calls = []

    def extract(task, schema, data):
        calls.append((data["source"], data["offset"]))
        return {"records": []}

    source = service.work / "paper.txt"
    source.write_text("Unprocessed primary source.\n" * 2000)
    flow = ScientificWorkflow(service, extract, time.time() + 60)
    flow.observe_source(source)
    flow.prepare_inputs(max_pages=1)
    after = list(calls)
    recovered = ScientificWorkflow(service, extract, time.time() + 60)
    assert recovered.before_action("select", {"direction": "same_decision"}) is None
    assert calls == after
    assert not flow._state()["input_sources"].get("paper.txt", {}).get("complete", False)
    # The complete queue remains available when constructing an independent raw view.
    recovered.prepare_inputs()
    assert recovered._state()["input_sources"]["paper.txt"]["complete"]


def test_long_stage_context_keeps_recent_call_groups_and_exact_readable_history(tmp_path):
    import hashlib

    service = study(tmp_path, visibility="active")
    flow = ScientificWorkflow(service, lambda *a: None, time.time() + 60)
    messages = [
        dict(role="system", content="Original scientific authority"),
        dict(role="user", content="Long earlier planning context " * 4000),
    ]
    for i in range(12):
        messages.extend(
            [
                dict(
                    role="assistant",
                    content="",
                    tool_calls=[
                        dict(
                            id=f"call_{i}",
                            type="function",
                            function=dict(name="read_file", arguments="{}"),
                        )
                    ],
                ),
                dict(role="tool", tool_call_id=f"call_{i}", content=f"Exact result {i} " * 1500),
            ]
        )
    flow.visibility({"messages": copy.deepcopy(messages[:4])})
    view = flow.visibility({"messages": copy.deepcopy(messages)})
    actual = {m.get("tool_call_id") for m in view["messages"] if m["role"] == "tool"}
    assert actual == {f"call_{i}" for i in range(4, 12)}
    state_text = next(
        m["content"]
        for m in view["messages"]
        if m["role"] == "user" and "history_archive" in m["content"]
    )
    state = json.loads(state_text.split("\n", 1)[1])
    reference = state["history_archive"]
    raw = (service.work / reference["path"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == reference["sha256"]
    index = json.loads(raw)
    assert index["format"] == "message_index_v1"
    assert [
        json.loads((service.work / item["path"]).read_text()) for item in index["messages"]
    ] == messages[:-16]
    assert messages[1]["content"].startswith("Long earlier planning context")


def test_runtime_recovery_archives_old_failure_instead_of_presenting_it_as_new(tmp_path):
    service = study(tmp_path, visibility="active")
    folder = service.root / "engineering_maintenance/messages"
    folder.mkdir(parents=True)
    put(
        folder / "fix.json",
        dict(
            id="maintenance_fix",
            created_at=time.time(),
            message="The prior interface failure was repaired",
        ),
    )
    flow = ScientificWorkflow(service, lambda *a: None, time.time() + 60)
    messages = [
        dict(role="system", content="Preserve scientific authority"),
        dict(
            role="assistant",
            content="",
            tool_calls=[
                dict(id="old", type="function", function=dict(name="terminal", arguments="{}"))
            ],
        ),
        dict(role="tool", tool_call_id="old", content="OLD_INTERFACE_FAILURE"),
    ]
    view = flow.visibility({"messages": copy.deepcopy(messages)})
    assert "OLD_INTERFACE_FAILURE" not in json.dumps(view)
    state = json.loads(view["messages"][1]["content"].split("\n", 1)[1])
    assert "not a new failed call" in state["runtime_recovery"]
    index = json.loads((service.work / state["history_archive"]["path"]).read_text())
    assert [
        json.loads((service.work / item["path"]).read_text()) for item in index["messages"]
    ] == messages

    messages.extend(
        [
            dict(
                role="assistant",
                content="",
                tool_calls=[
                    dict(
                        id="after_repair",
                        type="function",
                        function=dict(name="write_file", arguments="{}"),
                    )
                ],
            ),
            dict(role="tool", tool_call_id="after_repair", content="Saved the implementation"),
        ]
    )
    continued = flow.visibility({"messages": copy.deepcopy(messages)})
    assert "OLD_INTERFACE_FAILURE" not in json.dumps(continued)
    assert continued["messages"][-1]["content"] == "Saved the implementation"


def test_copied_director_snapshot_is_context_and_never_a_primary_observation(tmp_path):
    from conjecture_solver.scientific_contracts import derived_helper_sources

    service = study(tmp_path, visibility="active")
    source = service.work / "current.json"
    source.write_text(
        json.dumps(
            [
                dict(
                    id="director_fixture",
                    decision="replan",
                    authority="Independent strategic oversight",
                    rationale="An unreviewed interpretation, not a measurement",
                )
            ]
        )
    )
    assert "current.json" in derived_helper_sources(service, ["current.json"])
    flow = ScientificWorkflow(service, lambda *a: None, time.time() + 60)
    flow.observe_source(source)
    assert "current.json" not in flow.sources


def test_ready_native_test_selects_and_runs_with_zero_hidden_model_calls(tmp_path):
    from conjecture_solver.workspace_agent import agent_tools

    service = study(tmp_path, progress="active", experience="active", novelty="active")
    first = direction("direct")
    service.explore("propose", {"directions": [first]})
    calls = []

    def forbidden(*args):
        calls.append(args)
        raise AssertionError("A ready test must not wait for another planning model")

    flow = ScientificWorkflow(service, forbidden, time.time() + 60)
    tools = {t.name: t for t in agent_tools(service.work, flow.deadline, scientific_workflow=flow)}
    selected = json.loads(
        tools["research_direction"].forward(
            "select",
            {"direction": "direct", "reason": "Execute the prepared discriminator"},
        )
    )
    (service.work / "direct.py").write_text(
        "from pathlib import Path\nPath('result.json').write_text('{\"amplitude\":0.5}')"
    )
    run = json.loads(
        tools["run_direction_probe"].forward(
            "direct",
            "direct.py",
            [],
            ["result.json"],
            5,
            stage="exploration",
            measurements={"amplitude": ["result.json", "amplitude"]},
        )
    )
    finish(service, run["id"])
    assert selected["plan"] == service._read("experiments", run["id"])["plan"]
    assert not calls
    assert (
        service.compare([run["id"]], {"amplitude": ["result.json", "amplitude"]})["rows"][0][
            "metrics"
        ]["amplitude"]["value"]
        == 0.5
    )


def test_reading_archived_history_never_reenters_primary_scientific_inputs(tmp_path):
    from conjecture_solver.scientific_contracts import derived_helper_sources, raw_inputs
    from conjecture_solver.workspace_protocol import history_archive

    service = study(tmp_path, isolation="active", context="active")
    ref = history_archive(
        service.work,
        [dict(role="assistant", content="A historical explanation with a quoted number: 12.5 mm")],
    )
    index = json.loads((service.work / ref["path"]).read_text())
    names = [ref["path"], index["messages"][0]["path"]]
    flow = ScientificWorkflow(
        service, lambda *a: pytest.fail("No extraction for archives"), time.time() + 60
    )
    for name in names:
        flow.observe_source(service.work / name)
    assert not flow.sources
    assert derived_helper_sources(service, names) == set(names)
    # Old saved input records for a tool transcript must also stay out of blind views.
    observations, constraints = raw_inputs(
        service, {"scientific_inputs": {"old": {"source": names[-1]}}}
    )
    assert observations == constraints == []


def test_projection_keeps_actual_assignment_and_unexecuted_plan_after_closed_branch(tmp_path):
    service = study(tmp_path, visibility="active")
    note = service.note(
        "Implement the pending matched evolution and write evolution.json", kind="next_test"
    )
    (service.work / "solver.c").write_text("/* unfinished actual implementation */")
    flow = ScientificWorkflow(
        service, lambda *a: pytest.fail("No extra planning call"), time.time() + 60
    )
    flow.task = "Continue the acknowledged implementation with the original question."
    messages = [
        dict(role="system", content="Authority"),
        dict(role="user", content="An old speculative preference"),
    ]
    for i in range(12):
        messages.extend(
            [
                dict(
                    role="assistant",
                    content="",
                    tool_calls=[
                        dict(
                            id=f"read_{i}",
                            type="function",
                            function=dict(name="read_file", arguments="{}"),
                        )
                    ],
                ),
                dict(role="tool", tool_call_id=f"read_{i}", content="A large tool result " * 2000),
            ]
        )
    projected = flow.visibility({"messages": messages})
    data = json.loads(projected["messages"][1]["content"].split("\n", 1)[1])
    assert data["current_assignment"] == flow.task
    assert data["execution_state"]["unexecuted_plans"][-1]["id"] == note["id"]
    assert data["execution_state"]["unexecuted_plans"][-1]["statement"].endswith("evolution.json")
    assert data["execution_state"]["working_files"] == [
        dict(path="solver.c", bytes=len("/* unfinished actual implementation */"))
    ]
    assert "old speculative preference" not in json.dumps(projected)
    tools = [m for m in projected["messages"] if m["role"] == "tool"]
    assert len(tools) == 8


def test_native_measure_schema_matches_the_working_measure_entrypoint(tmp_path):
    from conjecture_solver.workspace_agent import agent_tools

    service = study(tmp_path)
    tool = next(
        t for t in agent_tools(service.work, time.time() + 60) if t.name == "research_direction"
    )
    schema = json.loads(tool.forward("schema", {"action": "measure"}))
    assert set(schema["required"]) == {"experiment", "metrics"}
    assert schema["properties"]["metrics"]["additionalProperties"]["minItems"] == 2


def test_strategy_uses_real_issue_identities_and_does_not_cache_invalid_forecasts(tmp_path):
    from pydantic import ValidationError

    s = study(tmp_path, strategy="active")
    replies = []

    def ask(task, schema, data):
        resolves = schema["$defs"]["RegisteredScenario"]["properties"]["resolves"]
        assert resolves["items"]["const"] == "root"
        assert data["cognition"]["open_issues"] == {"root": "P0"}
        refs = ["P0"] if not replies else ["root"]
        replies.append(refs)
        return dict(
            routes=[
                dict(
                    strategy=route,
                    operation="Distinct operation " + route,
                    rationale="Compare one bounded scientific route",
                    seconds=1,
                    switch_seconds=0,
                    scenarios=[
                        dict(
                            outcome="Test discriminates the original issue",
                            probability=1,
                            resolves=refs,
                        )
                    ],
                )
                for route in ("deepen", "change_method", "reframe", "explore")
            ]
        )

    flow = ScientificWorkflow(s, ask, time.time() + 120)
    with pytest.raises(ValidationError, match="root"):
        flow.compare_strategy()
    assert not flow._state().get("model_results")
    flow.compare_strategy()
    assert flow._state()["strategy"]["routes"]
    flow.compare_strategy()
    assert len(replies) == 2


def test_copied_host_status_is_not_source_evidence_but_named_scientific_data_is(tmp_path):
    from conjecture_solver.scientific_contracts import derived_helper_sources

    service = study(tmp_path, visibility="active")
    host = service.work / "arbitrary.json"
    put(host, service.status())
    data = service.work / "status_measurement.json"
    put(data, dict(temperature_eV=12, source="independent diagnostic"))
    flow = ScientificWorkflow(service, lambda *a: None, time.time() + 60)
    flow.observe_source(host)
    flow.observe_source(data)
    assert "arbitrary.json" in derived_helper_sources(service, [host.name, data.name])
    assert host.name not in flow.sources
    assert data.name in flow.sources


def test_exploratory_output_waits_for_measurement_then_checks_each_grid(tmp_path):
    from conjecture_solver.scientific_exploration import exploration_checkpoint

    s = study(tmp_path)
    first = direction("probe", metrics={})
    s.explore("propose", {"directions": [first]})
    selected = s.explore("select", {"direction": "probe", "reason": "Run matched controls"})
    (s.work / "probe.py").write_text(
        "import json,sys\nfrom pathlib import Path\n"
        "data={'x':float(sys.argv[1])}\n"
        "if sys.argv[1]=='1.25': data['only_first']=1\n"
        "Path('result.json').write_text(json.dumps(data))\n"
    )
    ids = []
    for value in ("1.25", "2.5"):
        row = s.run(
            "probe.py",
            args=[value],
            inputs=[],
            outputs=["result.json"],
            timeout=5,
            stage="exploration",
            plan=selected["plan"],
        )
        finish(s, row["id"])
        ids.append(row["id"])
    tree = exploration_checkpoint(s)
    node = next(n for n in tree["nodes"] if n["id"] == "probe")
    assert all(r["status"] == "awaiting_measurement" for r in node["observations"])
    assert all(r["reason_code"] == "measurement_not_registered" for r in node["observations"])
    s.measure(ids[0], {"x": ["result.json", "x"]})
    tree = exploration_checkpoint(s)
    node = next(n for n in tree["nodes"] if n["id"] == "probe")
    assert {r["experiment"]: r["observed_metrics"]["x"] for r in node["observations"]} == {
        ids[0]: 1.25,
        ids[1]: 2.5,
    }
    assert all(r["status"] == "checked_diagnostic" for r in node["observations"])
    s.measure(ids[0], {"optional": ["result.json", "only_first"]})
    tree = exploration_checkpoint(s)
    node = next(n for n in tree["nodes"] if n["id"] == "probe")
    partial = next(r for r in node["observations"] if r["experiment"] == ids[1])
    assert partial["reason_code"] == "exploratory_fields_partial"
    assert "optional" in partial["measurement_errors"]
    assert partial["observed_metrics"] == {"x": 2.5}
    assert not s.status()["completed"]
