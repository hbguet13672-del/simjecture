"""Merge regressions use scripted decisions and native local receipts, never paid models."""

import json
import time

import pytest

from conjecture_solver.research_finalization import ReportAssessment
from conjecture_solver.research_service import ResearchService, put
from conjecture_solver.scientific_exploration import Direction
from conjecture_solver.scientific_state import Journal
from conjecture_solver.scientific_workflow import ScientificWorkflow
from conjecture_solver.workspace_agent import agent_tools
from tests.test_goal_exploration import initialize, proposal
from tests.test_harness_workflow import Decisions, finish, portfolio


def combined_study(tmp_path):
    service = ResearchService.create(
        tmp_path / "combined",
        "Distinguish transport mechanisms and their physical limits",
        workflow_policy="reviewed",
        completion_policy="explore",
        wall_seconds=360,
        execution_backend="process-cooperative",
        free_exploration={"hypothesis_scope": {"transport": "Periodic diffusion and damping"}},
        scientific_taste={
            "mode": "active",
            "extensions": {
                "progress": "active",
                "experience": "active",
                "visibility": "active",
            },
        },
    )
    put(service.root / "research.json", {**service.manifest, "director_policy": {"enabled": True}})
    service.freeze_protocol("Physical constraint: preserve the periodic domain and controls")
    return service


@pytest.mark.parametrize("fits_macro", [True, False])
def test_independent_idea_admission_never_blocks_existing_scientific_work(tmp_path, fits_macro):
    from tests.test_research_helpers import assignment, request, result

    service = ResearchService.create(
        tmp_path / "reunion",
        "Distinguish transport mechanisms",
        completion_policy="explore",
        wall_seconds=360,
        execution_backend="process-cooperative",
        free_exploration={"hypothesis_scope": {"transport": "Periodic diffusion and damping"}},
        scientific_taste={"extensions": {"isolation": "active", "visibility": "active"}},
    )
    put(service.root / "research.json", {**service.manifest, "director_policy": {"enabled": True}})
    service.freeze_protocol("Physical constraint: preserve the periodic domain")
    (service.work / "calc.py").write_text(
        "from pathlib import Path\nPath('result.json').write_text('{\"amplitude\":0.5}')"
    )
    initialize(service)
    service.explore(
        "propose",
        {
            "directions": [
                proposal("existing"),
                proposal(
                    "limit",
                    "limits",
                    question="When do finite boundaries change the inferred decay?",
                    mechanism='Changing domain topology separates boundary effects from local '
                        'transport',
                    observable="Amplitude sensitivity to domain topology",
                    test="Compare two domain topologies at fixed diffusivity and physical time",
                ),
            ]
        },
    )
    item = request(service, independent_ideas=True)
    ids = service.assign_helpers(
        [assignment(item["id"], name) for name in ["full.txt", "raw.txt"]], [], director="fixture"
    )
    for identifier in ids:
        result(service, identifier)
    service.help_status(item["id"])
    reviewed = []

    def decide(task, schema, data):
        if schema["title"] == "ScientificInputs":
            return {"records": []}
        assert schema["title"] == "GoalEvidenceReunion"
        assert data["macro_tree"]["free_exploration"]["decomposition"]["revision"] == 1
        reviewed.append(data)
        retained = proposal(
            "independent",
            "spatial" if fits_macro else "nonexistent_leaf",
            question="Does a second spatial harmonic separate the two mechanisms?",
            mechanism="Compare two registered Fourier modes under identical transport",
            test="Measure relative second-mode decay in the same periodic domain",
            observable="Relative Fourier-mode amplitude",
        )
        return dict(
            request=item["id"],
            proposals=[
                dict(
                    helper=ids[0],
                    decision="revise",
                    direction=retained,
                    rationale="Retain a distinct spatial discriminator with explicit controls",
                ),
                dict(
                    helper=ids[1],
                    decision="reject",
                    rationale="This proposal lacks a distinct executable discriminator",
                ),
            ],
        )

    flow = ScientificWorkflow(service, decide, time.time() + 60)
    flow.settle()
    flow.settle()
    admission = flow._state()["reunions"][item["id"]]["admission"]
    assert admission["status"] == ("admitted" if fits_macro else "deferred")
    assert len(reviewed) == 1
    assert ("independent" in service.explore()["free_exploration"]["assignments"]) == fits_macro
    tools = {t.name: t for t in agent_tools(service.work, flow.deadline, scientific_workflow=flow)}
    chosen = service.explore()["recommended"]
    json.loads(
        tools["research_direction"].forward(
            "select", {"direction": chosen, "reason": "Run the existing in-scope test"}
        )
    )
    record = json.loads(
        tools["run_direction_probe"].forward(
            chosen,
            "calc.py",
            [],
            ["result.json"],
            5,
            stage="exploration",
        )
    )
    finish(service, record["id"])
    assert service._read("experiments", record["id"])["status"] == "succeeded"
    assert len(reviewed) == 1


@pytest.mark.parametrize("ledger_prediction_ids", [False, True])
def test_macro_search_and_harness_share_real_execution_and_keep_hypotheses_scoped(
    tmp_path,
    ledger_prediction_ids,
):
    service = combined_study(tmp_path)
    initialize(service)
    first = proposal("amplitude")
    other = proposal(
        "limits_test",
        "limits",
        question="When does a boundary limit matter?",
        mechanism="Changing the domain separates boundary sensitivity from local transport",
        observable="Amplitude sensitivity to domain topology",
        test="Compare domain topology at fixed diffusivity",
        decision_relevance=0.2,
    )
    service.explore("propose", {"directions": [first, other]})
    basic = Decisions(first)

    def decisions(task, schema, data):
        if schema["title"] == "MacroPortfolio":
            requested = {
                k: data["requested"][k] for k in Direction.model_fields if k in data["requested"]
            }
            bundle = portfolio(requested)
            if ledger_prediction_ids:
                problem = data["macro_contract"]["problem"]
                for design in bundle["designs"]:
                    for p in design["direction"]["predictions"]:
                        p["mechanism"] = ScientificWorkflow._macro_mechanism_id(
                            problem, p["mechanism"]
                        )
            leaf = data["macro_contract"]["problem"]["id"]
            if data["macro_contract"]["new_branch_capacity"] == 0:
                siblings = data["macro_contract"]["existing_siblings"]
                comparator = next(n for n in siblings if n["id"] != requested["id"])
                bundle["designs"][1]["direction"] = {
                    k: comparator[k] for k in Direction.model_fields if k in comparator
                }
                for design in bundle["designs"]:
                    design["direction"]["issue_id"] = requested["issue_id"]
                return bundle
            alternative = bundle["designs"][1]["direction"]
            alternative.update(
                id=leaf + "_alternative",
                subproblem=leaf,
                hypothesis_ids=requested["hypothesis_ids"],
                scope_refs=requested["scope_refs"],
            )
            if leaf == "limits":
                alternative.update(
                    mechanism="Vary observation location to locate finite-domain effects",
                    test="Measure profile shape across the fixed domain",
                    observable="Spatial amplitude profile",
                )
            return bundle
        value = basic(task, schema, data)
        if schema["title"] == "ReflectedOutcome":
            value["branch_assessment"] = dict(
                direction=data["direction"]["id"],
                evidence_refs=[data["receipts"][0]["id"]],
                explanation_contribution=0.5,
                mechanism_identification=0.8,
                counterexample_significance=0.0,
                unresolved_questions=["Physical limits are still unresolved"],
                followup_potential=0.8,
                rationale="The real scalar distinguishes the registered intervals in this scope",
            )
            value["contributions"][0]["issue_id"] = data["direction"]["issue_id"]
            value["contributions"][0]["metrics"] = data["direction"]["metrics"]
            cid = "bounded_" + data["direction"]["id"]
            value["contributions"][0]["id"] = cid
            value["completion"]["contribution_ref"] = cid
        return value

    flow = ScientificWorkflow(service, decisions, time.time() + 90)
    tools = {t.name: t for t in agent_tools(service.work, flow.deadline, scientific_workflow=flow)}
    operation = tools["research_direction"].forward
    prepared = json.loads(operation("prepare", {"direction": "amplitude"}))
    assert prepared["selection_pending"]
    assert prepared["portfolio"]["host_recommended"] == service.explore()["recommended"]
    assert prepared["portfolio"]["macro_revision"] == 1
    chosen = prepared["portfolio"]["host_recommended"]
    assert chosen == "amplitude"
    tree = json.loads(
        operation("select", {"direction": chosen, "reason": "Follow scientific MCTS"})
    )
    assert tree["selections"][-1]["mcts_selection"]["decomposition_revision"] == 1
    (service.work / "calc.py").write_text(
        "from pathlib import Path\nPath('result.json').write_text('{\"amplitude\":0.5}')"
    )
    record = json.loads(
        tools["run_direction_probe"].forward(
            chosen,
            "calc.py",
            [],
            ["result.json"],
            5,
            stage="evidence",
        )
    )
    finish(service, record["id"])
    flow.settle()
    tree = service.explore("checkpoint")
    assert tree["free_exploration"]["statistics"]["root"]["visits"] == 1
    assert tree["free_exploration"]["assessments"][chosen]["current"]
    assert tree["free_exploration"]["rollouts"][record["id"]]["outcome"]["reward"] > 0
    assert len(service._taste_load()["feedback"]) == 1
    assert Journal(service, "active").snapshot("cognition")[1]["cognitive_state"]["verified"] == {}

    # The next macro leaf reuses hypothesis labels but gets separate ledger identities.
    second = json.loads(operation("prepare", {"direction": "limits_test"}))
    assert second["selection_pending"]
    ledger = service._taste_load()
    assert len(ledger["searches"]) == 2
    assert len(ledger["mechanisms"]) == 4
    assert len({m["target"] for m in ledger["mechanisms"].values()}) == 2
    assert tree["recommended"] == "limits_test"
    next_direction = second["portfolio"]["host_recommended"]
    selected = json.loads(
        operation(
            "select",
            {
                "direction": next_direction,
                "reason": "Complete the other macro leaf",
            },
        )
    )
    node = next(n for n in selected["nodes"] if n["id"] == next_direction)
    outputs = sorted({field[0] for field in node["metrics"].values()})
    (service.work / "second.py").write_text(
        "from pathlib import Path\n"
        + "\n".join(f"Path({name!r}).write_text('{{\"amplitude\":0.5}}')" for name in outputs)
    )
    second_record = json.loads(
        tools["run_direction_probe"].forward(
            next_direction,
            "second.py",
            [],
            outputs,
            5,
            stage="evidence",
        )
    )
    finish(service, second_record["id"])
    flow.settle()
    next_direction = service.explore()["recommended"]
    assert next_direction == "spatial_alternative"
    followup = json.loads(
        operation(
            "prepare",
            {"direction": next_direction},
        )
    )
    assert followup["selection_pending"]
    assert len(service._taste_load()["searches"]) == 3
    selected = json.loads(
        operation(
            "select",
            {
                "direction": next_direction,
                "reason": "Use the newly compared remaining alternative",
            },
        )
    )
    flow_choice = next(
        r for r in flow._state()["decisions"].values() if r["plan"] == selected["plan"]
    )
    assert flow_choice["search"] == followup["portfolio"]["search_id"]
    assert len(service.explore()["free_exploration"]["rollouts"]) == 2


def test_stage_context_retains_macro_contract_and_current_selection_rules(tmp_path):
    service = combined_study(tmp_path)
    flow = ScientificWorkflow(service, lambda *args: None, time.time() + 60)
    messages = {
        "messages": [
            {"role": "system", "content": "native instructions"},
            {"role": "user", "content": "HIDDEN_PREFERRED_MECHANISM"},
        ]
    }
    projected = flow.visibility(messages)
    text = projected["messages"][-1]["content"]
    assert '"phase": "macro_decomposition"' in text
    assert "MCTS" in text and "hypothesis_scope" in text
    assert "HIDDEN_PREFERRED_MECHANISM" not in text
    initialize(service)
    projected = flow.visibility(messages)
    assert '"id": "spatial"' in projected["messages"][-1]["content"]
    assert '"id": "limits"' in projected["messages"][-1]["content"]


def test_stage_context_pages_large_proof_methods_without_losing_assignment(tmp_path, monkeypatch):
    import hashlib

    service = combined_study(tmp_path)
    initialize(service)
    tree = service.explore("tree")
    proof = {
        "status": "running",
        "activity": "Agent working",
        "remaining_seconds": 1234,
        "methods": [
            {
                "id": "approved_method",
                "status": "continue",
                "source": "original solver source\n" * 120000,
            }
        ],
        "experiments": [
            {"id": f"exp_{i}", "diagnostics": "measured data" * 1000} for i in range(20)
        ],
        "authority": "Independent reviews retain their declared scope",
    }
    tree["free_exploration"]["parallel_proof"] = proof
    monkeypatch.setattr(service, "explore", lambda action="tree": tree)
    flow = ScientificWorkflow(
        service, lambda *args: pytest.fail("No new model call"), time.time() + 60
    )
    flow.task = "Continue the original paired experiment; preserve the operator controls."
    request = {
        "messages": [
            {"role": "system", "content": "Authority"},
            {"role": "user", "content": flow.task},
        ]
    }
    projected = flow.visibility(request)
    text = projected["messages"][1]["content"]
    data = json.loads(text.split("\n", 1)[1])
    assert len(text.encode()) < 128500
    assert data["current_assignment"] == flow.task
    assert data["operator_protocol"] == service.manifest["operator_protocol"]
    visible = data["parallel_proof"]
    assert visible["status"] == "running" and visible["remaining_seconds"] == 1234
    for name in ["methods", "experiments"]:
        ref = visible[name]
        raw = (service.work / ref["path"]).read_bytes()
        assert json.loads(raw) == proof[name]
        assert hashlib.sha256(raw).hexdigest() == ref["sha256"]
        assert len(raw) == ref["bytes"]
    assert '"id": "spatial"' in text


def test_report_can_assess_goal_and_scoped_knowledge_in_the_same_original_review():
    verdict = ReportAssessment.model_validate(
        dict(
            decision="accepted",
            summary="Bounded result",
            issues=[],
            goal_assessment=dict(
                answered=False,
                answer="A conditional transport result",
                unresolved_questions=["Device attribution remains unknown"],
                next_decomposition=["Study limits"],
            ),
            knowledge_assessments=[
                dict(
                    contribution="bounded_result",
                    decision="supported_within_scope",
                    rationale="The computed scalar is supported under the stated conditions",
                )
            ],
        )
    )
    assert not verdict.goal_assessment.answered
    assert verdict.knowledge_assessments[0].decision == "supported_within_scope"


def test_novelty_revision_replaces_an_unexecuted_widening_slot_and_retains_history(
    tmp_path, monkeypatch
):
    service = combined_study(tmp_path)
    initialize(service)
    first = proposal("amplitude")
    other = proposal(
        "limits_test",
        "limits",
        question="Which boundary condition matters?",
        mechanism="Domain topology changes boundary effects",
        observable="Boundary sensitivity",
        test="Compare domain topology under a fixed physical regime",
        decision_relevance=0.2,
    )
    service.explore("propose", {"directions": [first, other]})

    def decisions(task, schema, data):
        if schema["title"] != "MacroPortfolio":
            return Decisions(first)(task, schema, data)
        bundle = portfolio(first)
        bundle["designs"][1]["direction"].update(
            subproblem="spatial", hypothesis_ids=["diffusion", "damping"], scope_refs=["transport"]
        )
        return bundle

    flow = ScientificWorkflow(service, decisions, time.time() + 60)
    monkeypatch.setattr(flow, "_inspiration", lambda _: {"source": "fixture inspiration"})

    def revised(design, inspiration):
        if design.direction.id == "amplitude":
            design = design.model_copy(deep=True)
            design.direction.mechanism = "Matched phase-resolved modes separate the same rivals"
            design.direction.test = "Resolve mode phase and amplitude under both grid controls"
        return design

    monkeypatch.setattr(flow, "_novel_design", revised)
    prepared = flow.prepare_selection("amplitude")
    tree = service.explore()
    old = next(n for n in tree["nodes"] if n["id"] == "amplitude")
    assert old["status"] == "closed" and old["plan"] is None
    assert old["superseded_by"] in prepared["candidates"]
    assert old["superseded_by"] in tree["free_exploration"]["assignments"]
    assert tree["free_exploration"]["budget"]["directions"] == 4
    assert tree["free_exploration"]["statistics"] == {}


def test_completed_candidate_generation_survives_host_retry_without_another_model_call(
    tmp_path,
    monkeypatch,
):
    service = combined_study(tmp_path)
    initialize(service)
    first = proposal("amplitude")
    service.explore(
        "propose",
        {
            "directions": [
                first,
                proposal(
                    "limits_test",
                    "limits",
                    question="When does a boundary limit matter?",
                    mechanism="Finite boundaries perturb local decay",
                    test="Compare boundary residuals",
                ),
            ]
        },
    )
    generated = []

    def decide(task, schema, data):
        if schema["title"] == "ScientificInputs":
            return {"records": []}
        assert schema["title"] == "MacroPortfolio"
        generated.append(data)
        bundle = portfolio(first)
        bundle["designs"][1]["direction"].update(
            subproblem="spatial",
            scope_refs=first["scope_refs"],
            hypothesis_ids=first["hypothesis_ids"],
        )
        return bundle

    flow = ScientificWorkflow(service, decide, time.time() + 90)
    monkeypatch.setattr(
        flow,
        "_bind_macro_portfolio",
        lambda *a: (_ for _ in ()).throw(
            RuntimeError("Host transfer interrupted after candidate generation")
        ),
    )
    with pytest.raises(RuntimeError, match="Host transfer interrupted"):
        flow.prepare_selection("amplitude")
    recovered = ScientificWorkflow(service, decide, time.time() + 90)
    prepared = recovered.prepare_selection("amplitude")
    assert prepared["newly_prepared"]
    assert len(generated) == 1
    assert len(prepared["candidates"]) == 2


def test_single_target_experiment_can_compare_frozen_rivals_without_changing_target(tmp_path):
    from conjecture_solver.scientific_workflow import MacroPortfolio

    service = combined_study(tmp_path)
    initialize(service)
    first = proposal("amplitude", hypothesis_ids=["diffusion"])
    service.explore("propose", {"directions": [first]})
    flow = ScientificWorkflow(service, lambda *a: None, time.time() + 60)
    tree = flow._research_tree(service.explore("tree"))
    requested = next(n for n in tree["nodes"] if n["id"] == "amplitude")
    macro = flow._macro_contract(tree, requested)
    bundle = portfolio(first)
    bundle["designs"][1]["direction"].update(
        subproblem="spatial",
        hypothesis_ids=["diffusion"],
        scope_refs=["transport"],
    )
    parsed = MacroPortfolio.model_validate(bundle)
    flow._bind_macro_portfolio(parsed, macro, tree)
    assert parsed.designs[0].direction.hypothesis_ids == ["diffusion"]
    assert len(parsed.designs[0].direction.predictions) == 2
    bad = proposal("unknown_prediction", hypothesis_ids=["diffusion"])
    bad["predictions"][1]["mechanism"] = "unregistered_cause"
    with pytest.raises(ValueError, match="frozen hypothesis"):
        service.explore("propose", {"directions": [bad]})
    parsed = MacroPortfolio.model_validate(bundle)
    parsed.designs[0].direction.predictions[1].mechanism = "unregistered_cause"
    with pytest.raises(ValueError, match="frozen macro"):
        flow._bind_macro_portfolio(parsed, macro, tree)


def test_native_macro_ready_selection_ignores_display_groups_and_other_leaves(tmp_path):
    service = combined_study(tmp_path)
    initialize(service)
    service.explore(
        "propose",
        {
            "directions": [
                proposal("ready"),
                proposal(
                    "other_leaf",
                    "limits",
                    question="Does finite size affect transport?",
                    mechanism="Boundary sensitivity changes the profile",
                    test="Compare two domains",
                ),
            ]
        },
    )
    flow = ScientificWorkflow(
        service, lambda *a: pytest.fail("Ready selection made a model call"), time.time() + 60
    )
    tools = {t.name: t for t in agent_tools(service.work, flow.deadline, scientific_workflow=flow)}
    result = json.loads(
        tools["research_direction"].forward(
            "select", {"direction": "ready", "reason": "Run an already executable discriminator"}
        )
    )
    assert result["active"] == "ready"
    assert any(d["direction"] == "ready" for d in flow._state()["decisions"].values())
    assert not Journal(service, "active").snapshot("memory")[1].get("decisions")


def test_portfolio_and_native_plan_share_the_validated_tree_cost(tmp_path, monkeypatch):
    service = combined_study(tmp_path)
    initialize(service)
    first = proposal("amplitude", estimated_seconds=6000.0)
    other = proposal(
        "limits_test",
        "limits",
        question="Which boundary condition matters?",
        mechanism="Domain topology changes boundary effects",
        observable="Boundary sensitivity",
        test="Compare domain topology under a fixed physical regime",
    )
    service.explore("propose", {"directions": [first, other]})
    from conjecture_solver.scientific_state import transact

    # Receipt validation is exercised by the real pilot regression. Here isolate
    # whether both planning consumers use that already-validated forecast.
    monkeypatch.setattr(
        service, "estimate_execution_cost", lambda *args: {"estimated_total_seconds": 2.0}
    )
    basis = dict(progress="progress_fixture", execution={}, context={"geometry": "fixed"})

    def attach(state):
        state["directions"]["amplitude"]["cost_calibrations"] = [{"basis": basis}]

    transact(service, "active", "autonomous_exploration", "fixture_calibration", {}, attach)

    def decisions(task, schema, data):
        if schema["title"] != "MacroPortfolio":
            return Decisions(first)(task, schema, data)
        bundle = portfolio(first)
        bundle["designs"][1]["direction"].update(
            subproblem="spatial", hypothesis_ids=["diffusion", "damping"], scope_refs=["transport"]
        )
        return bundle

    flow = ScientificWorkflow(service, decisions, time.time() + 60)
    prepared = flow.prepare_selection("amplitude", novelty=False)
    search = service._taste_load()["searches"][prepared["search_id"]]
    candidate = next(
        c for c in search["candidates"] if c["candidate_id"] == prepared["candidates"]["amplitude"]
    )
    assert candidate["estimated_seconds"] == candidate["estimated_cost"] == 2.0
    chosen = service.explore(
        "select", {"direction": "amplitude", "reason": "Use the measured cost"}
    )
    assert service._read("notebook", chosen["plan"])["estimated_seconds"] == 2.0
