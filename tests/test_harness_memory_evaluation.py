"""Scientific memory and paired evaluation regression checks."""

import copy
import os

import pytest

from conjecture_solver import scientific_memory as ev
from conjecture_solver import scientific_memory as mem


class Reviews:
    def _taste_claim(self, claim):
        assert claim == "root"

    def _taste_evidence(self, refs, *, qualified, claim):
        assert qualified and refs == ["period"]

    def _taste_reference(self, kind, key):
        assert kind == "reviews"
        return dict(
            claim="root",
            status="resolved",
            experiments=["period"],
            verdict=dict(
                decision="needs_revision" if key == "revise" else "approved",
                disposition="falsified" if key == "false" else "supported",
                rationale="Matched reference measurements were independently inspected.",
            ),
        )


def record(store, key, *, task="oscillator", review=None, **attributes):
    obj = {**copy.deepcopy(mem._EXAMPLE), "id": key, "task_id": task, **attributes}
    if review:
        obj.update(review_ref=review, evidence_refs=["period"])
    return mem.record_experience(store, obj, service=Reviews())


def test_pending_review_upgrade_and_falsification_authority():
    store = {}
    assert record(store, "trial")["outcome"] == "pending"
    assert record(store, "trial", review="yes")["outcome"] == "success"
    with pytest.raises(ValueError, match="already"):
        record(store, "trial", review="yes", choice="repeat")
    with pytest.raises(ValueError, match="accepted falsification"):
        record(store, "error", review="yes", status="proposition_falsified")
    record(store, "false", review="false", status="proposition_falsified")
    assert store["experiences"]["false"]["source"]["disposition"] == "falsified"


def test_expel_batches_operations_and_idempotence():
    store = {}
    for key, task, review in (
        ("a", "x", "yes"),
        ("b", "x", "revise"),
        ("c", "y", "yes"),
        ("d", "z", "yes"),
        ("e", "z", "revise"),
        ("f", "y", "revise"),
    ):
        record(store, key, task=task, review=review)
    record(store, "held", task="q", review="yes", partition="held_out")
    batches = mem.extraction_batches(store)
    assert len(batches) == 4 and all("held" not in x["trajectories"] for x in batches)
    assert {b["kind"] for b in batches} == {"same_task_contrast", "cross_task_successes"}
    ops = [
        [dict(id="timing", op="ADD", text="Time two angles.", reason="Two controls")],
        [
            dict(
                id="timing",
                op="EDIT",
                text="Time and replicate.",
                reason="Review favored replication",
            )
        ],
        [dict(id="timing", op="DOWNVOTE", reason="Boundary")],
        [dict(id="timing", op="UPVOTE", reason="Replicated")],
    ]
    for batch, update in zip(batches, ops, strict=True):
        assert mem.extraction_prompt(store, batch)["trajectories"]
        result = mem.apply_operations(store, batch, update)
        assert result == mem.apply_operations(store, batch, update)
    assert store["insights"]["timing"]["importance"] == 3
    assert len(store["insights"]["timing"]["history"]) == 4
    with pytest.raises(ValueError, match="already"):
        mem.apply_operations(store, batches[0], [])


def test_conditional_reactivation_unknown_scope_and_resource_conjunction():
    store = {}
    record(
        store,
        "warm",
        status="conditional_failure",
        conditions={"settings": {"temperature": 38}},
        failed_when={"ranges": {"temperature": [32, None]}},
        applicable_when={"settings": {"rig": "bench"}},
    )
    record(
        store,
        "blocked",
        status="resource_blocked",
        conditions={"resources": {"samples": 2}},
        applicable_when={"capabilities": ["scope"], "min_resources": {"samples": 10}},
    )
    record(store, "never", review="false", status="proposition_falsified")
    record(
        store,
        "sealed",
        partition="held_out",
        status="conditional_failure",
        conditions={"settings": {"temperature": 38}},
        failed_when={"ranges": {"temperature": [32, None]}},
    )
    old = {"settings": {"temperature": 38, "rig": "bench"}, "resources": {"samples": 2}}
    assert not mem.reactivate(store, old, {"settings": {"rig": "bench"}, "capabilities": ["scope"]})
    new = {
        "settings": {"rig": "bench", "temperature": 25},
        "resources": {"samples": 10},
        "capabilities": ["scope"],
    }
    records = mem.reactivate(store, old, new)
    assert {r["experience"] for r in records} == {"warm", "blocked"}
    assert not mem.reactivate(store, new, new)
    assert mem.reactivate(store, old, new) == records
    assert len(store["reactivations"]) == 2


def test_preregistered_decision_freezes_choice_and_binds_only_new_outcomes():
    class Journal(Reviews):
        def _all(self, kind):
            return [{"id": "old-period"}] if kind == "experiments" else [{"id": "old-review"}]

    service = Journal()
    store = {}
    decision = {k: v for k, v in mem._EXAMPLE.items() if k in mem.ProspectiveDecision.model_fields}
    decision.update(conditions={"settings": {"temperature": 38}})
    ck = mem.memory_command(
        "experience", "precommit", {"decision": decision}, store, service=service
    )["checkpoint"]
    assert ck["prior_experiments"] == ["old-period"]
    with pytest.raises(ValueError, match="frozen"):
        mem.precommit(store, dict(decision, choice="repeat"), service)
    first = dict(
        trajectory=["Initial tests saturated at temperature 38"],
        result="Local boundary observed.",
        status="conditional_failure",
        failed_when={"ranges": {"temperature": [32, None]}},
    )
    row = mem.complete(store, decision["id"], first, service)
    assert row["outcome"] == "pending" and row["provenance"]["registration"] == "prospective"
    reviewed = {
        **first,
        "trajectory": [*first["trajectory"], "Independent review requested."],
        "result": "Independent review identified evidence gaps.",
        "evidence_refs": ["period"],
        "review_ref": "revise",
    }
    with pytest.raises(ValueError, match="new experiment"):
        mem.complete(store, decision["id"], dict(reviewed, evidence_refs=["old-period"]), service)
    verified = mem.complete(store, decision["id"], reviewed, service)
    assert verified["outcome"] == "failure" and verified["result"] == reviewed["result"]
    assert mem.reactivate(
        store, {"settings": {"temperature": 38}}, {"settings": {"temperature": 20}}
    )
    with pytest.raises(ValueError, match="complete"):
        record(store, decision["id"])


def test_historical_memory_freezes_scope_and_authority():
    source, target = {}, {}
    record(source, "old", review="yes")
    record(source, "pending")
    record(source, "forbidden", review="yes", partition="held_out")
    receipt = mem.inherit_memory(target, source, "parent")
    assert receipt["experiences"] == 1 and "experiences" not in target
    query = {"scenario": "measure two angles", "conditions": {}}
    hit = mem.recall(target, query, embed=lambda texts: [[1, 0]] * len(texts))["trajectories"][0][
        "experience"
    ]
    assert hit["origin"] == dict(study="parent", local_id="old", authority="historical_advisory")
    assert mem.inherit_memory(target, source, "parent") == receipt
    record(source, "different", review="yes")
    with pytest.raises(ValueError, match="frozen"):
        mem.inherit_memory(target, source, "parent")
    assert (
        len(mem.recall(target, query, embed=lambda texts: [[1, 0]] * len(texts))["trajectories"])
        == 1
    )


def test_value_feedback_off_disables_inherited_credit_reranking(monkeypatch):
    from types import SimpleNamespace

    q = dict(scenario="timing", conditions={})
    calls = []

    def capture(store, query, k, *, use_feedback):
        calls.append(use_feedback)
        return {}

    monkeypatch.setattr(mem, "recall", capture)
    store = {
        "prior_banks": {
            "parent": {"credits": {"some-prior": {"weighted": {"priority_change": 0.2}}}}
        }
    }
    for value in ("off", "shadow", "active"):
        view = SimpleNamespace(
            lane="active",
            frozen_taste_config=lambda mode=value: SimpleNamespace(
                extensions={"value_feedback": mode}
            ),
        )
        mem.memory_command("experience", "recall", {"query": q}, store, service=view)
    assert calls == [False, False, True]


def test_required_real_semantic_backend_and_success_only(monkeypatch):
    store = {}
    record(store, "first", review="yes")
    record(store, "second", review="yes", scenario="compare elapsed time over increasing amplitude")
    record(store, "failed", review="revise")
    record(store, "pending")
    record(store, "held", review="yes", partition="held_out")
    query = dict(scenario="oscillator period", conditions={})
    monkeypatch.setenv("SIMJECTURE_EXPEL_ENCODER", "/unconfigured-semantic-encoder")
    with pytest.raises(ValueError, match="ENCODER"):
        mem.recall(store, query)
    hits = mem.recall(store, query, 1, embed=lambda texts: [[1, 0], [0, 1], [1, 0]])["trajectories"]
    assert [r["experience"]["id"] for r in hits] == ["second"]


@pytest.mark.skipif(
    not os.environ.get("SIMJECTURE_EXPEL_ENCODER"),
    reason="local pinned MPNet assets not configured",
)
def test_real_mpnet_cpu_semantic_recall():
    store = {}
    record(store, "swing", review="yes", scenario="Time a pendulum at two different angles")
    record(store, "rain", review="yes", scenario="Measure precipitation in a tropical forest")
    q = dict(scenario="Estimate the oscillation period across amplitudes", conditions={})
    assert mem.recall(store, q, 1)["trajectories"][0]["experience"]["id"] == "swing"


@pytest.fixture(scope="module")
def pendulum():
    return ev.evaluate(ev.demonstration_plan(), ev._pendulum_trial, ev._pendulum_review)


def test_real_simulation_factorial_receipts_and_review(pendulum):
    assert len(pendulum["runs"]) == 6 * 3 * 4
    assert ev.verify_report(pendulum) == pendulum["id"]
    assert all(r["spent"] == {"period_measurements": 4} for r in pendulum["runs"])
    for c in pendulum["contrasts"]:
        for p in c["partitions"].values():
            assert len(p["pairs"]) == 9
            assert p["metrics"]["knowledge_gain"]["mean"] == 1
            assert p["metrics"]["knowledge_gain"]["sign_flip_p"] == 0.25
    store = {}
    mem.register_evaluation(store, pendulum)
    assert (
        mem.memory_command("evaluation", "reports", {}, store)["reports"][0]["kind"]
        == "demonstration"
    )
    assert all(
        "held_out" not in c["partitions"]
        for c in mem.memory_command("evaluation", "summary", {"report_id": pendulum["id"]}, store)[
            "contrasts"
        ]
    )
    with pytest.raises(ValueError, match="Demonstration"):
        mem.apply_feedback(store, pendulum["id"])


def test_reject_missing_blocks_bad_scores_leaks_and_mismatched_runtime(pendulum):
    for mutate, text in (
        (lambda r: r["runs"].pop(), "Incomplete"),
        (lambda r: r["runs"][0]["metrics"].update(knowledge_gain=99), "score mismatch"),
        (lambda r: r["runs"][0]["runtime"].update(model="other"), "runtime identity"),
        (lambda r: r["runs"][0]["spent"].update(period_measurements=6), "Budget exceeded"),
    ):
        invalid = copy.deepcopy(pendulum)
        mutate(invalid)
        invalid["id"] = ev.digest({k: v for k, v in invalid.items() if k != "id"})
        with pytest.raises(ValueError, match=text):
            ev.verify_report(invalid)
    plan = ev.demonstration_plan()
    plan["cases"][-1]["state"] = plan["cases"][0]["state"]
    with pytest.raises(ValueError, match="leakage"):
        ev.validate_plan(plan)


def test_saturated_pilot_preserves_v1_and_does_not_penalize_transfer():
    import json
    from pathlib import Path

    d = Path(__file__).resolve().parents[1] / "development/harness/memory_pendulum_study_v2"
    reg = json.loads((d / "pre-registration.json").read_text())
    old = json.loads((d / "decision-memory.json").read_text())
    assert old["feedback"]["updates"][0]["priority_change"] == -0.05
    assert mem._priority(old, "reference-challenge") == 0
    store = {}
    mem.record_experience(store, reg["memory_record"])
    ident = mem.register_evaluation(store, json.loads((d / "paired-report.json").read_text()))
    new = mem.apply_feedback(store, ident)["updates"][0]
    assert new["observed_ceiling"] and new["few_independent_tasks"]
    assert new["priority_change"] == 0 and new["policy_version"] == 2


def test_native_campaign_template_changes_one_factor_per_ablation():
    import runpy
    from pathlib import Path

    runner = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "development/harness/memory_study_ablation.py")
    )
    spec = runner["template"]()
    plan = runner["build"](spec, "research")
    assert len(plan["arms"]) == 14 and len(plan["contrasts"]) == 13
    assert len(plan["cases"]) == 3 and len(plan["seeds"]) == 2
    assert len(plan["controls"]["budget"]) == 1  # No launcher-added wall, storage or token ceiling.
    assert all(c["changes"] == [c["id"].removesuffix("-ablation")] for c in plan["contrasts"][1:])


def test_worker_cannot_import_report_or_claim_private_credit(pendulum):
    store = {}
    for action, payload in (
        ("register", pendulum),
        ("apply", {"report": pendulum}),
        ("apply", {"report_id": pendulum["id"]}),
    ):
        with pytest.raises(ValueError):
            mem.memory_command("value_feedback", action, payload, store)
    assert not store


def test_learning_feedback_uses_frozen_idea_and_development_only():
    store = {}
    record(store, "angle", review="yes")
    plan = ev.demonstration_plan()
    # This fixture exercises a trusted adapter; the public demo keeps its label.
    plan["kind"] = "research"
    plan["arms"] = {
        "baseline": {"choice": "reference"},
        "candidate": {
            "choice": {"memory_id": "angle", "content_sha256": mem.memory_digest(store, "angle")}
        },
    }
    plan["contrasts"] = [
        dict(
            id="idea",
            baseline="baseline",
            treatment="candidate",
            changes=["choice"],
            memory_target="angle",
        )
    ]

    def adapter(state, seed, policy, controls):
        high = isinstance(policy["choice"], dict)
        # Force the opposite effect on held-out lengths to catch leakage into priority.
        if state["length_m"] in {0.72, 1.2, 1.8}:
            high = not high
        return ev._pendulum_trial(
            state, seed, dict(angle="separating" if high else "nearby", reference=True), controls
        )

    report = ev.evaluate(plan, adapter, ev._pendulum_review)
    ident = mem.register_evaluation(store, report)
    result = mem.apply_feedback(store, ident)
    assert result["updates"][0]["priority_change"] == 0.25
    assert mem.apply_feedback(store, ident) == result
    repeated = ev.evaluate(plan, adapter, ev._pendulum_review)
    with pytest.raises(ValueError, match="reused"):
        mem.apply_feedback(store, mem.register_evaluation(store, repeated))
