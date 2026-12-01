"""Run the extension through the same study client, helper jobs and Director as the UI."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from conjecture_solver.research_service import ResearchService, put
from conjecture_solver.research_taste import taste_guidance
from conjecture_solver.scientific_contracts import MODULES
from conjecture_solver.scientific_state import Journal, command, transact
from tests.test_research_helpers import assignment, request, result


def study(tmp_path, **modes):
    return ResearchService.create(
        tmp_path / "study",
        "Measure amplitude decay in a periodic medium",
        scientific_taste={"extensions": modes},
    )


def extension(module, action, **inputs):
    return dict(module=module, action=action, inputs=inputs)


def test_public_protocol_schemas_and_no_shadow_in_worker(tmp_path):
    service = study(tmp_path, **{m: ("shadow" if m == "stagnation" else "active") for m in MODULES})
    catalog = service.taste("extension_schema")
    assert set(catalog["modules"]) == set(MODULES) - {"stagnation"}
    for module in catalog["modules"]:
        assert service.taste("extension_schema", {"module": module})["schema"]
    with pytest.raises(ValueError, match="unavailable"):
        service.taste("extension", extension("stagnation", "status"))
    offline = command(service, "shadow", extension("stagnation", "status"))
    assert offline["mode"] == "shadow"
    assert not Journal(service, "active").path.exists()
    assert "stagnation" not in service.brief()["scientific_harness"]["modules"]


def test_frozen_modes_idempotent_restart_and_old_studies(tmp_path):
    original = ResearchService.create(tmp_path / "old", "The old study")
    assert "scientific_harness" not in original.brief()
    assert taste_guidance(original) == ""
    service = study(tmp_path, progress="active")
    service.taste_checkpoint()
    first = service.taste("extension", extension("progress", "status"), key="progress-1")
    resumed = ResearchService(service.root)
    assert resumed.taste("extension", extension("progress", "status"), key="progress-1") == first
    with pytest.raises(ValueError, match="different inputs"):
        service.taste("extension", extension("progress", "status", extra=2), key="progress-1")
    with pytest.raises(ValueError, match="immutable"):
        ResearchService.create(
            service.root,
            service.manifest["hypothesis"],
            scientific_taste={"extensions": {"progress": "shadow"}},
        )


def test_journal_cas_crash_recovery_and_rollback(tmp_path):
    service = study(tmp_path, progress="active")
    journal = Journal(service, "active")
    journal.path.parent.mkdir()
    journal.path.touch()  # process stopped before its first CREATE TABLE committed
    barrier = Barrier(2)

    def increment(i):
        def callback(store):
            barrier.wait(timeout=10)
            store["count"] = i
            return {"count": i}

        return transact(service, "active", "cognition", "test", {"i": i}, callback)

    with ThreadPoolExecutor(2) as pool:
        attempts = [pool.submit(increment, i) for i in (1, 2)]
    assert sum(f.exception() is None for f in attempts) == 1
    assert "Concurrent" in str(next(f.exception() for f in attempts if f.exception()))
    rev, initial = journal.snapshot("cognition")
    assert rev == 1

    def interrupted(store):
        store["count"] = 500
        raise ValueError("invalid evidence")

    with pytest.raises(ValueError, match="invalid evidence"):
        transact(service, "active", "cognition", "test", {}, interrupted)
    assert journal.snapshot("cognition") == (rev, initial)


def test_legacy_modes_have_separate_histories(tmp_path):
    from conjecture_solver.scientific_state import SourceView, legacy_lane
    from tests.test_research_taste import demo

    s = ResearchService.create(
        tmp_path / "mixed",
        "Test diffusion",
        scientific_taste={
            "legacy_modes": {"ledger": "shadow", "search": "active"},
            "extensions": {"repair": "active", "progress": "shadow"},
        },
    )
    shadow = legacy_lane(s, "shadow")
    payload = dict(issue=demo.issue(), reason="Private to the shadow lane")
    shadow.taste("issue", payload)
    assert not s.taste("state")["issues"]
    assert shadow.taste("state")["issues"]
    assert not SourceView(s, "active")._taste_load()["issues"]
    assert SourceView(s, "shadow")._taste_load()["issues"]
    assert s.brief()["scientific_taste"]["issues"] == []
    with pytest.raises(ValueError, match="disabled"):
        s.taste("issue", payload)


def test_prospective_record_checks_host_receipts_at_commit(tmp_path):
    service = study(tmp_path, experience="active")

    def overlapping_experiment(store):
        mark = {"prior_experiments": [], "prior_reviews": []}
        store["precommits"] = {"decision": mark}
        put(service.root / "experiments" / "exp_new.json", {"id": "exp_new"})
        return {"checkpoint": mark}

    (service.root / "experiments").mkdir(exist_ok=True)
    with pytest.raises(ValueError, match="before the prospective choice"):
        transact(service, "active", "memory", "experience.precommit", {}, overlapping_experiment)
    assert not Journal(service, "active").path.exists()


def test_parent_memory_is_a_frozen_prior_and_worker_can_export_records(tmp_path):
    from conjecture_solver.research_continuation import attach
    from conjecture_solver.scientific_memory import memory_schema
    from conjecture_solver.scientific_state import digest

    parent = ResearchService.create(
        tmp_path / "parent",
        "Time an oscillator",
        scientific_taste={"extensions": {"experience": "active"}},
    )
    row = memory_schema("experience")["actions"]["record"]["example"]["experience"].copy()
    row.update(
        status="resource_blocked",
        applicable_when={"min_resources": {"samples": 8}},
        conditions={"resources": {"samples": 2}},
    )
    parent.taste("extension", extension("experience", "record", experience=row))
    original = parent.taste("extension_record", {"kind": "experience", "id": row["id"]})
    assert original["sha256"] == digest(original["content"])
    child = study(tmp_path, experience="active", reactivation="active")
    attach(child, parent.root)
    store = Journal(ResearchService(child.root), "active").snapshot("memory")[1]
    bank = next(iter(store["prior_banks"].values()))
    prior = next(iter(bank["experiences"].values()))
    assert prior["origin"]["authority"] == "historical_advisory"
    assert not child._all("reviews")
    assert (
        child.taste("extension_record", {"kind": "experience", "id": prior["id"]})["content"]
        == prior
    )


def test_ideation_dispatch_freezes_views_and_reunites_without_leaks(tmp_path):
    service = study(tmp_path, isolation="active", visibility="active")
    service.freeze_protocol(
        "Physical constraint: conserve mass\nPrior favored route: HIDDEN_CLOSURE"
    )
    put(service.root / "research.json", {**service.manifest, "director_policy": {"enabled": True}})
    (service.work / "calc.py").write_text("# HIDDEN_CLOSURE")
    req = request(service, independent_ideas=True)
    specs = [
        assignment(req["id"], name) for name in ("full.txt", "HIDDEN_CLOSURE.txt", "scheduled.txt")
    ]
    with pytest.raises(ValueError, match="at least two|distinct full"):
        service.assign_helpers(specs[:1], [], director="director-test")
    ids = service.assign_helpers(
        specs, [], director="director-test", worker_activity={"prior": "HIDDEN_CLOSURE"}
    )
    assert service.assign_helpers(specs, [], director="replay") == ids
    rows = [service._read("helper_tasks", i) for i in ids]
    assert [r["ideation_view"] for r in rows] == ["full", "observations", "scheduled"]
    full, blind, scheduled = [service.root / r["workspace"] for r in rows]
    assert "HIDDEN_CLOSURE" in (full / "CONTEXT.json").read_text()
    assert (full / "inputs/calc.py").is_file()
    view = json.loads((blind / "CONTEXT.json").read_text())
    assert set(view) == {"goal", "constraints", "observations"}
    assert view["constraints"] == ["conserve mass"]
    for path, row in [(blind, rows[1]), (scheduled, rows[2])]:
        assert not (path / "inputs").exists()
        assert "HIDDEN_CLOSURE" not in json.dumps(
            [row, json.loads((path / "CONTEXT.json").read_text())]
        )
    for task in ids:
        assert result(service, task)["status"] == "completed"
    reunion = service.help_status(req["id"])["reunion"]
    assert reunion["original_context_sha256"] == req["context_sha256"]
    assert {p["helper"] for p in reunion["proposals"]} == set(ids)
