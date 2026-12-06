"""Complete monitor data remains fresh without serializing unrelated requests."""

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from conjecture_solver.mvp_monitor import MVPRunMonitor
from conjecture_solver.research_service import put
from conjecture_solver.scientific_data import selection_preview
from conjecture_solver.web.application import SimjectureWebApplication
from tests.test_research_notebook import receipt, service
from tests.test_web import _campaign


def test_discovery_and_listing_share_complete_native_snapshots(tmp_path, monkeypatch):
    study = service(tmp_path)
    receipt(study)
    calls = []
    original = MVPRunMonitor.snapshot

    def snapshot(self, **kwargs):
        calls.append(self.root)
        return original(self, **kwargs)

    monkeypatch.setattr(MVPRunMonitor, "snapshot", snapshot)
    app = SimjectureWebApplication(
        initial_run=study.root, scan_roots=(tmp_path,), runs_root=tmp_path / "runs"
    )
    rows = app.campaigns()
    assert calls == [study.root]
    assert len(rows) == 1
    assert set(rows[0]) == {
        "id", "campaign_id", "display_name", "path", "phase", "phase_label",
        "execution_status", "hypothesis", "modified_at",
    }
    assert rows[0]["hypothesis"] == study.manifest["hypothesis"]


def test_cached_monitor_updates_receipts_reviews_reports_and_artifacts(tmp_path):
    study = service(tmp_path)
    first = receipt(study)
    (study.root / "supervisor").mkdir()
    put(study.root / "supervisor/state.json", {"status": "completed"})
    put(study.root / "research_report.json", {})
    report = study.work / "RESULTS.md"
    report.write_text("First retained report")
    app = SimjectureWebApplication(
        initial_run=study.root, scan_roots=(tmp_path,), runs_root=tmp_path / "runs"
    )
    token = app.initial_campaign
    initial = app.campaign_snapshot(token)
    assert initial["snapshot"]["execution_total"] == 1
    assert initial["snapshot"]["report"]["final_answer"] == report.read_text()
    # Returned dictionaries cannot corrupt the stored complete projection.
    initial["snapshot"]["report"]["final_answer"] = "Caller mutation"
    assert app.campaign_snapshot(token)["snapshot"]["report"]["final_answer"] == report.read_text()

    receipt(study, "exp_later")
    put(study.root / "reviews/review_later.json", {
        "id": "review_later", "claim": "root", "status": "resolved", "created_at": 1,
        "experiments": [first["id"]], "verdict": {
            "decision": "approved", "disposition": "falsified", "rationale": "Fixture verdict",
        },
    })
    old = report.stat()
    report.write_text("Later retained report")
    os.utime(report, ns=(old.st_atime_ns, old.st_mtime_ns))
    updated = app.campaign_snapshot(token)
    assert updated["snapshot"]["execution_total"] == 2
    assert updated["snapshot"]["claims"][0]["status"] == "falsified"
    assert updated["snapshot"]["report"]["final_answer"] == "Later retained report"
    artifact = study.root / "experiments" / first["id"] / "workspace/result.json"
    artifact.write_text('{"new_preview": 37}')
    fresh = app.campaign_snapshot(token)
    indexed = next(a for a in fresh["artifacts"]
                   if a["path"].endswith(first["id"] + "/workspace/result.json"))
    assert "new_preview" in indexed["preview_text"]


def test_slow_campaign_discovery_does_not_block_another_study(tmp_path, monkeypatch):
    first = _campaign(tmp_path / "first")
    second = _campaign(tmp_path / "second")
    app = SimjectureWebApplication(
        initial_run=first, scan_roots=(tmp_path,), runs_root=tmp_path / "runs"
    )
    token = app.registry.register(second)
    started, release = threading.Event(), threading.Event()

    def slow_refresh(**kwargs):
        started.set()
        assert release.wait(5)

    monkeypatch.setattr(app.registry, "refresh", slow_refresh)
    with ThreadPoolExecutor(max_workers=2) as workers:
        listing = workers.submit(app.campaigns)
        try:
            assert started.wait(2)
            detail = workers.submit(app.campaign_snapshot, token)
            assert detail.result(timeout=2)["campaign"] == token
        finally:
            release.set()
        assert len(listing.result(timeout=5)) == 2


def test_data_preview_cache_invalidates_replacement_and_keeps_hash_checks(tmp_path):
    study = service(tmp_path)
    item = receipt(study, payload={"value": 1})
    path = study.root / "experiments" / item["id"] / "workspace/result.json"
    value, _, _ = selection_preview(path)
    value["value"] = 99
    assert selection_preview(path)[0]["value"] == 1
    old = path.stat()
    replacement = path.with_suffix(".new")
    replacement.write_text(json.dumps({"value": 2}))
    os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns))
    replacement.replace(path)
    assert selection_preview(path)[0]["value"] == 2
    with pytest.raises(ValueError, match="artifact changed"):
        study.compare([item["id"]], {"value": ["result.json", "value"]})
