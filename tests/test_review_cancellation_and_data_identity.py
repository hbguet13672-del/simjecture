"""Recovery and immutable data regressions; reviewer answers are scheduling doubles."""

import json

import pytest

from conjecture_solver import scientific_data
from conjecture_solver.research_finalization import ReportAssessment
from conjecture_solver.research_service import ResearchVerdict, fingerprint, put, sha
from conjecture_solver.review_assets import freeze_file, read_asset
from conjecture_solver.scientific_review import ReviewVerdict
from tests.test_minimal_claim_review import verdict
from tests.test_research_finalization import fixture as supervisor
from tests.test_research_notebook import receipt, service
from tests.test_research_service import completed


def reply(directory, value):
    (directory / "response.json").write_text(
        json.dumps(
            {"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps(value)}}
        )
        + "\n"
        + json.dumps({"type": "turn.completed", "usage": {}})
        + "\n"
    )


def test_one_broken_claim_review_does_not_starve_others_or_repeat(tmp_path, monkeypatch):
    sup = supervisor(tmp_path)
    (sup.service.work / "calc.py").write_text(
        "from pathlib import Path\nPath('result.json').write_text('{\"value\":4}')\n"
    )
    row = completed(sup.service)
    bad = sup.service.review([row["id"]], "First finite calculation", disposition="falsified")
    good = sup.service.review([row["id"]], "Second finite calculation", disposition="falsified")
    sup.service.wait("Await both review requests", reviews=[bad["id"], good["id"]])
    calls = []

    def launch(directory, prompt, **kwargs):
        calls.append(directory)
        packet = json.loads((directory / "packet.json").read_text())
        value = (
            {}
            if packet["request"]["conclusion"].startswith("First")
            else verdict(
                decision="needs_revision",
                disposition="unresolved",
                rationale="需要核对。",
                evidence_gaps=["Check the reference value"],
                next_test="Compare the reference",
            )
        )
        reply(directory, value)
        return 0

    monkeypatch.setattr(sup, "launch", launch)
    sup.process_reviews()
    sup.process_reviews()
    assert len(calls) == 2
    assert sup.service.review_status(bad["id"])["status"] == "cancelled"
    assert sup.service.review_status(good["id"])["status"] == "resolved"
    assert sup.service.waiting_status()["status"] == "woken"
    assert not sup.worker_checkpoint_requested()
    assert sup.service.status()["original_disposition"] == "unresolved"


def test_previously_failing_review_is_cancelled_without_another_model_call(tmp_path, monkeypatch):
    sup = supervisor(tmp_path)
    (sup.service.work / "calc.py").write_text(
        "from pathlib import Path\nPath('result.json').write_text('{\"value\":4}')\n"
    )
    row = completed(sup.service)
    request = sup.service.review([row["id"]], "Finite calculation", disposition="falsified")
    put(
        sup.root / "reviews" / (request["id"] + ".json"),
        request | {"last_transport_error": "Old malformed response"},
    )
    monkeypatch.setattr(sup, "launch", lambda *a, **k: pytest.fail("Do not repeat a broken review"))
    sup.process_reviews()
    assert sup.service.review_status(request["id"])["status"] == "cancelled"


def test_cancelled_review_returns_control_to_the_worker(tmp_path, monkeypatch):
    sup = supervisor(tmp_path)
    (sup.service.work / "calc.py").write_text(
        "from pathlib import Path\nPath('result.json').write_text('{\"value\":4}')\n"
    )
    row = completed(sup.service)
    request = sup.service.review([row["id"]], "Finite calculation", disposition="falsified")
    calls = []

    def launch(directory, prompt, *, judge=False, **kwargs):
        calls.append("reviewer" if judge else "worker")
        if judge:
            reply(directory, {})
        else:
            sup.cancelled = True  # End after observing the actual next Worker launch.
        return 0

    monkeypatch.setattr(sup, "launch", launch)
    monkeypatch.setattr(sup, "attention_tick", lambda: None)
    monkeypatch.setattr(sup, "run_oversight", lambda: None)
    monkeypatch.setattr(sup, "maintain_journal", lambda: None)
    assert sup.run() == 0
    assert calls == ["reviewer", "worker"]
    assert sup.state["status"] == "cancelled"
    assert sup.service.review_status(request["id"])["status"] == "cancelled"
    assert "last_error" not in sup.state


@pytest.mark.parametrize("required", [False, True])
def test_failed_method_review_cancels_its_optional_gate(tmp_path, monkeypatch, required):
    from tests.test_research_oversight import make, proposal

    s, sup = make(tmp_path, required=required)
    # Exercise the older reviewed workflow, including its optional method gate.
    s.manifest["workflow_policy"] = "reviewed"
    put(s.root / "research.json", s.manifest)
    method = proposal(s)
    calls = []

    def launch(directory, prompt, **kwargs):
        calls.append(1)
        reply(directory, {})
        return 0

    monkeypatch.setattr(sup, "launch", launch)
    sup.process_methods()
    sup.process_methods()
    current = s._read("methods", method["id"])
    assert calls == [1] and current["status"] == "cancelled"
    assert "verdict" not in current
    assert not sup.worker_checkpoint_requested()
    if required:
        with pytest.raises(ValueError, match="independent review"):
            s.check_method(current["binding"], method["id"], "evidence")
    else:
        s.check_method(current["binding"], method["id"], "evidence")
    changed = current["binding"] | {"inputs": {"calc.py": "0" * 64}}
    with pytest.raises(ValueError, match="source/runtime changed"):
        s.check_method(changed, method["id"], "evidence")


def test_invalid_progress_review_is_not_repeated_without_new_results(tmp_path, monkeypatch):
    from tests.test_research_oversight import make

    s, sup = make(tmp_path)
    sup.state["last_oversight_at"] = 0
    calls = []

    def launch(directory, prompt, **kwargs):
        calls.append(1)
        reply(directory, {})
        return 0

    monkeypatch.setattr(sup, "launch", launch)
    sup.run_oversight()
    sup.state["last_oversight_at"] = 0
    sup.run_oversight()
    assert calls == [1]
    (s.work / "calc.py").write_text("print('actual changed program')\n")
    sup.run_oversight()
    assert calls == [1, 1]


@pytest.mark.parametrize("policy", ["science_first", "reviewed"])
def test_optional_claim_annotations_and_short_chinese_reason_never_reject_core(tmp_path, policy):
    s = service(tmp_path)
    s.manifest["workflow_policy"] = policy
    put(s.root / "research.json", s.manifest)
    row = receipt(s)
    row["stage"] = "evidence"
    put(s.root / "experiments" / (row["id"] + ".json"), row)
    request = s.review([row["id"]], "A finite recorded value", disposition="falsified")
    raw = verdict(
        disposition="falsified",
        rationale="反例成立。",
        research_support={"invalid": "annotation"},
        criterion_scores={"unused": {"invalid": True}},
        knowledge_assessments=[{"invalid": "annotation"}],
    )
    s.record_verdict(
        request["id"], raw, packet_sha256=fingerprint(s.packet(s.review_body(request)))
    )
    assert s.review_status(request["id"])["verdict"]["rationale"] == "反例成立。"
    assert ResearchVerdict.from_response(raw).decision == "approved"
    assert (
        ReviewVerdict(
            decision="rejected", rationale="依据不足。", evidence_gaps=["核对数据"]
        ).decision
        == "rejected"
    )


def test_report_timeout_retries_the_same_packet_and_ignores_optional_metadata(
    tmp_path, monkeypatch
):
    sup = supervisor(tmp_path)
    (sup.service.work / "RESULTS.md").write_text("Honest bounded findings with explicit limits.")
    request = sup.service.assess_report()
    calls = []

    def launch(directory, prompt, **kwargs):
        calls.append(directory)
        if len(calls) == 1:
            return 124
        reply(
            directory,
            dict(
                decision="accepted",
                summary="The scope is accurately disclosed.",
                issues=[],
                knowledge_assessments=[{"invalid": True}],
                goal_assessment={"answered": True, "invalid": "annotation"},
            ),
        )
        return 0

    monkeypatch.setattr(sup, "launch", launch)
    sup.process_report_requests()
    assert sup.service.report_assessment_status(request["id"])["status"] == "failed"
    repeated = sup.service.assess_report()
    assert repeated["id"] == request["id"] and repeated["status"] == "queued"
    sup.process_report_requests()
    final = sup.service.report_assessment_status(request["id"])
    assert final["status"] == "resolved" and len(calls) == 2
    assert final["assessment"]["decision"] == "accepted"
    assert final["assessment"]["goal_assessment"] is None
    assert len(final["previous_errors"]) == 1


def test_report_parser_keeps_actual_blockers_and_discards_annotation_gates():
    value = dict(
        decision="accepted",
        summary="结果如实。",
        issues=[],
        knowledge_assessments=[{"invalid": True}],
        goal_assessment={"invalid": True},
    )
    before = json.dumps(value)
    parsed = ReportAssessment.from_response(value)
    assert parsed.decision == "accepted" and parsed.goal_assessment is None
    assert json.dumps(value) == before
    with pytest.raises(ValueError):
        ReportAssessment.from_response(value | {"issues": ["Actual scientific error"]})


@pytest.mark.parametrize("kind", ["external", "virtual", "raw_external"])
def test_hdf5_checks_the_selected_dependency_and_never_uses_stale_preview(tmp_path, kind):
    h5py = pytest.importorskip("h5py")
    np = pytest.importorskip("numpy")
    s = service(tmp_path)
    row = receipt(s)
    workspace = s.root / "experiments" / row["id"] / "workspace"
    dependency = workspace / ("dependency.raw" if kind == "raw_external" else "dependency.h5")
    main = workspace / "main.bin"
    if kind != "raw_external":
        with h5py.File(dependency, "w") as f:
            f["data"] = [1.0]
    with h5py.File(main, "w", libver="latest") as f:
        f["good"] = [5.0]
        if kind == "external":
            f["linked"] = h5py.ExternalLink(dependency.name, "/data")
        elif kind == "virtual":
            layout = h5py.VirtualLayout(shape=(1,), dtype="f8")
            layout[:] = h5py.VirtualSource(str(dependency), "data", shape=(1,))
            f.create_virtual_dataset("linked", layout)
        else:
            dataset = f.create_dataset(
                "linked",
                shape=(1,),
                dtype="f8",
                external=[(str(dependency), 0, h5py.h5f.UNLIMITED)],
            )
            dataset[:] = [1.0]
    row["outputs"] = [main.name, dependency.name]
    row["artifacts"].update(
        {p.name: {"sha256": sha(p), "bytes": p.stat().st_size} for p in (main, dependency)}
    )
    put(s.root / "experiments" / (row["id"] + ".json"), row)
    metrics = {"linked": [main.name, "linked[0]"], "good": [main.name, "good[0]"]}
    assert s.compare([row["id"]], metrics)["rows"][0]["metrics"]["linked"]["value"] == 1.0
    assert json.loads(s.read_data(row["id"], main.name, "linked[0]")["content"]) == 1.0
    if kind == "raw_external":
        dependency.write_bytes(np.array([999.0], dtype="f8").tobytes())
    else:
        with h5py.File(dependency, "r+") as f:
            f["data"][0] = 999.0
    assert sha(main) == row["artifacts"][main.name]["sha256"]
    with pytest.raises(ValueError, match="dependency changed"):
        s.read_data(row["id"], main.name, "linked[0]")
    cells = s.compare([row["id"]], metrics)["rows"][0]["metrics"]
    assert cells["linked"]["status"] == "unavailable"
    assert cells["good"]["value"] == 5.0


def test_frozen_hdf5_never_follows_unbound_absolute_external_values(tmp_path):
    h5py = pytest.importorskip("h5py")
    dependency = tmp_path / "live.h5"
    main = tmp_path / "main.h5"
    with h5py.File(dependency, "w") as f:
        f["data"] = [1.0]
    with h5py.File(main, "w") as f:
        f["linked"] = h5py.ExternalLink(str(dependency), "/data")
        f["good"] = [5.0]
    ref = freeze_file(tmp_path, main)
    assert json.loads(read_asset(tmp_path, ref["sha256"], json_path="good[0]")["content"]) == 5.0
    with pytest.raises(ValueError, match="not bound"):
        read_asset(tmp_path, ref["sha256"], json_path="linked[0]")
    with h5py.File(dependency, "r+") as f:
        f["data"][0] = 999.0
    with pytest.raises(ValueError, match="not bound"):
        read_asset(tmp_path, ref["sha256"], json_path="linked[0]")


def test_hdf5_virtual_dataset_checks_nested_external_source(tmp_path):
    h5py = pytest.importorskip("h5py")
    live = tmp_path / "live.h5"
    source = tmp_path / "source.h5"
    virtual = tmp_path / "virtual.h5"
    with h5py.File(live, "w") as f:
        f["data"] = [1.0]
    with h5py.File(source, "w") as f:
        f["data"] = h5py.ExternalLink(str(live), "/data")
    with h5py.File(virtual, "w", libver="latest") as f:
        layout = h5py.VirtualLayout(shape=(1,), dtype="f8")
        layout[:] = h5py.VirtualSource(str(source), "data", shape=(1,))
        f.create_virtual_dataset("data", layout)
    options = dict(dependency_bindings=((str(source), sha(source)),))
    with pytest.raises(ValueError, match="not bound"):
        scientific_data.selected_data(virtual, "data[0]", **options)
    options["dependency_bindings"] += ((str(live), sha(live)),)
    assert scientific_data.selected_data(virtual, "data[0]", **options)[0] == 1.0
    with h5py.File(live, "r+") as f:
        f["data"][0] = 999.0
    with pytest.raises(ValueError, match="dependency changed"):
        scientific_data.selected_data(virtual, "data[0]", **options)


def test_hdf5_soft_alias_cannot_hide_external_link(tmp_path):
    h5py = pytest.importorskip("h5py")
    live = tmp_path / "live.h5"
    main = tmp_path / "main.h5"
    with h5py.File(live, "w") as f:
        f["data"] = [1.0]
    with h5py.File(main, "w") as f:
        f["group"] = h5py.ExternalLink(str(live), "/")
        f["alias"] = h5py.SoftLink("/group/data")
    ref = freeze_file(tmp_path, main)
    with pytest.raises(ValueError, match="not bound"):
        read_asset(tmp_path, ref["sha256"], json_path="alias[0]")


def test_hdf5_raw_external_verifies_the_file_actually_read_from_cwd(tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    np = pytest.importorskip("numpy")
    folder = tmp_path / "retained"
    folder.mkdir()
    raw = folder / "raw.bin"
    main = folder / "main.h5"
    monkeypatch.chdir(folder)
    with h5py.File(main, "w") as f:
        data = f.create_dataset(
            "data", shape=(1,), dtype="f8", external=[("raw.bin", 0, h5py.h5f.UNLIMITED)]
        )
        data[:] = [1.0]
    options = dict(dependency_bindings=((str(raw), sha(raw)),))
    assert scientific_data.selected_data(main, "data[0]", **options)[0] == 1.0
    monkeypatch.chdir(tmp_path)
    (tmp_path / "raw.bin").write_bytes(np.array([999.0], dtype="f8").tobytes())
    with pytest.raises(ValueError, match="not bound"):
        scientific_data.selected_data(main, "data[0]", **options)


def test_small_array_page_does_not_serialize_the_whole_selection(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    path = tmp_path / "values.npy"
    np.save(path, np.arange(200000, dtype=np.float64))
    calls = []
    original = scientific_data.safe_value

    def counted(value):
        calls.append(None)
        return original(value)

    monkeypatch.setattr(scientific_data, "safe_value", counted)
    page = scientific_data.data_page(path, max_bytes=64)
    assert page["bytes"] == 64 and page["next_offset"] == 64
    assert page["total_bytes"] is None
    assert len(calls) < 100
