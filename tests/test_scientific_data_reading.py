"""Scientific material remains readable independently of packaging and wording."""

import gzip
import json
import sqlite3
import time
import zipfile

import pytest

from conjecture_solver.evidence_paths import evidence_value
from conjecture_solver.research_audit import review_documents, strict_json
from conjecture_solver.research_service import Lab, put, sha
from conjecture_solver.review_assets import freeze_file, read_asset
from conjecture_solver.review_evidence import fetch_evidence
from conjecture_solver.review_reading import build_inventory
from conjecture_solver.scientific_contracts import raw_inputs, register_inputs
from conjecture_solver.scientific_data import selected_data
from conjecture_solver.scientific_ideas import (
    Calibrate,
    CalibrationNeedsModel,
    _oed,
    calibrated_design,
    validate_calibration,
)
from conjecture_solver.scientific_workflow import ScientificWorkflow
from tests.test_research_notebook import receipt, service
from tests.test_workspace_protocol import api as api
from tests.test_workspace_protocol import response


def replace_output(s, r, name, data):
    workspace = s.root / "experiments" / r["id"] / "workspace"
    path = workspace / name
    path.write_bytes(data)
    r["outputs"] = [name]
    r["artifacts"] = {name: dict(sha256=sha(path), bytes=len(data))}
    put(s.root / "experiments" / (r["id"] + ".json"), r)
    return path


@pytest.mark.parametrize("name", ["result.json", "RESULT.JSON", "same.dat", "no_suffix"])
@pytest.mark.parametrize("padding", [0, 300000])
def test_receipt_comparison_is_independent_of_suffix_and_size(tmp_path, name, padding):
    s = service(tmp_path)
    r = receipt(s)
    replace_output(s, r, name, json.dumps({"temperature": 20, "padding": "x" * padding}).encode())
    metrics = {"温度 (eV) " + str(i): [name, "temperature"] for i in range(25)}
    cells = s.compare([r["id"]], metrics)["rows"][0]["metrics"]
    assert len(cells) == 25 and all(c["value"] == 20 for c in cells.values())
    assert (
        fetch_evidence(s, [dict(experiment=r["id"], output=name, path="temperature")])[0]["value"]
        == 20
    )
    assert not s.status()["completed"]


def test_literal_unicode_and_pointer_selectors_never_execute_expressions():
    data = {
        "温度_eV": 20,
        "temperature (eV)": 21,
        "a.b": 22,
        "a": {"b": [23]},
        "a/b": {"~key": 24},
        "": 25,
    }
    for selector, expected in [
        ("温度_eV", 20),
        ('["temperature (eV)"]', 21),
        ('$["a.b"]', 22),
        ("$.a.b[0]", 23),
        ("/a~1b/~0key", 24),
        ("/", 25),
    ]:
        assert evidence_value(data, selector) == expected
    assert evidence_value(data, "$") == data
    with pytest.raises((ValueError, KeyError)):
        evidence_value(data, 'a[__import__("os").system("exit")]')


def test_nonfinite_and_duplicate_values_do_not_block_unrelated_measurements(tmp_path):
    s = service(tmp_path)
    r = receipt(s)
    replace_output(s, r, "data.dat", b'{"good":20,"fit":NaN,"missing":null,"dup":2,"dup":3}')
    cells = s.compare(
        [r["id"]], {key: ["data.dat", key] for key in ("good", "fit", "missing", "dup")}
    )["rows"][0]["metrics"]
    assert cells["good"]["value"] == 20
    assert cells["fit"]["value"] == {"nonfinite": "nan"}
    assert cells["missing"]["status"] == "null" and cells["missing"]["value"] is None
    assert "Ambiguous duplicate" in cells["dup"]["reason"]
    full = s.read_data(r["id"], "data.dat")
    assert json.loads(full["content"])["dup"] == {"duplicate_key_values": [2, 3]}
    with pytest.raises(ValueError, match="Non-finite"):
        strict_json('{"protocol":NaN}')


@pytest.mark.parametrize("codec", ["utf-8-sig", "utf-16", "gb18030"])
def test_non_utf8_tables_are_measurements_and_review_material(tmp_path, codec):
    s = service(tmp_path)
    r = receipt(s)
    file = replace_output(s, r, "测量.DAT", "时间\t温度 (eV)\n0\t20\n1\t21\n".encode(codec))
    cell = s.compare([r["id"]], {"temperature": ["测量.DAT", '["温度 (eV)"][1]']})["rows"][0][
        "metrics"
    ]["temperature"]
    assert cell["value"] == 21
    docs, _, _ = review_documents(file.parent, r, review_root=s.root)
    assert "测量.DAT" in docs
    ref = freeze_file(s.root, file)
    page = read_asset(s.root, ref["sha256"], json_path='["温度 (eV)"][0]')
    assert json.loads(page["content"]) == 20


def test_structured_or_long_values_page_without_rewrapping_or_false_null(tmp_path):
    s = service(tmp_path)
    r = receipt(s, payload={"samples": list(range(10000)), "description": "原文" * 2000})
    metrics = s.compare(
        [r["id"]],
        {"samples": ["result.json", "samples"], "description": ["result.json", "description"]},
    )["rows"][0]["metrics"]
    assert metrics["samples"]["status"] == "available"
    assert metrics["samples"]["value_reference"]["reader"] == "lab.read_data"
    assert metrics["description"]["value"] == "原文" * 2000
    offset, chunks = 0, []
    while offset is not None:
        page = Lab(s.root).read_data(
            r["id"], "result.json", "samples", offset=offset, max_bytes=500
        )
        chunks.append(page["content"])
        offset = page["next_offset"]
    assert json.loads("".join(chunks)) == list(range(10000))


@pytest.mark.parametrize("kind", ["npy", "npz", "hdf5", "sqlite", "raw"])
def test_binary_data_is_readable_by_content_in_ordinary_review(tmp_path, kind):
    np = pytest.importorskip("numpy")
    file = tmp_path / "arbitrary_extension.dat"
    options, selector = {}, "[1]"
    if kind == "npy":
        with file.open("wb") as stream:
            np.save(stream, np.array([10, 20, 30]))
    elif kind == "npz":
        with file.open("wb") as stream:
            np.savez(stream, 温度=np.array([10, 20, 30]))
        selector = "温度[1]"
    elif kind == "hdf5":
        h5py = pytest.importorskip("h5py")
        with h5py.File(file, "w") as data:
            data["temperature"] = [10, 20, 30]
        selector = "temperature[1]"
    elif kind == "sqlite":
        with sqlite3.connect(file) as data:
            data.execute("CREATE TABLE observations (temperature real)")
            data.executemany("INSERT INTO observations VALUES (?)", [(10,), (20,), (30,)])
        selector = "observations[1].temperature"
    else:
        file.write_bytes(np.array([10, 20, 30], dtype="<f8").tobytes())
        options = dict(format="raw", dtype="<f8", shape=[3])
    ref = freeze_file(tmp_path, file)
    page = read_asset(tmp_path, ref["sha256"], json_path=selector, **options)
    assert json.loads(page["content"]) == 20
    assert page["sha256"] == ref["sha256"]


def test_pdf_and_image_are_available_without_full_read_mode(tmp_path):
    from PIL import Image
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    pdf = tmp_path / "document.unknown"
    writer.write(pdf)
    ref = freeze_file(tmp_path, pdf)
    assert read_asset(tmp_path, ref["sha256"])["decoding"]["format"] == "pdf_text"
    rendered = read_asset(tmp_path, ref["sha256"], format="pdf_image")
    assert rendered["view"] == "image"
    assert (tmp_path / rendered["image_reference"]["path"]).is_file()
    picture = tmp_path / "image.unknown"
    Image.new("RGB", (10, 10)).save(picture, format="PNG")
    ref = freeze_file(tmp_path, picture)
    assert read_asset(tmp_path, ref["sha256"])["view"] == "image"


def test_provenance_still_rejects_changed_data(tmp_path):
    s = service(tmp_path)
    r = receipt(s, payload={"temperature": -20})
    assert (
        s.compare([r["id"]], {"value": ["result.json", "temperature"]})["rows"][0]["metrics"][
            "value"
        ]["value"]
        == -20
    )  # Physical plausibility belongs to scientific review.
    file = s.root / "experiments" / r["id"] / "workspace/result.json"
    file.write_text('{"temperature":20}')
    with pytest.raises(ValueError, match="changed"):
        s.read_data(r["id"], "result.json", "temperature")


def test_extraction_never_equates_exact_quote_with_correct_science(tmp_path):
    s = service(tmp_path)
    (s.work / "paper.dat").write_bytes("测得温度为20 eV。".encode("gb18030"))
    base = dict(kind="observation", quantity="temperature", unit="eV", source="paper.dat")
    store = {}
    register_inputs(
        s,
        store,
        [
            dict(base, id="paraphrase", value=20, quote="Temperature was 20 eV"),
            dict(base, id="wrong_value", value=2000, quote="测得温度为20 eV。"),
        ],
    )
    rows = {r["id"]: r for r in raw_inputs(s, store)[0]}
    assert rows["paraphrase"]["quote_literal_match"] is False
    assert rows["wrong_value"]["quote_literal_match"] is True
    assert all(r["semantic_status"] == "unreviewed_model_extraction" for r in rows.values())
    assert all("20 eV" in r["source_excerpt"] for r in rows.values())


def calibration_fixture(tmp_path, monkeypatch, *, samples=True):
    s = service(tmp_path)
    r = receipt(s, payload={"a": [1, 2, 3] if samples else 1, "b": [10, 11, 12] if samples else 10})
    monkeypatch.setattr(s, "_taste_load", lambda: {"searches": {"search": {"target": "root"}}})
    monkeypatch.setattr(s, "_taste_target", lambda *a: {})
    monkeypatch.setattr(s, "_taste_evidence", lambda *a, **kw: None)
    monkeypatch.setattr(s, "_taste_reference", lambda kind, eid: s._read(kind, eid))

    def law(key):
        return dict(
            experiments=[r["id"]],
            metric_path=["result.json", key],
            conditions="Same controlled setting",
            independence="Independent seed samples",
        )

    request = Calibrate.model_validate(
        dict(
            search="search",
            designs=[
                dict(
                    candidate=name,
                    metric="temperature",
                    metric_path=["result.json", "a"],
                    laws={"one": law("a"), "two": law("b")},
                )
                for name in ("candidate_a", "candidate_b")
            ],
            prior={"one": 0.5, "two": 0.5},
            prior_source="Analytic symmetric prior",
            model_space="Two controlled mechanisms",
            budget=100,
        )
    )
    return s, r, request


def test_oed_vectors_and_shared_receipts_survive_metadata_changes(tmp_path, monkeypatch):
    s, r, request = calibration_fixture(tmp_path, monkeypatch)
    rank, bindings = calibrated_design(s, request)
    assert rank.designs[0].laws["one"].gaussian_mixture[0].mean == 2
    r["display_label"] = "Renamed chart"
    put(s.root / "experiments" / (r["id"] + ".json"), r)
    design = dict(calibration_receipts=bindings, target="root")
    validate_calibration(s, design)
    r["binding"]["inputs"]["calc.py"] = "0" * 64
    put(s.root / "experiments" / (r["id"] + ".json"), r)
    with pytest.raises(ValueError, match="receipt changed"):
        validate_calibration(s, design)


def test_oed_single_value_uses_documented_noise_and_never_fabricates_it(tmp_path, monkeypatch):
    s, _, request = calibration_fixture(tmp_path, monkeypatch, samples=False)
    with pytest.raises(CalibrationNeedsModel, match="unknown noise"):
        calibrated_design(s, request)
    for design in request.designs:
        for law in design.laws.values():
            law.noise = 0.2
            law.noise_source = "Independent instrument uncertainty estimate"
    rank, _ = calibrated_design(s, request)
    assert rank.designs[0].laws["one"].gaussian_mixture[0].sd == 0.2


def test_hdf5_whole_dataset_and_raw_object_pointer_refusal(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "science.data"
    with h5py.File(path, "w") as data:
        data["samples"] = [1, 2, 3]
    assert selected_data(path, "samples")[0] == [1, 2, 3]
    with pytest.raises(ValueError, match="object pointers"):
        selected_data(path, format="raw", dtype="object")


@pytest.mark.parametrize("kind", ["gzip", "zip", "yaml"])
def test_compressed_material_and_explicit_yaml_keep_original_identity(tmp_path, kind):
    path = tmp_path / "data.material"
    options = {}
    if kind == "gzip":
        path.write_bytes(gzip.compress(b'{"temperature":20}'))
    elif kind == "zip":
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("nested/data.json", '{"temperature":20}')
        options["member"] = "nested/data.json"
    else:
        path.write_text("temperature: 20\nambiguous: 1\nambiguous: 2\n")
        options["format"] = "yaml"
        assert selected_data(path, **options)[0]["ambiguous"] == {"duplicate_key_values": [1, 2]}
    ref = freeze_file(tmp_path, path)
    page = read_asset(tmp_path, ref["sha256"], json_path="temperature", **options)
    assert json.loads(page["content"]) == 20
    assert page["sha256"] == sha(path)


def test_insufficient_oed_uncertainty_is_a_model_request_not_a_research_rejection(
    tmp_path, monkeypatch
):
    s, _, request = calibration_fixture(tmp_path, monkeypatch, samples=False)
    store = {}
    result = _oed("calibrate", request, store, s)
    assert result["status"] == "needs_predictive_model"
    assert not store.get("bayesian_designs")


@pytest.mark.parametrize("kind", ["npy", "npz", "gb18030", "hdf5"])
def test_opt_in_full_reader_also_decodes_by_content(tmp_path, kind):
    np = pytest.importorskip("numpy")
    s = service(tmp_path)
    path = s.work / "observations.material"
    if kind == "gb18030":
        path.write_bytes("温度为20 eV。".encode("gb18030"))
    elif kind == "hdf5":
        h5py = pytest.importorskip("h5py")
        with h5py.File(path, "w") as data:
            data["temperature"] = [10, 20]
    else:
        with path.open("wb") as stream:
            if kind == "npy":
                np.save(stream, np.array([10, 20]))
            else:
                np.savez(stream, temperature=np.array([10, 20]))
    invocation = s.root / "review-read"
    invocation.mkdir()
    inventory = build_inventory(s.root, invocation, dict(root=s), {})
    entry = next(
        e for e in inventory["entries"] if "root:research/observations.material" in e["aliases"]
    )
    assert entry["mode"] == "text"
    assert entry["original"]["sha256"] == sha(path)


def test_native_reviewer_receives_image_without_full_read_gate(tmp_path, api):
    from PIL import Image

    from conjecture_solver import workspace_agent as wa

    base_url, requests, responses = api
    root = tmp_path / "review"
    root.mkdir()
    picture = root / "figure.png"
    Image.new("RGB", (10, 10), "white").save(picture)
    ref = freeze_file(root, picture)
    responses.extend(
        [
            response(("image", "read_review_asset", dict(sha256=ref["sha256"]))),
            response(text='{"decision":"continue"}'),
        ]
    )
    wa.run_agent(
        "Inspect the source",
        root / "invocation",
        dict(model="local", base_url=base_url),
        judge=True,
        review_root=root,
        wall_seconds=30,
    )
    assert len(requests) == 2
    assert any(
        item.get("type") == "image_url"
        for msg in requests[1]["messages"]
        if isinstance(msg.get("content"), list)
        for item in msg["content"]
    )


def test_repair_equivalence_is_a_model_judgment_not_a_wording_gate(tmp_path):
    s = service(tmp_path)
    calls = []

    def ask(task, schema, data):
        calls.append(data)
        return dict(
            preserved=data["proposed"]["proposition"] != "A different physical question",
            rationale="Compared physical question, observable and controls",
        )

    flow = ScientificWorkflow(s, ask, time.time() + 60)
    node = dict(
        question="Does pressure shift the shock?",
        mechanism="pressure balance",
        observable="shock location",
        controls=["Fixed inflow"],
    )
    core = dict(
        proposition="压力是否改变激波位置？",
        mechanism="压力平衡",
        observable="激波位置",
        invariant_controls=["入口条件相同"],
    )
    flow._check_core_equivalence(core, node)
    assert len(calls) == 1
    with pytest.raises(ValueError, match="scientific core"):
        flow._check_core_equivalence(dict(core, proposition="A different physical question"), node)
