"""Real postprocessing and ownership checks without provider or solver calls."""

import json
import subprocess

import numpy as np
import pytest

from conjecture_solver.artifact_groups import ArtifactGroups
from conjecture_solver.research_audit import write_report
from conjecture_solver.research_service import ResearchService, put, sha
from conjecture_solver.research_visualizations import render_experiment, sync_visualizations
from conjecture_solver.visualization_renderer import _hdf, _numpy, _table
from conjecture_solver.web.application import _artifact_index


def record(tmp_path, *, status="succeeded", identifier="exp_example", direction=None):
    service = ResearchService.create(tmp_path / "study", "A visualization fixture")
    workspace = service.root / "experiments" / identifier / "workspace"
    workspace.mkdir(parents=True)
    np.savez(workspace / "fields.npz", density=np.arange(48).reshape(6, 8))
    body = dict(
        id=identifier,
        created_at=1,
        status=status,
        stage="exploration",
        binding={"source": "solver.py", "inputs": {}},
        outputs=["fields.npz"],
        artifacts={
            "fields.npz": dict(
                sha256=sha(workspace / "fields.npz"),
                bytes=(workspace / "fields.npz").stat().st_size,
            )
        },
    )
    if direction:
        body["research_direction"] = direction
    put(service.root / "experiments" / (identifier + ".json"), body)
    return service, workspace, body


def test_numeric_run_gets_a_real_png_and_gallery_without_modifying_its_receipt(tmp_path):
    service, workspace, body = record(tmp_path, direction="density_response")
    receipt = service.root / "experiments" / (body["id"] + ".json")
    before = receipt.read_bytes(), (workspace / "fields.npz").read_bytes()
    result = sync_visualizations(service.root, timeout_seconds=25)
    assert result["figure_count"] == 1 and result["pending"] == 0
    manifest = json.loads((service.root / "visualizations/manifest.json").read_text())
    entry = manifest["entries"][0]
    figure = service.root / entry["figures"][0]["image"]
    assert figure.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert entry["research_group"]["direction"] == "density_response"
    assert "density_response" in (service.root / "VISUALIZATIONS.html").read_text()
    assert 'src="data:image/png;base64,' in (service.root / "VISUALIZATIONS.html").read_text()
    assert (receipt.read_bytes(), (workspace / "fields.npz").read_bytes()) == before
    mtime = figure.stat().st_mtime_ns
    sync_visualizations(service.root, timeout_seconds=25)
    assert figure.stat().st_mtime_ns == mtime


def test_mutated_source_withholds_cached_plot(tmp_path):
    service, workspace, _ = record(tmp_path)
    render_experiment(service.root, "exp_example")
    (workspace / "fields.npz").write_bytes(b"changed")
    result = sync_visualizations(service.root, timeout_seconds=25)
    assert result["figure_count"] == 0
    manifest = json.loads((service.root / "visualizations/manifest.json").read_text())
    assert "changed" in str(manifest["entries"][0]["issues"])
    assert "<img " not in (service.root / "VISUALIZATIONS.html").read_text()


def test_failed_partial_data_retains_its_actual_status(tmp_path):
    service, _, _ = record(tmp_path, status="failed")
    sync_visualizations(service.root, timeout_seconds=25)
    manifest = json.loads((service.root / "visualizations/manifest.json").read_text())
    assert manifest["entries"][0]["execution"] == "failed"
    assert manifest["entries"][0]["stage"] == "exploration"
    assert "failed" in (service.root / "VISUALIZATIONS.html").read_text()


def test_running_data_is_not_read_and_max_new_bounds_work(tmp_path):
    service, _, body = record(tmp_path, status="running")
    assert sync_visualizations(service.root)["figure_count"] == 0
    body["status"] = "succeeded"
    put(service.root / "experiments/exp_example.json", body)
    result = sync_visualizations(service.root, max_new=0)
    assert result["pending"] == 1 and result["figure_count"] == 0


def test_missing_resident_data_and_scalar_only_results_do_not_get_fake_graphs(tmp_path):
    service, workspace, body = record(tmp_path)
    (workspace / "fields.npz").unlink()
    body["artifacts"] = {}
    body["remote_artifacts"] = {"fields.npz": {"sha256": "0" * 64, "bytes": 100}}
    put(service.root / "experiments/exp_example.json", body)
    entry = render_experiment(service.root, "exp_example")
    assert not entry["figures"] and "Worker-resident" in entry["reason"]
    (workspace / "result.json").write_text('{"energy": 3, "passed": true}')
    body["artifacts"] = {"result.json": dict(sha256=sha(workspace / "result.json"), bytes=29)}
    put(service.root / "experiments/exp_example.json", body)
    assert not render_experiment(service.root, "exp_example")["figures"]


def test_escape_and_symlink_sources_are_rejected(tmp_path):
    service, workspace, body = record(tmp_path)
    outside = tmp_path / "outside.npy"
    np.save(outside, np.arange(10))
    (workspace / "escape.npy").symlink_to(outside)
    body["artifacts"] = {
        name: dict(sha256=sha(outside), bytes=outside.stat().st_size)
        for name in ["escape.npy", "../../../../outside.npy"]
    }
    put(service.root / "experiments/exp_example.json", body)
    entry = render_experiment(service.root, "exp_example")
    assert not entry["figures"] and len(entry["issues"]) == 2


def test_timeout_is_isolated_from_reporting(tmp_path, monkeypatch):
    service, _, _ = record(tmp_path)

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("renderer", 1)

    monkeypatch.setattr(subprocess, "run", timeout)
    result = sync_visualizations(service.root)
    assert result["figure_count"] == 0
    entry = json.loads((service.root / "visualizations/exp_example/manifest.json").read_text())
    assert entry["status"] == "error" and "TimeoutExpired" in entry["issues"][0]


def test_openpmd_coordinates_units_slice_and_external_data(tmp_path):
    h5py = pytest.importorskip("h5py")
    outside = tmp_path / "external.h5"
    with h5py.File(outside, "w") as file:
        file.create_dataset("secret", data=np.ones((8, 8)))
    path = tmp_path / "fields.h5"
    with h5py.File(path, "w") as file:
        iteration = file.create_group("data/12")
        iteration.attrs.update(time=2.0, timeUnitSI=1e-9)
        electric = file.create_group("data/12/fields/E")
        electric.attrs.update(
            axisLabels=[b"z", b"y", b"x"],
            gridSpacing=[2, 3, 4],
            gridGlobalOffset=[10, 20, 30],
            gridUnitSI=1e-3,
            unitDimension=[1, 1, -3, -1, 0, 0, 0],
        )
        dataset = electric.create_dataset("z", data=np.arange(96).reshape(4, 3, 8))
        dataset.attrs.update(position=[0.5, 0.5, 0.5], unitSI=2.0)
        file["external"] = h5py.ExternalLink(str(outside), "/secret")
    views = _hdf(path)
    assert len(views) == 1
    view = views[0]
    np.testing.assert_allclose(view["values"], np.arange(96).reshape(4, 3, 8)[:, 1, :] * 2)
    np.testing.assert_allclose(view["coordinates"][1], (30 + (np.arange(8) + 0.5) * 4) * 0.001)
    assert view["labels"] == ["z (m)", "x (m)"] and view["unit"] == "V/m"
    assert view["time"] == "t=2e-09 s" and "axis 1 slice index 1" in view["note"]


def test_numpy_object_arrays_are_not_deserialized_and_sampling_is_explicit(tmp_path):
    path = tmp_path / "data.npz"
    np.savez(path, object=np.array([{}], dtype=object), density=np.ones((600, 800)))
    views = _numpy(path)
    assert len(views) == 1 and max(views[0]["values"].shape) <= 256
    assert "stride" in views[0]["note"] and "index" in views[0]["labels"][0]


def test_warpx_reduced_diagnostic_uses_its_recorded_time_axis(tmp_path):
    path = tmp_path / "field_energy.txt"
    path.write_text(
        "# [0]step() [1]time(s) [2]energy(J)\n"
        + "\n".join(f"{i} {i * 0.1} {i**2}" for i in range(8))
    )
    view = _table(path)[0]
    assert view["key"] == "energy(J)" and view["labels"] == ["time(s)"]
    np.testing.assert_allclose(view["coordinates"][0], np.arange(8) * 0.1)


def test_parent_postprocessing_group_and_missing_direction(tmp_path):
    service, _, body = record(tmp_path, direction="boundary_control")
    child = dict(body, id="exp_analysis", research_direction=None, parent_experiment=body["id"])
    put(service.root / "experiments/exp_analysis.json", child)
    groups = ArtifactGroups(service.root)
    assert groups.experiment("exp_analysis")["direction"] == "boundary_control"
    assert groups.experiment("exp_missing")["kind"] == "unassigned"
    assert groups.artifact("VISUALIZATIONS.md")[0]["kind"] == "study"


def test_navigation_and_api_expose_plots_with_direction_ownership(tmp_path):
    service, workspace, body = record(tmp_path, direction="field_response")
    # Provide a real source binding for the ordinary study report machinery.
    (workspace / "solver.py").write_text("print(1)")
    body["binding"]["inputs"] = {"solver.py": sha(workspace / "solver.py")}
    put(service.root / "experiments/exp_example.json", body)
    report = write_report(service, {"status": "running"})
    assert report["visualizations"]["figure_count"] == 1
    assert "![exp_example]" in (service.root / "RESULTS_INDEX.md").read_text()
    artifacts = _artifact_index(service.root, raw_claims=[])
    preview = next(
        a for a in artifacts if a["path"].startswith("visualizations/") and a["preview"] == "image"
    )
    assert preview["experiment"] == "exp_example"
    assert preview["title"] == "fields.npz"
    assert preview["research_group"]["direction"] == "field_response"
    assert any(a["path"] == "VISUALIZATIONS.md" for a in artifacts)


def test_ownership_uses_subproblem_hierarchy_and_handles_parent_cycles(tmp_path):
    import sqlite3

    from conjecture_solver.scientific_state import digest, encode

    service, _, body = record(tmp_path, direction="field_response")
    state = dict(
        directions={"field_response": dict(question="Electric-field response", plan="note_field")},
        goal_search=dict(
            assignments={"field_response": "boundary"},
            decompositions=[
                dict(
                    subproblems=[
                        dict(id="mechanism", parent="root", question="Acceleration mechanism"),
                        dict(id="boundary", parent="mechanism", question="Boundary sensitivity"),
                    ]
                )
            ],
        ),
    )
    database = service.root / "scientific_harness/active.sqlite"
    database.parent.mkdir(exist_ok=True)
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE stores (family TEXT, revision INT, body TEXT, hash TEXT)")
        connection.execute(
            "INSERT INTO stores VALUES (?,1,?,?)",
            ("autonomous_exploration", encode(state), digest(state)),
        )
    groups = ArtifactGroups(service.root)
    assert [n["label"] for n in groups.experiment(body["id"])["path"]] == [
        "Acceleration mechanism",
        "Boundary sensitivity",
        "Electric-field response",
    ]
    child = dict(body, id="exp_cycle", research_direction=None, parent_experiment="exp_cycle")
    put(service.root / "experiments/exp_cycle.json", child)
    assert ArtifactGroups(service.root).experiment("exp_cycle")["kind"] == "unassigned"
