"""Version switching freezes a real engine, independent of saved enhancement options."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from conjecture_solver.research_service import ResearchService
from conjecture_solver.study_launch import NativeStudyRequest, materialize_native, resume_native
from conjecture_solver.web.application import SimjectureWebApplication
from conjecture_solver.workflow_versions import ORIGINAL_REVISION, original_source


def test_workspace_defaults_and_custom_settings_survive_switch(tmp_path):
    app = SimjectureWebApplication(runs_root=tmp_path)
    workspace = app.workspace
    assert workspace.research_version() == "enhanced"
    assert workspace.default_completion_policy() == "answer"
    selected = workspace.save_research_version({"research_version": "enhanced"})
    assert selected["default_completion_policy"] == "explore"
    assert selected["scientific_taste"]["mode"] == "active"
    assert selected["scientific_taste"]["local_advisor"] == "active"
    assert all(v == "active" for v in selected["scientific_taste"]["extensions"].values())
    config = workspace.save_scientific_taste(
        {
            "scientific_taste": {
                "mode": "shadow",
                "local_advisor": "off",
                "extensions": {"oed": "shadow"},
            }
        }
    )["scientific_taste"]
    workspace.save_research_version({"research_version": "original"})
    original = workspace.research_launch_options(
        {"scientific_taste": {"mode": "active"}}, "explore"
    )
    assert original == dict(
        workflow_version="original", completion_policy="answer", scientific_taste=None
    )
    assert workspace.scientific_taste_default() == config
    enhanced = workspace.save_research_version({"research_version": "enhanced"})
    assert enhanced["scientific_taste"] == config
    assert not app.workspaces.create({"id": "other", "name": "Other"}).get("error")
    assert app.workspaces.open("other").default_completion_policy() == "answer"
    for payload in ({}, {"research_version": "wrong"}, {"research_version": []}):
        with pytest.raises(ValueError):
            workspace.save_research_version(payload)


def test_monitor_and_workspace_launch_freeze_selected_version(tmp_path, monkeypatch):
    from conjecture_solver import execution, mvp_launch
    from conjecture_solver.web import application as web

    app = SimjectureWebApplication(runs_root=tmp_path)
    ws = app.workspace
    monkeypatch.setattr(
        ws,
        "project_connection",
        lambda _: dict(
            backend="codex",
            model="worker-model",
            judge_model="review-model",
        ),
    )
    monkeypatch.setattr(execution, "require_execution_backend", lambda _: {"available": True})
    monkeypatch.setattr(
        mvp_launch, "start_managed_campaign", lambda _: SimpleNamespace(close=lambda: None)
    )
    ws.save_research_version({"research_version": "original"})
    project = ws.create({"name": "Mechanism discrimination"})["id"]
    ws.save_brief(
        project,
        dict(
            question="Measure competing predictions.",
            success_criteria="Measure a period.",
            constraints="Local smoke.",
            hours=0.1,
            completion_policy="explore",
        ),
    )
    payload = dict(
        request_key="one", capability_directory="", execution_backend="process-cooperative"
    )
    # Use the interpreter as an inert executable only while preparing the contract.
    monkeypatch.setattr(
        ws, "project_connection", lambda _: dict(backend="codex", model="worker-model")
    )
    monkeypatch.setattr(
        "conjecture_solver.study_launch.materialize_native", lambda request: capture(request)
    )
    calls = []

    def capture(request):
        calls.append(request)
        raise ValueError("captured")

    with pytest.raises(ValueError, match="captured"):
        ws.launch(project, payload, app)
    assert calls[-1].workflow_version == "original" and calls[-1].completion_policy == "answer"
    assert ws.project(project)["brief"]["completion_policy"] == "explore"
    monkeypatch.setattr(web, "materialize_operator_input", capture)
    with pytest.raises(web.WebApplicationError, match="captured"):
        app.create_campaign({"hypothesis": "Measure a period.", "completion_policy": "explore"})
    assert calls[-1].workflow_version == "original" and calls[-1].scientific_taste is None
    ws.save_research_version({"research_version": "enhanced"})
    with pytest.raises(ValueError, match="captured"):
        ws.launch(project, payload, app)
    assert calls[-1].workflow_version == "enhanced" and calls[-1].completion_policy == "explore"
    executable = tmp_path / "codex"
    executable.write_text("#!/bin/sh\nexit 1\n")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setattr("conjecture_solver.study_launch.materialize_native", materialize_native)
    ws.save_research_version({"research_version": "original"})
    launched = ws.launch(project, payload, app)
    assert ws.project(project)["brief"]["completion_policy"] == "answer"
    frozen = json.loads((Path(launched["path"]) / "project-brief.json").read_text())
    assert frozen["completion_policy"] == "answer"
    assert resume_native(launched["path"]).request.workflow_version == "original"


def test_version_endpoint_is_scoped_authenticated_and_readonly(tmp_path):
    import threading

    from conjecture_solver.web.server import create_server

    app = SimjectureWebApplication(runs_root=tmp_path)
    app.workspaces.create({"id": "lab", "name": "Lab"})
    server = create_server(app, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with httpx.Client(
            base_url=f"http://127.0.0.1:{server.server_port}", trust_env=False
        ) as client:
            boot = client.get("/api/workspace/bootstrap").json()
            path = "/api/workspace/research-version-settings?workspace=lab"
            headers = {"X-Simjecture-Token": boot["control_token"]}
            payload = {"research_version": "original"}
            assert client.post(path, json=payload).status_code == 403
            assert client.post(path, json=payload, headers=headers).status_code == 200
            assert (
                client.get("/api/bootstrap?workspace=lab").json()["research_version"] == "original"
            )
            assert client.get("/api/bootstrap").json()["research_version"] == "enhanced"
            app.allow_mutations = False
            assert (
                client.post(
                    path, json={"research_version": "enhanced"}, headers=headers
                ).status_code
                == 403
            )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_original_engine_and_resume_run_pinned_source(tmp_path):
    executable = tmp_path / "inert-codex"
    marker = tmp_path / "worker-source.json"
    executable.write_text(
        f"#!{sys.executable}\nimport json,os,conjecture_solver\n"
        f"open({str(marker)!r},'w').write(json.dumps(dict(source=conjecture_solver.__file__,path=os.environ.get('PYTHONPATH'))))\n"
        "raise SystemExit(1)\n"
    )
    executable.chmod(0o755)
    request = NativeStudyRequest(
        workflow_version="original",
        hypothesis="Measure a period.",
        campaign_id="baseline",
        output_directory=str(tmp_path / "study"),
        backend="codex",
        model="worker-model",
        agent_executable=str(executable),
        execution_backend="process-cooperative",
        capability_directory="none",
        completion_policy="answer",
        max_wall_seconds=600,
    )
    plan = materialize_native(request)
    root = Path(plan.output_directory)
    record = json.loads((root / "study-launch.json").read_text())
    assert record["workflow_revision"] == ORIGINAL_REVISION
    assert "scientific_taste" not in ResearchService(root).manifest
    assert resume_native(root).argv == plan.argv
    process = subprocess.Popen(
        plan.argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True
    )
    try:
        deadline = time.monotonic() + 15
        while not marker.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert marker.exists(), "Original supervisor did not reach its inert worker"
        invoked = json.loads(marker.read_text())
        assert invoked["source"] == str(original_source() / "src/conjecture_solver/__init__.py")
        assert invoked["path"] == str(original_source() / "src")
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=10)
    with pytest.raises(ValueError, match="differs"):
        materialize_native(request.model_copy(update={"workflow_version": "enhanced"}), resume=True)


def test_original_rejects_enhanced_contract(tmp_path):
    request = NativeStudyRequest(
        workflow_version="original",
        hypothesis="Measure a period.",
        campaign_id="baseline",
        output_directory=str(tmp_path / "study"),
        completion_policy="explore",
    )
    with pytest.raises(ValueError, match="supports answer or repair"):
        materialize_native(request)


def test_pinned_engine_ignores_package_in_current_directory(tmp_path):
    from conjecture_solver import workflow_versions

    conflict = tmp_path / "conjecture_solver"
    conflict.mkdir()
    (conflict / "__init__.py").write_text("raise RuntimeError('Wrong research engine')")
    result = subprocess.run(
        [
            sys.executable,
            workflow_versions.__file__,
            "run",
            "-m",
            "conjecture_solver.study",
            "--help",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "--completion-policy {answer,repair}" in result.stdout
    assert "--scientific-taste-config" not in result.stdout
