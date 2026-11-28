"""Exercise persisted Harness defaults through local HTTP, both entry points and continuation."""

import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from conjecture_solver.research_service import ResearchService
from conjecture_solver.research_taste import TasteConfig
from conjecture_solver.study_launch import resume_native
from conjecture_solver.web.application import SimjectureWebApplication
from conjecture_solver.web.server import create_server
from conjecture_solver.web.workspace import Workspace


def test_workspace_scientific_preferences_api_roundtrip_isolated_and_atomic(tmp_path):
    app = SimjectureWebApplication(runs_root=tmp_path)
    app.workspaces.create({"id": "lab", "name": "Lab"})
    server = create_server(app, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        with httpx.Client(base_url=url, timeout=5, trust_env=False) as client:
            default = TasteConfig().model_dump(mode="json")
            first = client.get("/api/workspace/bootstrap").json()
            assert first["settings"]["scientific_taste"] == default
            headers = {"X-Simjecture-Token": first["control_token"], "Origin": url}
            path = "/api/workspace/scientific-taste-settings?workspace=lab"
            chosen = dict(
                extensions={"progress": "active", "repair": "shadow"},
                legacy_modes={"search": "shadow", "ledger": "active"},
                tie_tolerance=0.05,
            )
            payload = {"scientific_taste": chosen}
            assert client.post(path, json=payload).status_code == 403
            saved = client.post(path, headers=headers, json=payload)
            assert saved.status_code == 200, saved.text
            normalized = TasteConfig.model_validate(chosen).model_dump(mode="json")
            assert saved.json() == {"scientific_taste": normalized}
            assert (
                client.post(
                    path,
                    headers=headers,
                    json={"scientific_taste": {"extensions": {"bad": "active"}}},
                ).status_code
                == 400
            )
            assert (
                client.post(path, headers=headers, json={"scientific_taste": None}).status_code
                == 400
            )
            assert (
                client.get("/api/workspace/bootstrap", params={"workspace": "lab"}).json()[
                    "settings"
                ]["scientific_taste"]
                == normalized
            )
            assert (
                client.get("/api/workspace/bootstrap").json()["settings"]["scientific_taste"]
                == default
            )
        recreated = Workspace(app.workspaces.open("lab").root)
        assert recreated.scientific_taste_default() == normalized
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_new_continuation_retry_and_resume_use_correct_settings(tmp_path, monkeypatch):
    from conjecture_solver import execution, mvp_launch

    pytest.importorskip("smolagents")
    app = SimjectureWebApplication(runs_root=tmp_path)
    ws = app.workspace
    monkeypatch.setattr(
        ws,
        "project_connection",
        lambda project: dict(
            backend="builtin", model="fixture", base_url="http://127.0.0.1:1/v1", api_key="fixture"
        ),
    )
    monkeypatch.setattr(execution, "require_execution_backend", lambda _: {"available": True})
    monkeypatch.setattr(
        mvp_launch, "start_managed_campaign", lambda _: SimpleNamespace(close=lambda: None)
    )
    first = {"extensions": {"progress": "active"}}
    second = {"extensions": {"stagnation": "shadow"}}
    ws.save_scientific_taste({"scientific_taste": first})
    conversation = ws.create({"name": "Check damping"})
    pid = conversation["id"]
    ws.save_brief(
        pid,
        dict(
            question="Measure numerical damping.",
            success_criteria="Check convergence.",
            constraints="Keep the forcing fixed.",
            hours=0.05,
            completion_policy="answer",
        ),
    )
    payload = dict(
        request_key="first", execution_backend="process-cooperative", capability_directory=""
    )
    parent = ws.launch(pid, payload, app)
    root = Path(parent["path"])
    frozen = (root / "research.json").read_bytes()
    assert ResearchService(root).frozen_taste_config().extensions == first["extensions"]
    ws.save_scientific_taste({"scientific_taste": second})
    assert ws.launch(pid, payload, app) == parent
    assert resume_native(root).request.scientific_taste.extensions == first["extensions"]
    assert (root / "research.json").read_bytes() == frozen
    result = ws.prepare_continuation(
        {"campaign": parent["campaign"], "guidance": "Check a second amplitude.", "hours": 0.05},
        app,
    )
    assert result["project"] == pid
    child = ws.launch(pid, {**payload, "request_key": "second"}, app)
    assert Path(child["path"]) != root
    assert (
        ResearchService(Path(child["path"])).frozen_taste_config().extensions
        == second["extensions"]
    )
    assert (root / "research.json").read_bytes() == frozen


def test_monitor_launch_uses_defaults_and_honors_old_explicit_input(tmp_path, monkeypatch):
    from conjecture_solver.web import application as web

    app = SimjectureWebApplication(runs_root=tmp_path)
    calls = []

    def materialize(request):
        calls.append(request)
        output = Path(request.output_directory)
        output.mkdir(parents=True)
        return SimpleNamespace(output_directory=str(output))

    monkeypatch.setattr(web, "materialize_operator_input", materialize)
    monkeypatch.setattr(
        web,
        "start_managed_campaign",
        lambda _: SimpleNamespace(identity=SimpleNamespace(pid=1234), close=lambda: None),
    )
    request = {"hypothesis": "Measure finite-size convergence.", "campaign_id": "before-defaults"}
    app.create_campaign(request)
    assert calls[-1].scientific_taste is None
    app.workspace.save_scientific_taste({"scientific_taste": {"extensions": {"context": "active"}}})
    app.create_campaign({**request, "campaign_id": "after-defaults"})
    assert calls[-1].scientific_taste.extensions == {"context": "active"}
    app.create_campaign(
        {**request, "campaign_id": "old-client", "scientific_taste": {"mode": "off"}}
    )
    assert calls[-1].scientific_taste == TasteConfig()
