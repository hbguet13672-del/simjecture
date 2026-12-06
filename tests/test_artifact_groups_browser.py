"""Direction grouping and plot delivery on the real local monitor and workspace."""

import threading
from pathlib import Path

import numpy as np
import pytest

from conjecture_solver.research_service import ResearchService, put, sha
from conjecture_solver.research_visualizations import sync_visualizations
from conjecture_solver.web.application import SimjectureWebApplication
from conjecture_solver.web.server import create_server
from conjecture_solver.web.workspace import load


@pytest.mark.parametrize("width", [1440, 390])
def test_direction_groups_load_real_figures_and_survive_refresh(tmp_path, monkeypatch, width):
    playwright = pytest.importorskip("playwright.sync_api")
    app = SimjectureWebApplication(runs_root=tmp_path / "runs", scan_roots=(tmp_path,))
    monkeypatch.setattr(
        app.workspace, "default_agent", lambda: {"backend": "builtin", "model": "fixture"}
    )
    project = app.workspace.create({"name": "Grouped simulation figures"})
    directory = app.workspace.directory(project["id"])
    service = ResearchService.create(directory / "studies/001", "Field and orbit comparison")
    records = []
    for i, direction in enumerate(["field_response", "orbit_control"]):
        identifier = f"exp_{direction}"
        workspace = service.root / "experiments" / identifier / "workspace"
        workspace.mkdir(parents=True)
        np.savez(workspace / "fields.npz", density=np.arange(24).reshape(4, 6) + i)
        (workspace / "solver.py").write_text("print(1)")
        body = dict(
            id=identifier,
            created_at=i,
            status="succeeded",
            stage="exploration",
            research_direction=direction,
            outputs=["fields.npz"],
            binding=dict(source="solver.py", inputs={"solver.py": sha(workspace / "solver.py")}),
            artifacts={
                "fields.npz": dict(
                    sha256=sha(workspace / "fields.npz"),
                    bytes=(workspace / "fields.npz").stat().st_size,
                )
            },
        )
        put(service.root / "experiments" / (identifier + ".json"), body)
        records.append(body)
    sync_visualizations(service.root, timeout_seconds=25)
    put(service.root / "research_report.json", dict(status="running", experiments=records))
    token = app.registry.register(service.root)
    study = dict(
        campaign=token,
        campaign_id="fixture",
        question="Field and orbit comparison",
        path=str(service.root),
    )
    put(directory / "project.json", load(directory / "project.json") | {"studies": [study]})
    server = create_server(app, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    errors = []
    try:
        with playwright.sync_playwright() as runtime:
            if not Path(runtime.chromium.executable_path).is_file():
                pytest.skip("Playwright Chromium is not installed")
            browser = runtime.chromium.launch(headless=True)
            page = browser.new_page(viewport=dict(width=width, height=1000))
            page.on("pageerror", lambda error: errors.append(str(error)))
            base = f"http://127.0.0.1:{server.server_port}"
            page.goto(base + f"/monitor?campaign={token}")
            group = page.locator('#artifacts-panel [data-group="direction:field_response"]')
            playwright.expect(group.locator("summary")).to_contain_text("field_response")
            image = group.locator("img").first
            playwright.expect(image).to_be_visible()
            image.scroll_into_view_if_needed()
            page.wait_for_function(
                "image => image.complete && image.naturalWidth > 0", arg=image.element_handle()
            )
            page.wait_for_function("document.documentElement.scrollWidth <= window.innerWidth")
            group.locator("summary").click()
            page.evaluate("renderArtifacts()")
            assert not group.evaluate("element => element.open")
            page.goto(base + f"/workspace#project={project['id']}&study={token}&view=autonomous")
            files = page.locator(f'[data-key="files-{token}"]')
            playwright.expect(files).to_be_attached()
            files.locator(":scope > summary").click()
            playwright.expect(
                files.locator('[data-group="direction:field_response"]').first
            ).to_be_visible()
            playwright.expect(
                files.locator('[data-group="direction:orbit_control"]').first
            ).to_be_visible()
            assert not errors
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
