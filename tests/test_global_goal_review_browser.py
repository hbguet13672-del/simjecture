"""Real browser controls, saved launch settings and monitor state; no model calls."""

import threading

import pytest

from conjecture_solver.web.application import SimjectureWebApplication
from conjecture_solver.web.server import create_server
from tests.test_exploration_browser import site as site
from tests.test_exploration_browser import ui as ui
from tests.test_global_goal_review import sup as sup


def test_workspace_default_off_and_manual_toggle_reaches_launch_contract(site, ui):
    base, app, project, captured = site
    page, expect = ui
    page.goto(f"{base}/workspace#project={project}&view=autonomous")
    page.locator("#prepare-exploration").click()
    enabled = page.locator("#global-goal-review")
    expect(enabled).not_to_be_checked()
    enabled.check()
    expect(enabled).to_be_checked()
    page.evaluate("SimjectureI18n.setLanguage('zh-CN')")
    expect(page.locator("#global-goal-review-option")).to_contain_text("每小时")
    enabled.uncheck()
    for name, value in {
        "question": "Identify the original transport mechanism using the actual trajectory.",
        "criteria": "Measure the target trajectory and distinguish the physical explanations.",
        "constraints": "Respect the original geometry and existing resource budget.",
    }.items():
        page.locator("#brief-" + name).fill(value)
    with page.expect_response(lambda r: "/api/workspace/brief" in r.url) as saved:
        page.locator("#save-brief").click()
    assert saved.value.ok
    assert app.workspace.project(project)["brief"]["global_goal_review"] == {
        "enabled": False,
        "interval_seconds": 3600,
        "interventions_enabled": True,
        "require_full_read": False,
    }
    page.reload()
    expect(page.locator("#global-goal-review")).not_to_be_checked()
    with page.expect_response(lambda r: "/api/workspace/launch" in r.url):
        page.locator("#start-prepared-study").click()
    assert len(captured) == 1
    assert not captured[0].global_goal_review.enabled
    assert captured[0].global_goal_review.interval_seconds == 3600


@pytest.mark.parametrize("width,language", [(1440, "zh-CN"), (390, "en")])
def test_monitor_toggle_persists_and_reloads(sup, tmp_path, width, language):
    playwright = pytest.importorskip("playwright.sync_api")
    app = SimjectureWebApplication(
        initial_run=sup.root, runs_root=tmp_path / "workspace", scan_roots=(tmp_path,)
    )
    token = app.registry.register(sup.root)
    server = create_server(app, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    errors = []
    try:
        with playwright.sync_playwright() as runtime:
            browser = runtime.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": width, "height": 1000})
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(
                f"http://127.0.0.1:{server.server_port}/monitor?campaign={token}&lang={language}"
            )
            region = page.locator("[data-global-goal-review]")
            playwright.expect(region).to_be_visible()
            enabled = region.get_by_role("checkbox")
            playwright.expect(enabled).to_be_checked()
            with page.expect_response(
                lambda r: "/api/workspace/study-global-review" in r.url
            ) as saved:
                enabled.uncheck()
            assert saved.value.ok
            assert not sup.service.global_review_status()["enabled"]
            page.reload()
            playwright.expect(
                page.locator("[data-global-goal-review]").get_by_role("checkbox")
            ).not_to_be_checked()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            output = tmp_path / "screenshots"
            output.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(output / f"monitor-{width}-{language}.png"), full_page=True)
            browser.close()
        assert not errors
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
