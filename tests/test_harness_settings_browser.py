"""Real-browser checks of persisted scientific settings at the two local study entry points."""

import json
import os
import socket
import threading
import time
from pathlib import Path

import pytest

from conjecture_solver.web.application import SimjectureWebApplication
from conjecture_solver.web.server import create_server

SETTINGS_API = "/api/workspace/scientific-taste-settings"
VERSION_API = "/api/workspace/research-version-settings"


@pytest.fixture
def settings_site(tmp_path, monkeypatch):
    # Register an inert CLI in the picker. The launch capture stops before execution.
    cli = tmp_path / "codex"
    cli.write_text("#!/bin/sh\nexit 42\n")
    cli.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ.get("PATH", ""))
    app = SimjectureWebApplication(runs_root=tmp_path / "runs", scan_roots=(tmp_path,))
    project = app.workspace.create(
        {"name": "Timing fixture", "agent": {"backend": "codex", "model": "gpt-6.2-astra"}}
    )
    app.workspace.save_brief(
        project["id"],
        {
            "question": "What is the period at a fixed pendulum length?",
            "success_criteria": "Compare the measured and analytic period.",
            "constraints": "A local interface test with no provider calls.",
            "hours": 1,
            "completion_policy": "answer",
        },
    )
    captured = []

    def capture(request, **kwargs):
        # Stop at the real NativeStudyRequest after normal web routing, settings lookup
        # and schema validation. Never create a supervisor or execute a model.
        captured.append(request)
        raise ValueError("Browser fixture captured the frozen native launch contract")

    monkeypatch.setattr("conjecture_solver.study_launch.materialize_native", capture)
    monkeypatch.setattr("conjecture_solver.web.application.materialize_operator_input", capture)
    server = create_server(app, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", project["id"], captured
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def settings_browser():
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as runtime:
        browser = runtime.chromium.launch(headless=True)
        try:
            yield browser, playwright.expect
        finally:
            browser.close()


def test_version_switch_persists_and_restores_exploration_draft(settings_site, settings_browser):
    base, project, _ = settings_site
    browser, expect = settings_browser
    page = browser.new_page()
    bootstrap = page.request.get(base + "/api/workspace/bootstrap").json()
    draft_url = f"{base}/api/workspace/project?id={project}"
    draft = page.request.get(draft_url).json()["brief"]
    assert page.request.post(
        base + "/api/workspace/brief",
        headers={"X-Simjecture-Token": bootstrap["control_token"]},
        data={**draft, "project": project, "completion_policy": "explore"},
    ).ok
    page.goto(base + "/workspace#settings")
    page.evaluate("() => SimjectureI18n.setLanguage('zh-CN')")
    original = page.get_by_role("radio", name="原始版 v0.8.0")
    enhanced = page.get_by_role("radio", name="改进版")

    def switch(control):
        with page.expect_response(
            lambda r: VERSION_API in r.url and r.request.method == "POST"
        ) as saved:
            control.click()
        assert saved.value.ok, saved.value.text()
        expect(control).to_be_checked()
        return saved.value.json()

    initial = switch(enhanced)["scientific_taste"]
    expect(page.locator("#settings-local-advisor")).to_have_value(initial["local_advisor"])
    switch(original)
    expect(page.locator("#scientific-taste-settings")).to_be_hidden()
    page.reload()
    expect(original).to_be_checked()
    page.goto(f"{base}/workspace#project={project}&view=autonomous")
    expect(page.locator("#prepared-brief")).to_be_visible()
    expect(page.locator("#brief-policy")).to_have_value("answer")
    expect(page.locator('#brief-policy option[value="explore"]')).to_be_disabled()
    assert page.request.get(draft_url).json()["brief"]["completion_policy"] == "explore"

    monitor = browser.new_page()
    monitor.goto(base + "/monitor")
    monitor.locator("#new-run-button").click()
    expect(monitor.locator('#launch-policy option[value="explore"]')).to_have_js_property(
        "disabled", True
    )
    page.locator("#rail-settings").click()
    assert switch(enhanced)["scientific_taste"] == initial
    expect(page.locator("#scientific-taste-settings")).to_be_visible()
    page.goto(f"{base}/workspace#project={project}&view=autonomous")
    expect(page.locator("#brief-policy")).to_have_value("explore")
    monitor.reload()
    monitor.locator("#new-run-button").click()
    expect(monitor.locator("#launch-policy")).to_have_value("explore")
    expect(monitor.locator('#launch-policy option[value="explore"]')).to_have_js_property(
        "disabled", False
    )


def test_failed_version_switch_reverts_selection(settings_site, settings_browser):
    base, _, _ = settings_site
    browser, expect = settings_browser
    page = browser.new_page()
    page.goto(base + "/workspace#settings")
    original = page.locator('input[name="research-version"][value="original"]')
    enhanced = page.locator('input[name="research-version"][value="enhanced"]')
    expect(enhanced).to_be_checked()
    page.route(
        "**" + VERSION_API,
        lambda route: route.fulfill(status=409, json={"error": "Save failed"}),
    )
    original.click()
    expect(page.locator("#toast")).to_have_text("Save failed")
    expect(enhanced).to_be_checked()
    expect(enhanced).to_be_enabled()
    expect(page.locator("#scientific-taste-settings")).to_be_visible()


def test_monitor_preserves_explicit_repair_with_enhanced_default(settings_site, settings_browser):
    base, _, captured = settings_site
    browser, expect = settings_browser
    page = browser.new_page()
    bootstrap = page.request.get(base + "/api/workspace/bootstrap").json()
    assert page.request.post(
        base + VERSION_API,
        headers={"X-Simjecture-Token": bootstrap["control_token"]},
        data={"research_version": "enhanced"},
    ).ok
    page.goto(base + "/monitor")
    page.locator("#new-run-button").click()
    expect(page.locator("#launch-policy")).to_have_value("explore")
    page.locator("#launch-policy").select_option("repair")
    page.locator("#launch-backend").select_option("codex")
    page.locator("#launch-model").fill("gpt-6.2-astra")
    page.locator('#new-run-form [name="hypothesis"]').fill("Measure a period.")
    with page.expect_response(lambda r: "/api/campaigns" in r.url and r.request.method == "POST"):
        page.locator("#launch-button").click()
    assert captured[0].completion_policy == "repair"
    assert captured[0].workflow_version == "enhanced"


@pytest.mark.parametrize("language", ["en", "zh-CN"])
def test_save_cancel_and_refresh_use_workspace_not_browser_storage(
    settings_site, settings_browser, language
):
    base, _, _ = settings_site
    browser, expect = settings_browser
    page = browser.new_page()
    page.goto(base + "/workspace")
    page.locator("#rail-settings").click()
    page.evaluate("lang=>SimjectureI18n.setLanguage(lang)", language)
    form = page.locator("#scientific-taste-settings")
    expect(form).to_be_visible()
    static = Path(__file__).resolve().parents[1] / "src/conjecture_solver/web/static/language"
    locale = json.loads((static / (language + ".json")).read_text())
    options = form.locator("#settings-harness [data-harness-module]")
    assert options.count() == 15
    mode = form.locator("#settings-taste-mode")
    selection = form.locator("#settings-taste-modules")
    oed = form.locator('[data-harness-module="oed"]')
    search = form.locator('[data-harness-module="search"]')
    expect(mode).to_have_value("off")
    form.locator("details > summary").click()
    mode.select_option("active")
    selection.select_option("ledger")
    search.select_option("shadow")
    oed.select_option("active")
    with page.expect_response(
        lambda r: SETTINGS_API in r.url and r.request.method == "POST"
    ) as saved:
        form.locator("#save-scientific-taste").click()
    assert saved.value.ok, saved.value.text()
    expect(form.locator("#scientific-taste-result")).to_have_text(locale["harness.settingsSaved"])
    expect(form.locator('label[for="settings-harness-oed"]')).to_have_text(locale["harness.oed"])
    config = saved.value.json()["scientific_taste"]
    assert config["mode"] == "active" and config["ledger"] and not config["search"]
    assert config["extensions"]["oed"] == "active" and config["legacy_modes"]["search"] == "shadow"
    # Cancel must roll back transient edits without issuing a persistence request.
    writes = []
    page.on(
        "request",
        lambda req: (
            writes.append(req) if SETTINGS_API in req.url and req.method == "POST" else None
        ),
    )
    mode.select_option("shadow")
    oed.select_option("off")
    form.locator("#cancel-scientific-taste").click()
    expect(mode).to_have_value("active")
    expect(oed).to_have_value("active")
    assert not writes
    page.reload()
    page.locator("#rail-settings").click()
    expect(mode).to_have_value("active")
    expect(search).to_have_value("shadow")
    # A distinct browser context has fresh localStorage, HTTP cache and session state.
    other = browser.new_page()
    other.goto(base + "/workspace")
    other.locator("#rail-settings").click()
    expect(other.locator('#settings-harness [data-harness-module="oed"]')).to_have_value("active")
    first = page.request.get(base + "/api/workspace/bootstrap").json()["settings"][
        "scientific_taste"
    ]
    assert first == config


def test_invalid_combination_stays_local_and_extension_only_can_save(
    settings_site, settings_browser
):
    base, _, _ = settings_site
    browser, expect = settings_browser
    page = browser.new_page()
    page.goto(base + "/workspace")
    page.locator("#rail-settings").click()
    form = page.locator("#scientific-taste-settings")
    mode = form.locator("#settings-taste-mode")
    modules = form.locator("#settings-taste-modules")
    writes = []
    page.on(
        "request",
        lambda r: writes.append(r) if SETTINGS_API in r.url and r.method == "POST" else None,
    )
    mode.select_option("active")
    modules.select_option("none")
    expect(form.locator("#scientific-taste-validation")).to_be_visible()
    form.locator("#save-scientific-taste").click()
    expect(modules).to_be_focused()
    expect(modules).to_have_attribute("aria-invalid", "true")
    assert not writes
    mode.select_option("off")
    form.locator("details > summary").click()
    form.locator('[data-harness-module="context"]').select_option("shadow")
    expect(form.locator("#scientific-taste-validation")).to_be_hidden()
    with page.expect_response(
        lambda r: SETTINGS_API in r.url and r.request.method == "POST"
    ) as response:
        form.locator("#save-scientific-taste").click()
    saved = response.value.json()["scientific_taste"]
    assert response.value.ok and len(writes) == 1
    assert (
        not saved["ledger"] and not saved["search"] and saved["extensions"] == {"context": "shadow"}
    )


def test_hosted_workspace_hides_local_scientific_defaults(tmp_path, settings_browser):
    uvicorn = pytest.importorskip("uvicorn")
    from tests.test_public_workspace import app as public_app

    app = public_app.__wrapped__(tmp_path)
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    origin = f"http://127.0.0.1:{listener.getsockname()[1]}"
    (tmp_path / "settings.json").write_text(json.dumps({"public_origin": origin}))
    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    browser, expect = settings_browser
    try:
        until = time.monotonic() + 10
        while not server.started and time.monotonic() < until:
            time.sleep(0.02)
        assert server.started
        page = browser.new_page()
        writes = []
        page.on("request", lambda req: writes.append(req) if SETTINGS_API in req.url else None)
        page.goto(origin + "/workspace")
        expect(page.locator("#account-button")).to_be_enabled()
        form = page.locator("#scientific-taste-settings")
        expect(form).to_be_hidden()
        expect(page.locator("#prepare-exploration")).to_be_hidden()
        expect(page.locator('#brief-policy option[value="explore"]')).to_have_count(0)
        form.evaluate("(element)=>element.requestSubmit()")
        page.evaluate("()=>new Promise(requestAnimationFrame)")
        assert not writes
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        listener.close()


@pytest.mark.parametrize("entry", ["workspace", "monitor"])
def test_latest_server_settings_reach_native_launch_even_from_stale_page(
    settings_site, settings_browser, entry
):
    base, project, captured = settings_site
    browser, expect = settings_browser
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    if entry == "workspace":
        page.goto(f"{base}/workspace#project={project}&view=autonomous")
        expect(page.locator("#brief-editor")).to_be_visible()
        page.locator("#brief-editor > summary").click()
        page.locator("#brief-form .advanced > summary").click()
        owner = page.locator("#brief-form")
        button = page.locator("#launch-study")
        endpoint = "/api/workspace/launch"
    else:
        page.goto(base + "/monitor")
        page.locator("#new-run-button").click()
        owner = page.locator("#new-run-form")
        owner.locator('[name="backend"]').select_option("codex")
        owner.locator('[name="model"]').fill("gpt-6.2-astra")
        owner.locator('[name="hypothesis"]').fill("A local numerical timing fixture.")
        owner.locator('[name="instruction"]').fill(
            "Inspect the frozen native launch configuration."
        )
        owner.locator('[name="campaign_id"]').fill("settings-browser")
        button = owner.locator("#launch-button")
        endpoint = "/api/campaigns"
    assert not owner.locator(
        '[data-scientific-harness], [data-harness-module], [id*="-taste-"]'
    ).count()
    # Another tab changes defaults after this tab rendered the study form.
    setter = browser.new_page()
    setter.goto(base + "/workspace")
    setter.locator("#rail-settings").click()
    setter.locator("#scientific-taste-settings details > summary").click()
    setter.locator("#settings-taste-mode").select_option("shadow")
    setter.locator('#settings-harness [data-harness-module="repair"]').select_option("active")
    with setter.expect_response(
        lambda r: SETTINGS_API in r.url and r.request.method == "POST"
    ) as saved:
        setter.locator("#save-scientific-taste").click()
    assert saved.value.ok
    expected = saved.value.json()["scientific_taste"]
    with page.expect_response(
        lambda r: endpoint in r.url and r.request.method == "POST"
    ) as launched:
        button.click()
    assert "scientific_taste" not in launched.value.request.post_data_json
    assert len(captured) == 1, launched.value.text()
    assert captured[0].scientific_taste.model_dump(mode="json") == expected
