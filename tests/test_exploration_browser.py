"""Real local exploration UI, without model credentials or provider calls."""

import os
import threading
import time

import pytest

from conjecture_solver.research_continuation import deliver, steering
from conjecture_solver.research_service import put
from conjecture_solver.scientific_exploration import (
    apply_handoff_assessment,
    exploration_checkpoint,
)
from conjecture_solver.web.application import SimjectureWebApplication
from conjecture_solver.web.server import create_server
from conjecture_solver.web.workspace import load
from tests.test_autonomous_exploration import (
    direction,
    handoff,
    host_decision,
    invoke,
    receipt,
    select_actionable_test,
)
from tests.test_autonomous_exploration import study as exploration_study


@pytest.fixture
def study(tmp_path):
    return exploration_study.__wrapped__(tmp_path)


@pytest.fixture
def site(tmp_path, monkeypatch):
    cli = tmp_path / "codex"
    cli.write_text("#!/bin/sh\nexit 42\n")
    cli.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    app = SimjectureWebApplication(runs_root=tmp_path / "runs", scan_roots=(tmp_path,))
    project = app.workspace.create(
        {"name": "Transport study", "agent": {"backend": "codex", "model": "gpt-6.2-astra"}}
    )
    requests = []

    def capture(request, **kwargs):
        requests.append(request)
        raise ValueError("Browser test captured launch parameters before starting a model")

    monkeypatch.setattr("conjecture_solver.study_launch.materialize_native", capture)
    monkeypatch.setattr("conjecture_solver.web.application.materialize_operator_input", capture)
    server = create_server(app, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", app, project["id"], requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def ui():
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as runtime:
        browser = runtime.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        page.set_default_timeout(10000)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            yield page, playwright.expect
            assert not errors
        finally:
            browser.close()


def test_new_exploration_in_workspace_saves_and_freezes_direction(site, ui):
    base, app, project, captured = site
    page, expect = ui
    page.goto(f"{base}/workspace#project={project}&view=autonomous")
    page.locator("#prepare-exploration").click()
    expect(page.locator("#brief-policy")).to_have_value("explore")
    expect(page.locator('label[for="brief-question"]')).to_have_text("Research direction")
    page.evaluate("SimjectureI18n.setLanguage('zh-CN')")
    expect(page.locator('label[for="brief-question"]')).to_have_text("研究方向")
    fields = {
        "question": "Explore which diffusion signatures a sensor can distinguish.",
        "criteria": "Deliver two distinguishable predictions and their measured amplitudes.",
        "constraints": "Use periodic grids and hold diffusivity fixed.",
    }
    for field, value in fields.items():
        page.locator("#brief-" + field).fill(value)
    page.locator("#free-hypothesis-scope").fill("Periodic diffusion\nUniform damping")
    page.locator("#free-excluded").fill("Unknown calibration drift")
    page.locator("#free-max-experiments").fill("9")
    page.locator("#brief-exploration-structure").select_option("macro")
    expect(page.locator("#free-goal-linked")).to_be_checked()
    expect(page.locator('label[for="free-pilot-seconds"]')).to_have_text("单次可行性试跑上限（秒）")
    page.locator("#free-pilot-seconds").fill("45")
    expect(page.locator("#free-proof-enabled")).to_be_checked()
    expect(page.locator("#free-goal-scoring")).to_be_checked()
    expect(page.locator("#free-jump-enabled")).to_be_checked()
    page.locator("#free-jump-contribution").fill("0.78")
    page.locator("#free-jump-success").fill("0.85")
    with page.expect_response(lambda r: "/api/workspace/brief" in r.url) as saved:
        page.locator("#save-brief").click()
    assert saved.value.ok
    page.reload()
    expect(page.locator("#prepared-question")).to_have_text(fields["question"])
    assert app.workspace.project(project)["brief"]["completion_policy"] == "explore"
    with page.expect_response(lambda r: "/api/workspace/launch" in r.url):
        page.locator("#start-prepared-study").click()
    assert len(captured) == 1
    assert captured[0].completion_policy == "explore"
    assert captured[0].exploration_structure == "macro"
    assert captured[0].hypothesis == fields["question"]
    assert captured[0].free_exploration.max_experiments == 9
    assert captured[0].free_exploration.goal_execution_policy == "linked"
    assert captured[0].free_exploration.pilot_max_seconds == 45
    assert captured[0].free_exploration.goal_scoring
    assert captured[0].free_exploration.parallel_proof.enabled
    assert captured[0].free_exploration.jump.enabled
    assert captured[0].free_exploration.jump.contribution_threshold == 0.78
    assert captured[0].free_exploration.jump.success_probability_threshold == 0.85
    assert captured[0].free_exploration.hypothesis_scope == {
        "scope_1": "Periodic diffusion",
        "scope_2": "Uniform damping",
    }
    assert captured[0].free_exploration.excluded == ["Unknown calibration drift"]
    assert fields["constraints"] in captured[0].instruction
    assert fields["criteria"] in captured[0].instruction


def test_monitor_form_selects_exploration(site, ui):
    base, _, _, captured = site
    page, expect = ui
    page.goto(base + "/monitor")
    page.locator("#new-run-button").click()
    form = page.locator("#new-run-form")
    expect(form.locator("#launch-policy")).to_have_value("repair")
    form.locator("#launch-policy").select_option("explore")
    form.locator('[name="backend"]').select_option("codex")
    form.locator('[name="model"]').fill("gpt-6.2-astra")
    form.locator('[name="hypothesis"]').fill("Explore observable diffusion signatures.")
    form.locator('[name="instruction"]').fill("Compare time-resolved profiles on periodic grids.")
    form.locator('[name="campaign_id"]').fill("explore-monitor")
    with page.expect_response(lambda r: "/api/campaigns" in r.url and r.request.method == "POST"):
        form.locator("#launch-button").click()
    assert len(captured) == 1
    assert captured[0].completion_policy == "explore"


def test_completed_unresolved_study_shows_actual_report_and_clear_chinese_status(site, ui, study):
    base, app, _, _ = site
    page, expect = ui
    token = app.registry.register(study.root)
    report = (
        "# 弓激波的有限结论\n\n"
        "**较大的脱体距离不足以唯一识别双流体效应。** "
        "条件模型得到0.249 mm外移，装置归因仍未决。\n\n"
        "## 原文与单位\n\n"
        "[原始计算](result.json)\n\n"
        "![可复算图](plot.svg)\n\n"
        "本轮交付不能代替独立机制检验。"
    )
    (study.work / "RESULTS.md").write_text(report, encoding="utf-8")
    (study.work / "plot.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="50">'
        '<text x="5" y="25">0.249 mm</text></svg>'
    )
    (study.root / "supervisor").mkdir(exist_ok=True)
    put(
        study.root / "supervisor/state.json",
        {
            "status": "completed",
            "activity": "Finished - hypothesis unresolved",
            "round": 2,
            "deadline": time.time() + 60,
        },
    )
    put(study.root / "research_report.json", {"original_disposition": "unresolved"})
    page.goto(f"{base}/monitor?campaign={token}&lang=zh-CN")
    expect(page.locator("#study-result")).to_be_visible()
    expect(page.locator("#study-result")).to_contain_text("较大的脱体距离不足以唯一识别双流体效应")
    expect(page.locator("#campaign-status")).to_have_text("本轮已交付")
    expect(page.locator("#current-action")).to_contain_text("原始科学问题仍未决")
    expect(page.locator("#conclusion-panel")).to_be_visible()
    expect(page.locator("#conclusion-panel")).to_contain_text("本轮交付不能代替独立机制检验")
    expect(page.locator("#conclusion-panel a", has_text="原始计算")).to_have_attribute(
        "href", f"/api/artifact?campaign={token}&path=research%2Fresult.json"
    )
    expect(page.locator('#conclusion-panel img[alt="可复算图"]')).to_have_attribute(
        "src", f"/api/artifact?campaign={token}&path=research%2Fplot.svg&preview=1"
    )
    page.locator('[data-tab="artifacts"]').click()
    page.wait_for_timeout(1200)
    expect(page.locator("#artifacts-panel")).to_be_visible()
    page.locator("#study-result button").click()
    expect(page.locator("#conclusion-panel")).to_be_visible()
    page.set_viewport_size({"width": 390, "height": 780})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_tree_grows_and_projects_intervention_observation_and_theory(site, ui, study):
    base, app, project, _ = site
    page, expect = ui
    token = app.registry.register(study.root)
    project_path = app.workspace.directory(project) / "project.json"
    record = load(project_path)
    record.update(
        brief_launched=token,
        studies=[
            dict(
                campaign=token,
                campaign_id="diffusion",
                question=study.manifest["hypothesis"],
                path=str(study.root),
            )
        ],
    )
    put(project_path, record)
    (study.root / "supervisor").mkdir(exist_ok=True)
    put(study.root / "supervisor/state.json", {"status": "paused", "deadline": time.time() + 360})
    page.goto(f"{base}/workspace#project={project}&view=autonomous&study={token}")
    tree = page.locator("#study-runs .exploration-tree")
    expect(tree.locator("[data-exploration-node]")).to_have_count(1)
    expect(tree).to_contain_text("Registered directions 0 · Verified observations 0")
    expect(tree).to_contain_text("Formulating a direction")
    proposal = direction(
        "initial",
        metrics={"mode_amplitude": ["result.json", "amplitude"]},
        resolution=dict(predicted_difference=0.04, measurement_resolution=0.01, unit="amplitude"),
        discrimination_test=dict(
            parameter="Normalized amplitude",
            threshold="0.72 at the registered time point",
            opposite_decisions="Measure the mode below the threshold or improve resolution",
        ),
    )
    invoke(study, "propose", directions=[proposal])
    branch = tree.locator('[data-exploration-node="initial"]')
    expect(branch).to_be_visible(timeout=15000)
    branch.locator(":scope > button").click()
    branch = tree.locator('[data-inspector-node="initial"]')
    expect(branch).to_contain_text(proposal["goal_link"])
    expect(branch).to_contain_text(proposal["decision_target"])
    forecasts = branch.locator("[data-forecasts]")
    expect(forecasts).to_contain_text("Preregistered predictions and decisions")
    expect(forecasts).to_contain_text("0.04 amplitude")
    expect(forecasts).to_contain_text("0.01 amplitude")
    for value in proposal["discrimination_test"].values():
        expect(forecasts).to_contain_text(value)
    for identifier, outcome in proposal["outcomes"].items():
        outcome_row = forecasts.locator(f'[data-outcome="{identifier}"]')
        expect(outcome_row).to_contain_text(outcome["prediction"])
        expect(outcome_row).to_contain_text(outcome["decision"])
        expect(outcome_row).to_contain_text(str(outcome["probability"]))
    expect(branch.locator("[data-receipt]")).to_have_count(0)
    branch.get_by_role("button", name="Guide this direction").click()
    dialog = page.locator(".research-action-dialog")
    guidance = "Keep the baseline sensor unchanged."
    dialog.get_by_label("Guidance for the agent").fill(guidance)
    with page.expect_response(lambda r: "/api/workspace/steer-study" in r.url) as submitted:
        dialog.get_by_role("button", name="Send guidance").click()
    assert submitted.value.ok
    instruction = steering(study.root)[0]
    assert (instruction["kind"], instruction["direction"], instruction["message"]) == (
        "intervention",
        "initial",
        guidance,
    )
    deliver(study)
    exploration_checkpoint(study)
    ack = branch.locator("[data-intervention]")
    expect(ack).to_contain_text("Pending", timeout=15000)
    invoke(
        study,
        "respond_intervention",
        intervention=instruction["id"],
        decision="adopt",
        reason="A fixed baseline isolates the signal.",
        next_action="Measure the same sensor.",
    )
    expect(ack).to_contain_text("Adopted", timeout=15000)
    expect(ack).to_contain_text("Measure the same sensor.")
    plan = invoke(study, "select", direction="initial", reason="Measure amplitude decay")["plan"]
    eid = receipt(study, plan)
    exploration_checkpoint(study)
    candidate = dict(
        title="Scale-sensitive modal decay",
        mechanism="Amplitude decays by diffusion",
        domain="Fixed diffusivity on periodic domains",
        explained_observations={eid: "Decay fits"},
        rival_explanation="Uniform damping",
        discriminating_prediction="Rate varies with k squared",
        rival_prediction="Constant damping at all k",
        falsifier="No measurable rate scaling",
        validation_conditions=["Measure a new wave number independently"],
    )
    invoke(
        study,
        "deliver",
        **handoff(),
        theory_candidate=candidate,
        continuation_assessment={
            "tests": [
                {
                    "direction": "initial",
                    "test": "Measure amplitude decay at a second wave number.",
                    "blocker": "The independent second wave-number measurement is unavailable.",
                    "reconsider_when": (
                        "A second independently calibrated wave-number trace arrives."
                    ),
                }
            ]
        },
    )
    page.goto(f"{base}/monitor?campaign={token}")
    tree = page.locator("#monitor-exploration")
    result = tree.locator(".exploration-delivery")
    expect(result).to_contain_text("Rate varies with k squared")
    expect(result.locator("output")).to_contain_text("0.72589")
    expect(result).to_contain_text("result.json → amplitude")
    expect(result).to_contain_text("Candidate · prediction awaits independent testing")
    expect(tree.locator(".exploration-outcome")).to_contain_text(
        "Review of this exploration handoff"
    )
    evidence = result.locator(".exploration-delivery-evidence")
    expect(evidence).not_to_have_attribute("open", "")
    evidence.locator("summary").click()
    result.get_by_role("button", name=eid).click()
    expect(tree.locator('[data-inspector-node="initial"]')).to_be_visible()
    page.evaluate("SimjectureI18n.setLanguage('zh-CN')")
    expect(tree.locator("h3")).to_have_text("简要探索图")
    expect(result).to_contain_text("实测记录")
    branch = tree.locator('[data-inspector-node="initial"]')
    expect(branch).to_contain_text("与研究目标的关系")
    expect(branch).to_contain_text("实验要支持的决策")
    forecasts = branch.locator("[data-forecasts]")
    expect(forecasts).to_contain_text("预登记预测与决策")
    expect(forecasts).to_contain_text("仪器分辨率")
    expect(forecasts).to_contain_text("若出现该结果的决策")
    expect(forecasts.locator("output, [data-receipt]")).to_have_count(0)
    ack = tree.locator("[data-intervention]")
    expect(ack).to_contain_text("已采纳")
    expect(ack).to_contain_text("A fixed baseline isolates the signal.")


def test_cli_study_accepts_directed_intervention_from_monitor_without_a_project(site, ui, study):
    base, app, _, _ = site
    page, expect = ui
    token = app.registry.register(study.root)
    (study.root / "supervisor").mkdir(exist_ok=True)
    put(study.root / "supervisor/state.json", {"status": "paused", "deadline": time.time() + 360})
    page.goto(f"{base}/monitor?campaign={token}")
    root = page.locator('#monitor-exploration [data-exploration-node="root"]')
    root.locator(":scope > button").click()
    page.locator('[data-inspector-node="root"]').get_by_role(
        "button", name="Guide this direction"
    ).click()
    dialog = page.locator(".research-action-dialog")
    expect(dialog.locator('[data-exploration-target="root"]')).to_have_text(
        study.manifest["hypothesis"]
    )
    dialog.get_by_label("Guidance for the agent").fill("Compare sensors with the same bandwidth.")
    with page.expect_response(lambda r: "/api/workspace/steer-study" in r.url) as sent:
        dialog.get_by_role("button", name="Send guidance").click()
    assert sent.value.ok
    item = steering(study.root)[0]
    assert (item["kind"], item["direction"]) == ("intervention", "root")


def test_monitor_shows_real_sibling_branches_first_and_switches_graphs(site, ui, study):
    base, app, _, _ = site
    page, expect = ui
    token = app.registry.register(study.root)
    invoke(
        study,
        "propose",
        directions=[
            direction("decay"),
            direction(
                "width",
                title="Broadening of a localized impulse",
                question="How wide will the pulse become?",
                observable="Spatial width",
                mechanism="Diffusive spreading after an impulse",
                test="Fit impulse widths to a spreading kernel",
            ),
        ],
    )
    page.goto(f"{base}/monitor?campaign={token}")
    tree = page.locator("#monitor-exploration")
    expect(tree).to_be_visible()
    expect(page.locator("#claim-research-grid")).to_be_hidden()
    expect(tree.locator(".exploration-heading")).to_contain_text("Registered directions 2")
    choices = tree.locator(".exploration-choices")
    expect(choices.get_by_role("button")).to_have_count(2)
    choices.get_by_role("button", name="Broadening of a localized impulse").click()
    expect(tree.locator('[data-inspector-node="width"]')).to_be_visible()
    root = tree.locator('[data-exploration-node="root"]')
    children = root.locator(":scope > ul > li > button")
    expect(children).to_have_count(2)
    left, right = children.nth(0).bounding_box(), children.nth(1).bounding_box()
    parent = root.locator(":scope > button").bounding_box()
    assert left["x"] + left["width"] <= right["x"] and right["y"] == left["y"]
    assert parent["y"] < left["y"] < page.viewport_size["height"]
    assert (
        root.locator(":scope > ul").evaluate(
            "el => getComputedStyle(el, '::before').borderLeftWidth"
        )
        == "2px"
    )
    children.nth(1).click()
    expect(tree.locator('[data-inspector-node="width"]')).to_be_visible()
    expect(tree.locator(".exploration-inspector > details:visible")).to_have_count(1)
    page.locator("#view-claims").click()
    expect(tree).to_be_hidden()
    expect(page.locator("#claim-graph .graph-node")).to_have_count(1)
    page.locator("#view-exploration").click()
    expect(tree.locator('[data-inspector-node="width"]')).to_be_visible()
    page.set_viewport_size({"width": 390, "height": 780})
    expect(children.nth(1)).to_be_visible()
    assert tree.locator(".exploration-canvas").evaluate("e => e.scrollWidth >= e.clientWidth")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


@pytest.mark.parametrize("view", ["monitor", "workspace"])
def test_exploration_refresh_preserves_reader_controls(site, ui, study, view):
    base, app, project, _ = site
    page, expect = ui
    token = app.registry.register(study.root)
    mechanisms = [
        "Density transport",
        "Velocity shear",
        "Thermal diffusion",
        "Magnetic induction",
        "Vorticity cascade",
        "Pressure balance",
        "Energy dissipation",
        "Particle escape",
    ]
    invoke(
        study,
        "propose",
        directions=[
            direction(
                f"branch_{i}",
                mechanism=mechanism,
                observable=mechanism,
                test=f"Measure {mechanism}",
            )
            for i, mechanism in enumerate(mechanisms)
        ],
    )
    if view == "workspace":
        path = app.workspace.directory(project) / "project.json"
        record = load(path)
        record["studies"] = [
            dict(
                campaign=token,
                campaign_id="diffusion",
                question=study.manifest["hypothesis"],
                path=str(study.root),
            )
        ]
        put(path, record)
        url = f"{base}/workspace#project={project}&view=autonomous&study={token}"
        selector = "#study-runs .exploration-tree"
    else:
        url = f"{base}/monitor?campaign={token}"
        selector = "#monitor-exploration"
    page.goto(url)
    tree = page.locator(selector)
    expect(tree.locator(".exploration-heading")).to_contain_text("Registered directions 8")
    tree.locator('[data-exploration-node="branch_0"] > button').click()
    tree.locator('[data-inspector-node="branch_0"] > summary').click()
    tree.locator(".exploration-events > summary").click()
    page.set_viewport_size({"width": 1440, "height": 160})
    canvas = tree.locator(".exploration-canvas")
    canvas.evaluate("e => e.scrollTo(220, 70)")
    position = canvas.evaluate("e => [e.scrollLeft, e.scrollTop]")
    assert all(value > 0 for value in position)

    # Real new data arrives through polling, including replacement of study cards.
    invoke(
        study,
        "propose",
        directions=[
            direction(
                "late_branch",
                mechanism="Wave dispersion",
                observable="Frequency spectrum",
                test="Fit the dispersion relation",
            ),
        ],
    )
    expect(tree.locator(".exploration-heading")).to_contain_text(
        "Registered directions 9",
        timeout=15000,
    )
    assert tree.evaluate("""e => ({
        selected: e.dataset.selectedNode ||
            e.querySelector('.exploration-tree')?.dataset.selectedNode,
        directionOpen: e.querySelector('[data-inspector-node="branch_0"]').open,
        eventsOpen: e.querySelector('.exploration-events').open,
        position: [e.querySelector('.exploration-canvas').scrollLeft,
                   e.querySelector('.exploration-canvas').scrollTop],
        newDirectionOpen: e.querySelector('[data-inspector-node="late_branch"]').open,
    })""") == dict(
        selected="branch_0",
        directionOpen=False,
        eventsOpen=True,
        position=position,
        newDirectionOpen=True,
    )


def test_monitor_refresh_preserves_lists_logs_and_review_expansion(site, ui, study):
    base, app, _, _ = site
    page, expect = ui
    token = app.registry.register(study.root)
    page.goto(f"{base}/monitor?campaign={token}")
    expect(page.locator("#monitor-exploration")).to_be_visible()
    result = page.evaluate("""() => {
        const data = state.snapshot;
        data.snapshot.recent_events = Array.from({length: 24}, (_, i) => ({
            id: `review_${i}`, kind: 'assistant', iteration: i,
            summary: `Result ${i}`, research_note: 'Review explanation.',
            outcome: 'needs_revision',
        }));
        data.executions = {total: 24, status_counts: {succeeded: 24}, active_id: 'run_0',
            items: Array.from({length: 24}, (_, i) => ({
                id: `run_${i}`, label: `Calculation ${i}`, iteration: i,
                status: 'succeeded', action_name: 'run_python', description: 'Calculation',
                console_excerpt: Array.from({length: 100}, (_, n) => `Line ${n}`).join('\\n'),
            }))};
        data.artifacts = Array.from({length: 24}, (_, i) => ({
            name: `result_${i}.json`, path: `result_${i}.json`, size_label: '1 KB',
            category: 'record', preview: 'download',
        }));
        renderSnapshot(true);
        document.querySelector('.review-detail > summary').click();
        document.querySelector('[data-group="study"] > summary').click();
        const selectors = ['#execution-list', '#research-trace',
                           '#artifacts-panel', '.console-output'];
        for (const selector of selectors) document.querySelector(selector).scrollTop = 160;
        const read = () => ({
            reviewOpen: document.querySelector('.review-detail').open,
            recordsOpen: document.querySelector('[data-group="study"]').open,
            scroll: selectors.map(s => document.querySelector(s).scrollTop),
        });
        const before = read();
        data.snapshot.recent_events[0].summary = 'Updated result';
        data.executions.items[0].elapsed_wall_seconds = 1;
        data.artifacts[0].size_label = '2 KB';
        renderSnapshot(false);
        return {before, after: read()};
    }""")
    assert result["before"]["reviewOpen"] is False
    assert result["before"]["recordsOpen"] is True
    assert all(value > 0 for value in result["before"]["scroll"])
    assert result["after"] == result["before"]


def test_localized_pendulum_demo_preserves_original_records_and_fits_on_mobile(site, ui, tmp_path):
    from development.harness.fixtures.scientific_taste.directed_exploration import GOAL, run

    base, app, _, _ = site
    page, expect = ui
    root = tmp_path / "pendulum"
    run(root)
    token = app.registry.register(root)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"{base}/monitor?campaign={token}&lang=zh-CN")
    tree = page.locator("#monitor-exploration")
    cards = tree.locator(".exploration-node-card")
    expect(cards).to_have_count(4)
    expect(cards.nth(0)).to_contain_text("单摆计时的分辨能力")
    expect(page.locator("#root-hypothesis")).to_contain_text("人工计时")
    expect(tree.locator(".exploration-original")).to_contain_text(GOAL)
    canvas = tree.locator(".exploration-canvas")
    assert canvas.evaluate(
        "el=>el.scrollWidth <= el.clientWidth && el.scrollHeight <= el.clientHeight"
    )
    assert cards.nth(0).bounding_box()["height"] <= 75
    cards.nth(3).click()
    selected = tree.locator(".exploration-inspector > details:visible")
    expect(selected).to_contain_text("计时")
    expect(tree.locator(".exploration-delivery")).to_contain_text("2.046239 s")
    assert tree.locator(".exploration-delivery output").count() == 6
    page.locator("#view-claims").click()
    expect(page.locator("#claim-graph .graph-node")).to_have_count(1)
    page.locator("#view-exploration").click()
    expect(cards.nth(3)).to_have_attribute("aria-pressed", "true")
    page.locator("[data-language-select]").select_option("en")
    expect(page.locator("#root-hypothesis")).to_have_text(GOAL)
    expect(tree.locator(".exploration-original")).to_have_count(0)
    expect(cards.nth(3)).to_have_attribute("aria-pressed", "true")
    page.reload()
    expect(page.locator("#root-hypothesis")).to_have_text(GOAL)


def test_monitor_updates_independent_handoff_without_changing_the_direction_tree(site, ui, study):
    base, app, _, _ = site
    page, expect = ui
    manifest = study.manifest
    manifest["director_policy"] = {"enabled": True}
    put(study.root / "research.json", manifest)
    token = app.registry.register(study.root)
    page.goto(f"{base}/monitor?campaign={token}&lang=zh-CN")
    host = page.locator("#monitor-exploration")
    panel = host.locator(".exploration-handoff-decision")
    cards = host.locator(".exploration-node-card")
    expect(cards).to_have_count(1)
    expect(panel).to_have_count(0)

    select_actionable_test(study)
    proposal = dict(handoff(), source_files=["timer.csv"])
    pending = invoke(study, "deliver", **proposal)
    page.evaluate("refreshSnapshot(true)")
    expect(panel).to_contain_text("等待 Director 独立审查")
    expect(panel).to_contain_text(proposal["summary"])
    expect(host.locator(".exploration-choices")).to_contain_text("Mode decay at k=2")
    event = host.locator('[data-exploration-event="handoff_requested"]')
    expect(event).to_contain_text("已申请提前交付")
    expect(cards).to_have_count(2)
    director, packet = host_decision(
        study,
        pending,
        "continue",
        ["missing:timer.csv"],
        next_test="Compare calibrated time offsets.",
    )
    apply_handoff_assessment(study, director, packet)
    page.evaluate("refreshSnapshot(true)")
    expect(panel).to_contain_text("要求继续研究")
    expect(panel).to_contain_text("Compare calibrated time offsets.")
    expect(panel).to_contain_text("missing:timer.csv")
    expect(panel).to_contain_text(director)
    expect(host.locator('[data-exploration-event="handoff_review"]')).to_contain_text(
        "Director 已审查提前交付"
    )
    expect(cards).to_have_count(2)

    trace = study.work / "timer.csv"
    trace.write_text("time,signal\n0,2.0\n")
    invoke(study, "deliver", **proposal)
    trace.write_text("time,signal\n0,2.0\n1,4.0\n")
    exploration_checkpoint(study)
    page.evaluate("refreshSnapshot(true)")
    expect(panel).to_contain_text("原申请失效")
    expect(host.locator('[data-exploration-event="handoff_stale"]')).to_contain_text(
        "交付申请已失效"
    )
    panel.locator(":scope > details:not(.exploration-review-refs) > summary").click()
    expect(panel.locator("ol li")).to_contain_text("Compare calibrated time offsets.")
    expect(panel.locator("ol li")).to_contain_text(director)

    final_request = invoke(study, "deliver", **proposal)
    file_ref = next(
        ref
        for ref in final_request["handoff_request"]["available_refs"]
        if ref.startswith("file:timer.csv@")
    )
    director, packet = host_decision(study, final_request, "accept", [file_ref])
    apply_handoff_assessment(study, director, packet)
    page.evaluate("refreshSnapshot(true)")
    expect(panel.locator(":scope > strong")).to_have_text("Director 已批准提前交付")
    expect(panel).to_contain_text(director)
    expect(panel).to_contain_text(file_ref)
    expect(host.locator(".exploration-outcome")).to_contain_text("本次探索交付的评审")
    expect(host.locator(".exploration-choices")).to_have_count(0)
    expect(cards).to_have_count(2)
    page.set_viewport_size({"width": 390, "height": 780})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.locator("[data-language-select]").select_option("en")
    expect(panel.locator(":scope > strong")).to_have_text("Director authorized early handoff")
    expect(host.locator('[data-exploration-event="handoff_stale"]')).to_contain_text(
        "Handoff request invalidated"
    )


@pytest.mark.parametrize("route", ["compute_cutoff", "worker_only", "legacy"])
def test_handoff_display_preserves_cutoff_worker_and_legacy_provenance(
    site, ui, study, monkeypatch, route
):
    from types import SimpleNamespace

    import conjecture_solver.scientific_exploration as engine

    base, app, _, _ = site
    page, expect = ui
    manifest = study.manifest
    manifest["director_policy"] = {"enabled": route == "compute_cutoff"}
    put(study.root / "research.json", manifest)
    token = app.registry.register(study.root)
    if route == "compute_cutoff":
        select_actionable_test(study)
    invoke(study, "deliver", **handoff())
    if route == "compute_cutoff":
        deadline = manifest["finalization_policy"]["compute_deadline"]
        with monkeypatch.context() as scoped:
            scoped.setattr(engine, "time", SimpleNamespace(time=lambda: deadline + 0.1))
            tree = exploration_checkpoint(study)
            assert tree["handoff_request"]["status"] == "cutoff"
    if route == "legacy":
        snapshot = app.campaign_snapshot(token)
        historic = snapshot["exploration"]
        for key in ("handoff_request", "handoff_review_mode", "handoff_review_history"):
            historic.pop(key, None)
        historic["delivery"].pop("handoff_source", None)
        snapshot["explorations_by_claim"]["root"] = historic
        page.route("**/api/snapshot?*", lambda request: request.fulfill(json=snapshot))

    page.goto(f"{base}/monitor?campaign={token}&lang=en")
    host = page.locator("#monitor-exploration")
    expect(host.locator(".exploration-node-card")).to_have_count(
        2 if route == "compute_cutoff" else 1
    )
    expect(host.locator(".exploration-delivery")).to_contain_text(handoff()["summary"])
    panel = host.locator(".exploration-handoff-decision")
    if route == "legacy":
        expect(panel).to_have_count(0)
    elif route == "compute_cutoff":
        expect(panel).to_contain_text("Experiment-time cutoff")
        expect(panel).to_contain_text("before this request was approved")
        expect(panel).not_to_contain_text("Director authorized early handoff")
    else:
        expect(panel).to_contain_text("without independent Director review")


def test_terminal_tree_keeps_report_claim_and_future_tests_distinct(site, ui, study):
    base, app, _, _ = site
    page, expect = ui
    invoke(study, "propose", directions=[direction("scale")])
    token = app.registry.register(study.root)
    page.goto(f"{base}/monitor?campaign={token}&lang=zh-CN")
    tree = page.locator("#monitor-exploration")
    expect(tree.locator(".exploration-node-card")).to_have_count(2)
    page.evaluate("""() => {
        const snap = state.snapshot, tree = snap.explorations_by_claim.root;
        const run = snap.engine;
        Object.assign(run, {
            status: 'budget_exhausted', original_disposition: 'unresolved',
            finalization: {phase: 'finished', report_status: 'unreviewed'},
            report_assessments: [
                {source_report: 'research/RESULTS.md', status: 'resolved',
                 current_report_unchanged: false, resolved_at: 5,
                 assessment: {decision: 'needs_revision'}},
                {source_report: 'research/RESULTS.md', status: 'resolved',
                 current_report_unchanged: true, resolved_at: 4,
                 assessment: {decision: 'accepted'}}],
            director_decisions: [
                {created_at: 3, rationale: 'The required paired data are missing.',
                 next_action: 'Match the diagnostics.'},
                {created_at: 1, rationale: 'Older reasoning', next_action: 'Old action.'}]
        });
        tree.active = 'scale';
        tree.nodes.find(n => n.id === 'scale').status = 'closed';
        tree.delivery = {status: 'intermediate_evidence', summary: 'A conditional result.',
            report_review: {status:'pending'}, open_questions:['Would both trajectories match?'],
            continuation_assessment: {tests:[{test:'Run the paired models.',
                                              blocker:'Drive history is unavailable.',
                                              reconsider_when:'After drive measurements.'}]}};
        tree.review_feedback = [{review:'review_example',
                                 evidence_gaps:['Early measurements missing.'],
                                 next_test:'Measure the early drive.'}];
        tree.selections = [{direction:'scale', reason:'Measure the inertial scale.'}];
        tree.reflections = [{direction:'scale', finding:'The scopes differ.',
                             next_question:'What happens earlier?'}];
        renderSnapshot(true);
    }""")
    outcome = tree.locator(".exploration-outcome")
    expect(outcome).to_contain_text("预算已耗尽")
    expect(outcome).to_contain_text("未决")
    expect(outcome).to_contain_text("当前研究报告")
    expect(outcome).to_contain_text("本次探索交付的评审")
    expect(outcome).to_contain_text("Would both trajectories match?")
    expect(outcome).to_contain_text("Match the diagnostics.")
    expect(outcome).not_to_contain_text("Old action.")
    expect(tree.locator(".exploration-node-card small")).to_have_count(0)
    expect(tree.locator(".exploration-choices")).to_have_count(0)
    expect(tree.locator(".exploration-node-card")).to_have_count(2)
    tree.locator('[data-exploration-node="scale"] > button').click()
    expect(tree.locator('[data-inspector-node="scale"]')).to_contain_text("The scopes differ.")
    outcome.locator("summary").click()
    expect(outcome.locator("details")).to_contain_text("Drive history is unavailable.")
    expect(outcome.locator("details")).to_contain_text("Early measurements missing.")
    page.evaluate("SimjectureI18n.setLanguage('en')")
    facts = outcome.locator("dl")
    expect(facts.locator("dt", has_text="Current research report").locator("+ dd")).to_have_text(
        "Report independently accepted"
    )
    expect(facts.locator("dt", has_text="Original claim").locator("+ dd")).to_have_text(
        "Unresolved"
    )
    expect(facts.locator("dt", has_text="this exploration handoff").locator("+ dd")).to_have_text(
        "Pending"
    )
    expect(facts.locator("dt", has_text="Reserved report closeout").locator("+ dd")).to_have_text(
        "unreviewed"
    )
    page.evaluate("""() => {
        state.snapshot.engine.report_assessments[1].current_report_unchanged = false;
                             renderSnapshot(true); }""")
    expect(facts).not_to_contain_text("Current research report")
    expect(tree.locator(".exploration-node-card")).to_have_count(2)


def test_explore_continuation_carries_scope_and_inherits_policy(site, ui, study):
    base, app, _, _ = site
    page, expect = ui
    token = app.registry.register(study.root)
    page.goto(f"{base}/monitor?campaign={token}")
    page.get_by_role("link", name="Continue investigation", exact=True).click()
    dialog = page.locator(".research-action-dialog")
    dialog.locator("#continue-policy").select_option("explore")
    question = "Explore transducer resolution at a new wave number."
    scope = "Test only the original sensor under periodic conditions."
    dialog.get_by_label("What should the next phase investigate?").fill(question)
    dialog.locator("#continue-constraints").fill(scope)
    dialog.get_by_role("button", name="Prepare directly").click()
    expect(page.locator("#prepared-question")).to_have_text(question)
    expect(page.locator("#brief-policy")).to_have_value("explore")
    expect(page.locator("#brief-constraints")).to_have_value(scope)
    project = next(p for p in app.workspace.projects() if p.get("continuation_draft"))
    assert project["continuation_draft"]["parent"] == str(study.root)
    assert not project["studies"]
    revised = app.workspace.save_brief(
        project["id"],
        dict(
            question=question,
            constraints=scope,
            success_criteria="Compare measured resolution with noise.",
        ),
    )
    assert revised["completion_policy"] == "explore"


def test_measurement_pending_and_historical_failure_are_clear_in_chinese(site, ui, study):
    from tests.test_research_notebook import receipt as saved_receipt

    base, app, _, _ = site
    plan = select_actionable_test(study)["plan"]
    row = saved_receipt(study, "exp_pending_fields", plan=plan)
    exploration_checkpoint(study)
    token = app.registry.register(study.root)
    page, expect = ui
    page.goto(f"{base}/monitor?campaign={token}&lang=zh-CN")
    panel = page.locator("#monitor-exploration")
    panel.locator('[data-exploration-node="mode"] > button').click()
    record = panel.locator('[data-receipt="exp_pending_fields"]')
    expect(record).to_contain_text("待登记测量")
    expect(record).to_contain_text("计算已完成；测量字段尚未登记")
    study.measure(row["id"], {"error": ["result.json", "error"]})
    exploration_checkpoint(study)
    page.reload()
    panel.locator('[data-exploration-node="mode"] > button').click()
    expect(panel.locator('[data-receipt="exp_pending_fields"]')).to_contain_text("已核验探索性计算")
