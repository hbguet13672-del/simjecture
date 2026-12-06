"""Clicking real propositions switches evidence and retains claim-specific reader state."""

# Pytest discovers imported fixtures by their names.
# ruff: noqa: F811
import os
import time
from pathlib import Path

from conjecture_solver.research_service import put
from conjecture_solver.web.workspace import load
from tests.test_claim_exploration import claims
from tests.test_exploration_browser import site, ui  # noqa: F401
from tests.test_research_service import completed


def test_monitor_claim_graph_and_tree_selector_show_only_the_selected_claim(site, ui, tmp_path):
    s, repair, original, repaired, analysis = claims(tmp_path, completion_policy="answer")
    base, app, _, _ = site
    token = app.registry.register(s.root)
    payload = app.campaign_snapshot(token)
    assert "exploration" not in payload
    assert set(payload["explorations_by_claim"]) == {"root", repair["id"]}
    page, expect = ui
    page.goto(f"{base}/monitor?campaign={token}")
    inspector = page.locator("#claim-inspector .claim-exploration-inspector")
    expect(inspector).to_contain_text(original["id"])
    expect(inspector.locator(".exploration-heading")).to_contain_text("Recorded experiments 1")
    expect(inspector).not_to_contain_text(repaired["id"])
    page.locator(f'.graph-node[data-node-id="{repair["id"]}"]').click()
    expect(inspector).to_contain_text(repair["statement"])
    expect(inspector).to_contain_text(repaired["id"])
    expect(inspector).to_contain_text(analysis["id"])
    expect(inspector).not_to_contain_text(original["id"])
    page.locator("#view-exploration").click()
    panel = page.locator("#monitor-exploration")
    tree = panel.locator(".exploration-tree")
    expect(panel.locator(f'[data-claim-choice="{repair["id"]}"]')).to_have_attribute(
        "aria-pressed", "true"
    )
    tree.locator(f'[data-exploration-node="experiment:{analysis["id"]}"] > button').click()
    panel.locator('[data-claim-choice="root"]').click()
    expect(tree).to_contain_text(original["id"])
    expect(tree).not_to_contain_text(repaired["id"])
    panel.locator(f'[data-claim-choice="{repair["id"]}"]').click()
    expect(tree).to_have_attribute("data-selected-node", "experiment:" + analysis["id"])
    # Re-rendering the same snapshot exercises the normal monitor polling path.
    page.evaluate("renderSnapshot(true)")
    expect(tree).to_have_attribute("data-selected-node", "experiment:" + analysis["id"])
    expect(tree).not_to_contain_text(original["id"])
    page.evaluate("SimjectureI18n.setLanguage('zh-CN')")
    expect(panel).to_contain_text("点击命题，查看该命题的探索、实验和审查记录")
    screenshot_dir = os.environ.get("SIMJECTURE_TEST_SCREENSHOT_DIR")
    if screenshot_dir:
        destination = Path(screenshot_dir)
        destination.mkdir(parents=True, exist_ok=True)
        panel.screenshot(path=str(destination / "claim-exploration-monitor.png"))
    page.set_viewport_size({"width": 390, "height": 780})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_workspace_retains_claim_selection_when_study_evidence_updates(site, ui, tmp_path):
    s, repair, original, repaired, _ = claims(tmp_path)
    base, app, project, _ = site
    token = app.registry.register(s.root)
    project_path = app.workspace.directory(project) / "project.json"
    record = load(project_path)
    record.update(
        brief_launched=token,
        studies=[
            dict(
                campaign=token,
                campaign_id="claim-owned",
                question=s.manifest["hypothesis"],
                path=str(s.root),
            )
        ],
    )
    put(project_path, record)
    (s.root / "supervisor").mkdir(exist_ok=True)
    put(s.root / "supervisor/state.json", {"status": "paused", "deadline": time.time() + 300})
    page, expect = ui
    page.goto(f"{base}/workspace#project={project}&view=autonomous&study={token}")
    panel = page.locator(f'#study-runs [data-claim-selection-key="{token}"]')
    expect(panel.locator(".claim-exploration-choices")).to_have_css("display", "flex")
    assert panel.locator(".claim-exploration-choices").evaluate("""choices => {
        const box = choices.getBoundingClientRect();
        return [...choices.children].every(button =>
            button.getBoundingClientRect().right <= box.right + 1);
    }""")
    panel.locator(f'[data-claim-choice="{repair["id"]}"]').click()
    tree = panel.locator(".exploration-tree")
    tree.locator(f'[data-exploration-node="experiment:{repaired["id"]}"] > button').click()
    expect(tree).not_to_contain_text(original["id"])
    # A genuine study-state change causes a card rebuild, as new evidence would.
    put(
        s.root / "supervisor/state.json",
        {"status": "paused", "round": 3, "deadline": time.time() + 300},
    )
    page.evaluate("state.studyRevision = ''; renderStudies()")
    expect(panel).to_have_attribute("data-selected-claim", repair["id"])
    expect(tree).to_have_attribute("data-selected-node", "experiment:" + repaired["id"])
    expect(tree).not_to_contain_text(original["id"])
    panel.locator('[data-claim-choice="root"]').click()
    expect(tree).to_contain_text(original["id"])
    expect(tree).not_to_contain_text(repaired["id"])


def test_experiment_cards_show_scientific_titles_and_localized_legacy_names(site, ui, tmp_path):
    s, repair, _, repaired, analysis = claims(tmp_path, completion_policy="answer")
    titled = completed(
        s, args=["named-analysis"], title="Compare retained data at matched conditions",
        parent_experiment=repaired["id"], purpose="diagnostic", stage="exploration",
        key="internal-retry-04",
    )
    base, app, _, _ = site
    token = app.registry.register(s.root)
    page, expect = ui
    page.goto(f"{base}/monitor?campaign={token}")
    page.locator("#view-exploration").click()
    panel = page.locator("#monitor-exploration")
    panel.locator(f'[data-claim-choice="{repair["id"]}"]').click()
    tree = panel.locator(".exploration-tree")
    card = tree.locator(f'[data-exploration-node="experiment:{titled["id"]}"] > button')
    expect(card.locator("strong")).to_have_text(titled["title"])
    expect(card).not_to_contain_text("calc.py")
    expect(card).not_to_contain_text("internal-retry-04")
    legacy = tree.locator(f'[data-exploration-node="experiment:{analysis["id"]}"] > button')
    expect(legacy.locator("strong")).to_have_text("Data analysis 3")
    page.evaluate("SimjectureI18n.setLanguage('zh-CN')")
    expect(legacy.locator("strong")).to_have_text("数据分析 3")
    expect(card.locator("strong")).to_have_text(titled["title"])
    card.click()
    details = tree.locator(f'[data-inspector-node="experiment:{titled["id"]}"]')
    details.get_by_text("执行信息", exact=True).click()
    expect(details).to_contain_text("calc.py")
    expect(details).to_contain_text("internal-retry-04")
    screenshot_dir = os.environ.get("SIMJECTURE_TEST_SCREENSHOT_DIR")
    if screenshot_dir:
        destination = Path(screenshot_dir)
        destination.mkdir(parents=True, exist_ok=True)
        panel.screenshot(path=str(destination / "claim-experiment-titles.png"))


def test_operator_can_switch_structure_and_agent_map_keeps_grouped_receipts(site, ui, tmp_path):
    s, _, original, _, _ = claims(tmp_path, completion_policy="answer")
    s.exploration_map(
        mode="macro", rationale="A macro question and its test",
        nodes=[dict(id="mechanism", title="Separate the candidate mechanisms", kind="subproblem"),
               dict(id="test", parent="mechanism", title="Compare the original arithmetic case",
                    experiments=[original["id"]])],
    )
    base, app, _, _ = site
    token = app.registry.register(s.root)
    page, expect = ui
    page.goto(f"{base}/monitor?campaign={token}")
    page.locator("#view-exploration").click()
    tree = page.locator("#monitor-exploration .exploration-tree")
    expect(tree.locator(".exploration-heading h3")).to_have_text("Exploration tree")
    choice = tree.locator("[data-structure-preference]")
    expect(choice).to_have_value("auto")
    expect(tree.locator("[data-exploration-node]")).to_have_count(3)
    choice.select_option("brief")
    expect(choice).to_have_value("brief")
    expect(tree.locator(".exploration-heading h3")).to_have_text("Brief exploration map")
    expect(tree.locator("[data-exploration-node]")).to_have_count(2)
    assert s.exploration_map()["structure"] == "brief"
    page.reload()
    page.locator("#view-exploration").click()
    expect(choice).to_have_value("brief")
    choice.select_option("auto")
    expect(tree.locator("[data-exploration-node]")).to_have_count(3)
    assert s.exploration_map()["structure"] == "auto"
