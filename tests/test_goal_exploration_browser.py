# Pytest discovers these imported fixtures under the same names as test parameters.
# ruff: noqa: F811
import os
from pathlib import Path

from tests.test_exploration_browser import site, ui  # noqa: F401
from tests.test_goal_exploration import initialize, scientific_run
from tests.test_goal_exploration import study as goal_study  # noqa: F401


def test_monitor_switches_to_review_support_without_optional_comparable_goals(
    site, ui, tmp_path, monkeypatch
):
    from tests.test_goal_exploration import study

    base, app, _, _ = site
    studies = [study.__wrapped__(tmp_path / name) for name in ["first", "second"]]
    for item in studies:
        initialize(item)
    tokens = [app.registry.register(item.root) for item in studies]
    original_snapshot = app.campaign_snapshot

    def snapshot(token):
        payload = original_snapshot(token)
        title = "First study tree" if token == tokens[0] else "Second study tree"
        payload["snapshot"]["identity"]["hypothesis"] = title
        tree = payload["exploration"]
        next(node for node in tree["nodes"] if node["id"] == tree["root"])["title"] = title
        if token == tokens[1]:
            # A claim reviewer can omit this optional list in its stored profile.
            tree["free_exploration"]["completion"] = dict(
                available=True,
                provisional_score=0,
                reviewed_score=50,
                criteria=[],
                research_support=dict(
                    main_proposition=title,
                    reviewed=dict(
                        main_support=dict(support=0.0),
                        main_refutation=dict(support=1.0),
                        evidence_adequacy=0.99,
                        strongest_conclusion="Finite claim falsified",
                    ),
                ),
            )
        # Both API representations now carry the same deliberately replaced root view.
        payload["explorations_by_claim"]["root"] = tree
        return payload

    monkeypatch.setattr(app, "campaign_snapshot", snapshot)
    page, expect = ui
    page.goto(f"{base}/monitor?campaign={tokens[0]}")
    tree = page.locator("#monitor-exploration")
    expect(tree).to_contain_text("First study tree")
    page.locator("#campaign-select").select_option(tokens[1])
    expect(tree).to_contain_text("Second study tree")
    expect(tree).not_to_contain_text("First study tree")
    expect(page.locator("#root-hypothesis")).to_contain_text("Second study tree")
    expect(tree.locator('[data-research-support="reviewed"]')).to_contain_text(
        "Finite claim falsified"
    )


def test_failed_tree_render_clears_other_study_and_retries_identical_payload(site, ui, goal_study):
    base, app, _, _ = site
    initialize(goal_study)
    token = app.registry.register(goal_study.root)
    page, expect = ui
    page.goto(f"{base}/monitor?campaign={token}")
    expect(page.locator("#monitor-exploration")).to_contain_text("Identify the decay mechanism")
    tree = app.campaign_snapshot(token)["exploration"]
    next(node for node in tree["nodes"] if node["id"] == tree["root"])["title"] = (
        "Replacement study tree"
    )
    outcome = page.evaluate(
        """tree => {
        const host = document.getElementById('monitor-exploration');
        const text = SimjectureI18n.text;
        SimjectureI18n.text = () => { throw new Error('Transient render failure'); };
        let failure;
        try { ExplorationTree.render(host, tree, {key:'replacement'}); }
        catch (error) { failure = error.message; }
        finally { SimjectureI18n.text = text; }
        const afterFailure = host.textContent;
        ExplorationTree.render(host, tree, {key:'replacement'});
        return {failure, afterFailure, afterRetry:host.textContent};
    }""",
        tree,
    )
    assert outcome["failure"] == "Transient render failure"
    assert "Identify the decay mechanism" not in outcome["afterFailure"]
    assert "Replacement study tree" in outcome["afterRetry"]


def test_macro_structure_budget_and_unanswered_status_are_visible_in_both_languages(
    site, ui, goal_study
):
    base, app, _, _ = site
    initialize(goal_study)
    scientific_run(goal_study)
    token = app.registry.register(goal_study.root)
    page, expect = ui
    page.goto(f"{base}/monitor?campaign={token}")
    panel = page.locator('#monitor-exploration [data-goal-search="true"]')
    expect(panel).to_be_visible()
    expect(panel).to_contain_text("The original question remains unresolved")
    expect(panel).to_contain_text("1 / 64")
    tree = page.locator("#monitor-exploration")
    expect(tree.locator('[data-exploration-node="macro:spatial"]')).to_be_visible()
    expect(tree.locator('[data-exploration-node="macro:limits"]')).to_be_visible()
    tree.locator('[data-exploration-node="macro:spatial"] > button').click()
    details = tree.locator('[data-inspector-node="macro:spatial"]')
    expect(details).to_contain_text("Discriminate the rival decay mechanisms")
    expect(details.get_by_role("button", name="Guide this direction")).to_have_count(0)
    page.evaluate("SimjectureI18n.setLanguage('zh-CN')")
    expect(panel).to_contain_text("原始问题仍未解决")
    expect(panel).to_contain_text("给定问题下的自由探索")
    screenshot_dir = os.environ.get("SIMJECTURE_TEST_SCREENSHOT_DIR")
    if screenshot_dir:
        destination = Path(screenshot_dir)
        destination.mkdir(parents=True, exist_ok=True)
        tree.screenshot(path=str(destination / "goal-exploration-desktop.png"))
    page.set_viewport_size({"width": 390, "height": 780})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    if screenshot_dir:
        page.screenshot(
            path=str(Path(screenshot_dir) / "goal-exploration-mobile.png"), full_page=True
        )


def test_goal_completion_and_jump_review_are_visible_in_both_languages(site, ui, tmp_path):
    from tests.test_goal_progress_jumps import jump_study, launch

    s = jump_study.__wrapped__(tmp_path)
    record, _ = launch(s)
    from tests.test_goal_progress_jumps import support_profile

    s.explore("score_goal", {"research_support": support_profile(record["id"])})
    s.explore(
        "score_goal",
        {
            "criterion_scores": {
                "observable": dict(
                    completion=0.5,
                    evidence_refs=[record["id"]],
                    finding="One measured scalar",
                    remaining=["Mechanism gap"],
                )
            }
        },
    )
    base, app, _, _ = site
    token = app.registry.register(s.root)
    page, expect = ui
    page.goto(f"{base}/monitor?campaign={token}")
    score = page.locator('[data-goal-completion="true"]')
    expect(score).to_contain_text("Provisional goal completion")
    expect(score).to_contain_text("25 / 100")
    jump = page.locator('[data-jump-execution="true"]')
    expect(jump).to_contain_text("Retrospective review pending")
    page.evaluate("SimjectureI18n.setLanguage('zh-CN')")
    expect(score).to_contain_text("暂定目标完成度")
    expect(score).to_contain_text("独立复查后的目标完成度")
    expect(jump).to_contain_text("等待事后复查")
    support = page.locator('[data-research-support="provisional"]')
    expect(support).to_contain_text("主命题成立的支持度")
    expect(support).to_contain_text("主命题不成立的支持度")
    expect(support).to_contain_text("已建立的同等价值目标支持度")
    expect(support).to_contain_text("80 / 100")
    page.set_viewport_size({"width": 390, "height": 780})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_parallel_proof_panel_links_real_child_without_replacing_original_tree(site, ui, tmp_path):
    from conjecture_solver.research_service import ResearchService, put
    from tests.test_goal_exploration import initialize, scientific_run, study

    s = study.__wrapped__(tmp_path)
    initialize(s)
    scientific_run(s)
    child = ResearchService.create(s.proof_root(), s.manifest["hypothesis"], wall_seconds=120)
    manifest = dict(child.manifest)
    manifest["proof_parent"] = {"root": str(s.root)}
    put(child.root / "research.json", manifest)
    base, app, _, _ = site
    token = app.registry.register(s.root)
    app.registry.refresh()
    # Explicit parent registration is enough to discover its linked child.
    app.registry.register(child.root)
    page, expect = ui
    page.goto(f"{base}/monitor?campaign={token}")
    proof = page.locator('[data-parallel-proof="true"]')
    expect(proof).to_contain_text("Original falsification track")
    expect(proof).to_contain_text("Parallel proof track")
    page.evaluate("SimjectureI18n.setLanguage('zh-CN')")
    expect(proof).to_contain_text("原有证伪过程")
    expect(proof).to_contain_text("并行证明过程")
    assert proof.locator("a").get_attribute("href").startswith("/monitor?campaign=")
    expect(page.locator('[data-exploration-node="macro:spatial"]')).to_be_visible()
