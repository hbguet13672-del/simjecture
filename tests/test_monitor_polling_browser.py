"""Finished studies poll less often and resumed studies return to live updates."""

# Imported fixtures are discovered by pytest under these names.
# ruff: noqa: F811
from conjecture_solver.research_service import put
from tests.test_exploration_browser import site, ui  # noqa: F401
from tests.test_research_notebook import receipt, service


def test_finished_monitor_reduces_requests_and_resumes_live_polling(site, ui, tmp_path):
    base, app, _, _ = site
    study = service(tmp_path / "polling")
    receipt(study)
    (study.root / "supervisor").mkdir()
    state_file = study.root / "supervisor/state.json"
    put(state_file, {"status": "completed"})
    token = app.registry.register(study.root)
    page, expect = ui
    requests = []
    page.on("request", lambda r: requests.append(r.url)
            if "/api/snapshot?campaign=" + token in r.url else None)
    page.clock.install()
    page.goto(f"{base}/monitor?campaign={token}")
    expect(page.locator("#execution-list > *")).to_have_count(1)
    assert len(requests) == 1
    page.clock.fast_forward(5000)
    page.evaluate("poll()")
    assert len(requests) == 1

    receipt(study, "exp_after_resume")
    put(state_file, {"status": "running", "round": 2})
    page.clock.fast_forward(30000)
    page.evaluate("poll()")
    expect(page.locator("#execution-list > *")).to_have_count(2)
    page.wait_for_function("() => !state.pollInFlight")
    after_resume = len(requests)
    page.clock.fast_forward(2000)
    page.evaluate("poll()")
    page.wait_for_function("() => !state.pollInFlight")
    assert len(requests) > after_resume
