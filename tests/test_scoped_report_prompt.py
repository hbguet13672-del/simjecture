"""A live scoped report request reaches its independent reviewer with complete data."""

import json
from types import SimpleNamespace

import pytest

from conjecture_solver.research_finalization import ResearchFinalization
from conjecture_solver.research_report_requirements import REPORT_REVIEW_REQUIREMENTS
from conjecture_solver.research_service import put
from conjecture_solver.review_assets import read_asset
from tests.test_goal_exploration import initialize, study


@pytest.mark.parametrize("large", [False, True])
def test_scoped_report_prompt_preserves_scope_and_retrievable_packet(tmp_path, large):
    service = study.__wrapped__(tmp_path)
    initialize(service)
    (service.work / "RESULTS.md").write_text(
        "Bounded observations; original goal remains unresolved."
    )
    request = service.assess_report(target="spatial")
    frozen = (service.root / request["packet"]).parent
    packet = json.loads((frozen / "packet.json").read_text())
    if large:
        packet["raw_measurements"] = "A complete recorded measurement.\n" * 12000
        put(frozen / "packet.json", packet)
    prompt = ResearchFinalization._report_review_prompt(
        SimpleNamespace(root=service.root), frozen, 60
    )
    assert "bounded findings for this decomposition node" in prompt
    assert "cannot establish resolution of the original root goal" in prompt
    assert REPORT_REVIEW_REQUIREMENTS in prompt
    assert "decision='accepted' or 'needs_revision'" in prompt
    assert '"enum": ["accepted", "needs_revision"]' in prompt
    view = json.loads(prompt.rsplit("\n", 1)[1])
    if large:
        reference = view["packet_reference"]
        decoded = read_asset(service.root, reference["sha256"], json_path="review_target")
        assert json.loads(decoded["content"]) == packet["review_target"]
        assert reference["bytes"] > 128 * 1024
    else:
        assert view["review_target"]["node"]["id"] == "spatial"
    assert not service._all("reviews") and not service._all("commitments")
