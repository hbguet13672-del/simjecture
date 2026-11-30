from conjecture_solver.research_continuation import steering, submit
from conjecture_solver.research_harness import Journal
from conjecture_solver.research_maintenance import migrate_steering, notices
from conjecture_solver.research_service import ResearchService


def test_engineering_migration_preserves_real_intervention_and_scientific_history(tmp_path):
    service = ResearchService.create(
        tmp_path / "study", "Discriminate the physical mechanisms",
        wall_seconds=360, completion_policy="explore",
    )
    maintenance = submit(service.root, "The engineering agent repaired the tool adapter.",
                         mode="intervention", direction="root")
    scientific = submit(
        service.root, "Prioritize the density-gradient mechanism in the next comparison.",
        mode="intervention", direction="root",
    )
    service.explore("respond_intervention", dict(
        intervention=maintenance["id"], decision="adopt",
        reason="Resume the original scientific work after the interface repair",
        next_action="Execute the original recorded comparison",
    ))
    source = service.root / "operator_steering/messages" / (maintenance["id"] + ".json")
    original = source.read_bytes()
    before = Journal(service, "active").snapshot("autonomous_exploration")
    deadline = service.manifest["deadline"]
    assert migrate_steering(service.root, [maintenance["id"]]) == [maintenance["id"]]
    assert [r["id"] for r in steering(service.root)] == [scientific["id"]]
    tree = service.explore("tree")
    assert [r["id"] for r in tree["interventions"]] == [scientific["id"]]
    assert all(e.get("record_id") != maintenance["id"] for e in tree["events"])
    assert Journal(service, "active").snapshot("autonomous_exploration") == before
    saved = service.root / notices(service.root)[0]["original_record"]
    assert saved.read_bytes() == original
    assert service.manifest["deadline"] == deadline
