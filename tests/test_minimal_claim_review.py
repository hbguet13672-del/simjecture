"""Core scientific verdicts remain strict while optional planning scores cannot gate them."""

import argparse
import json

import pytest

from conjecture_solver.research_service import ResearchService, ResearchVerdict, fingerprint
from conjecture_solver.research_supervisor import ResearchSupervisor, research_review_prompt
from conjecture_solver.review_assets import packet_view
from tests.test_research_service import completed


def study(tmp_path):
    service = ResearchService.create(
        tmp_path / "study",
        "The recorded arithmetic result equals four.",
        completion_policy="answer",
        wall_seconds=300,
        execution_backend="process-cooperative",
    )
    (service.work / "calc.py").write_text(
        "from pathlib import Path\nPath('result.json').write_text('{\"value\":4}')\n"
    )
    return service


def request(service):
    record = completed(service)
    return service.review(
        [record["id"]],
        "The recorded calculation returns four.",
        challenge={
            "strategy": "Exhaustive finite-domain calculation",
            "experiments": [record["id"]],
            "outcome": "The only specified arithmetic case gives four",
        },
    )


def verdict(**updates):
    return dict(
        dict(
            claim_id="root",
            decision="approved",
            disposition="supported",
            rationale="The submitted source and recorded result establish the finite case.",
            evidence_gaps=[],
            next_test=None,
        ),
        **updates,
    )


def test_large_indexed_packet_keeps_execution_policy_and_minimal_verdict_schema(tmp_path):
    packet = dict(
        target_claim={"id": "root", "statement": "Question " * 8000},
        sources="A recorded source\n" * 20000,
        workflow_policy="science_first",
    )
    view = packet_view(tmp_path, packet)
    assert view["workflow_policy"] == "science_first" and "packet_reference" in view
    prompt = research_review_prompt(view)
    schema = json.loads(prompt.split("schema:\n", 1)[1].split("\nPACKET:\n", 1)[0])
    assert set(schema["properties"]) == set(ResearchVerdict.model_fields) - {
        "research_support",
        "criterion_scores",
        "knowledge_assessments",
        "next_test_metrics",
    }
    assert "$defs" not in schema
    validator = pytest.importorskip("jsonschema").Draft202012Validator(schema)
    assert not list(validator.iter_errors(verdict()))
    assert list(validator.iter_errors(verdict(disposition="unresolved")))
    assert list(validator.iter_errors(verdict(evidence_gaps=["A blocking numerical gap"])))


def test_optional_invalid_scores_do_not_reject_a_valid_scientific_verdict(tmp_path):
    service = study(tmp_path)
    row = request(service)
    raw = verdict(
        research_support={"malformed": "annotation"},
        knowledge_assessments=[{"contribution": "not_supplied"}],
        criterion_scores={"unrequested": {"evidence_refs": ["exp_other"]}},
    )
    before = json.dumps(raw, sort_keys=True)
    result = service.record_verdict(
        row["id"], raw, packet_sha256=fingerprint(service.packet(service.review_body(row)))
    )
    assert result["original_disposition"] == "supported"
    assert json.dumps(raw, sort_keys=True) == before
    saved = service._read("reviews", row["id"])["verdict"]
    assert "research_support" not in saved and "knowledge_assessments" not in saved


@pytest.mark.parametrize(
    "change",
    [
        {"claim_id": "some_other_claim"},
        {"disposition": "unresolved"},
        {"evidence_gaps": ["The equations or numerical result remain unchecked"]},
    ],
)
def test_core_scientific_errors_still_reject_approval(tmp_path, change):
    service = study(tmp_path)
    row = request(service)
    with pytest.raises(ValueError):
        service.record_verdict(
            row["id"],
            verdict(**change),
            packet_sha256=fingerprint(service.packet(service.review_body(row))),
        )
    assert service._read("reviews", row["id"])["status"] == "queued"


def test_retry_receives_actual_validation_feedback_without_changing_its_scientific_decision(
    tmp_path, monkeypatch
):
    service = study(tmp_path)
    instructions = tmp_path / "instructions.txt"
    instructions.write_text("Assess the recorded arithmetic within its finite scope.")
    sup = ResearchSupervisor(
        argparse.Namespace(
            campaign=service.root,
            state_dir=service.root / "supervisor",
            wall_seconds=300,
            instructions_file=instructions,
            backend="codex",
            model="test",
            judge_model="test",
            turn_seconds=60,
            director_enabled=False,
        )
    )
    row = request(sup.service)
    calls = []

    def launch(directory, prompt, **kwargs):
        calls.append(prompt)
        if len(calls) == 1:
            answer = verdict(disposition="unresolved")
        else:
            assert "previous response failed native validation" in prompt
            answer = verdict(
                decision="needs_revision",
                disposition="unresolved",
                evidence_gaps=["The submitted control needs a scientific check"],
                next_test="Check the actual numerical reference and report its discrepancy",
            )
        (directory / "response.json").write_text(
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {"type": "agent_message", "text": json.dumps(answer)},
                }
            )
            + "\n"
            + json.dumps({"type": "turn.completed", "usage": {}})
            + "\n"
        )
        return 0

    monkeypatch.setattr(sup, "launch", launch)
    sup.process_reviews()
    assert len(calls) == 2
    saved = sup.service._read("reviews", row["id"])
    assert saved["status"] == "resolved" and saved["verdict"]["decision"] == "needs_revision"
