"""Batching preserves complete-source, actual-delivery and interpretation gates."""

import hashlib
import json

import pytest

from conjecture_solver.research_service import put
from conjecture_solver.review_assets import freeze_file, shorten_review_pages
from conjecture_solver.review_reading import MANIFEST, ReadingGate


def inventory(tmp_path, texts):
    root = tmp_path / "study"
    root.mkdir()
    invocation = root / "invocation"
    invocation.mkdir()
    entries = []
    for index, text in enumerate(texts):
        source = root / f"source-{index}.txt"
        source.write_text(text)
        reference = freeze_file(root, source)
        entries.append(dict(sha256=reference["sha256"], reference=reference,
                            mode="text", aliases=[source.name]))
    put(invocation / MANIFEST, dict(review_root=str(root), entries=entries))
    identity = hashlib.sha256((invocation / MANIFEST).read_bytes()).hexdigest()
    return ReadingGate(root, invocation, identity)


def notes(gate):
    return [dict(sha256=digest,
                 finding="The complete source records a scoped physical measurement.",
                 relevance="Its stated conditions constrain the original causal question.")
            for digest in gate.entries]


def test_large_source_and_separate_sources_arrive_in_one_verified_batch(tmp_path):
    gate = inventory(tmp_path, ["前沿位置\n" * 18000, "Independent boundary control."])
    batch = gate.next_batch(max_bytes=400000)
    assert len(batch["pages"]) > 3
    assert {p["sha256"] for p in batch["pages"]} == set(gate.entries)
    assert not gate.progress["sources"]  # Returning bytes is not model delivery.
    with pytest.raises(ValueError, match="complete source"):
        gate.notes(notes(gate))
    gate.delivered(batch)
    assert all(gate.fully_delivered(digest) for digest in gate.entries)
    assert not gate.status()["complete"]
    assert gate.notes(notes(gate))["complete"]
    assert gate.require_complete()["complete"]


def test_partial_source_rejects_entire_note_batch_and_continues_exactly(tmp_path):
    gate = inventory(tmp_path, ["Short complete observation.", "x" * 90000])
    batch = gate.next_batch(max_bytes=1024)
    gate.delivered(batch)
    first, second = gate.entries
    assert gate.fully_delivered(first) and not gate.fully_delivered(second)
    with pytest.raises(ValueError, match="complete source"):
        gate.notes(notes(gate))
    assert not any(row.get("note") for row in gate.progress["sources"].values())
    continuation = gate.next_batch(max_bytes=100000)
    assert continuation["needs_interpretation"][0]["sha256"] == first
    previous_end = gate.progress["sources"][second]["ranges"][0][1]
    assert continuation["pages"][0]["offset"] == previous_end
    gate.delivered(continuation)
    assert gate.notes(notes(gate))["complete"]


def test_context_recovery_never_counts_undelivered_batch_suffixes(tmp_path):
    gate = inventory(tmp_path, ["a" * 10000, "b" * 12000])
    messages = [dict(role="tool", content=json.dumps(gate.next_batch()))]
    assert shorten_review_pages(messages) == 2
    shortened = json.loads(messages[0]["content"])
    gate.delivered(shortened)
    assert all(row["ranges"] == [[0, 2048]] for row in gate.progress["sources"].values())
    assert not any(gate.fully_delivered(key) for key in gate.entries)
    remaining = gate.next_batch()
    assert all(page["offset"] == 2048 for page in remaining["pages"])
    gate.delivered(remaining)
    assert gate.notes(notes(gate))["complete"]


def test_nested_forged_bytes_and_duplicate_notes_are_rejected(tmp_path):
    gate = inventory(tmp_path, ["Original complete source."])
    forged = gate.next_batch()
    forged["pages"][0]["content"] = "Changed complete source!"
    forged["pages"][0]["bytes"] = len(forged["pages"][0]["content"].encode())
    with pytest.raises(ValueError, match="differs from"):
        gate.delivered(forged)
    assert not gate.progress["sources"]
    gate.delivered(gate.next_batch())
    with pytest.raises(ValueError, match="distinct"):
        gate.notes(notes(gate) * 2)
    assert not gate.status()["complete"]


def test_context_compaction_only_replaces_fully_interpreted_sources(tmp_path):
    gate = inventory(tmp_path, ["First measured trajectory." * 300,
                                "Second still unqualified control." * 300])
    batch = gate.next_batch()
    messages = [dict(role="tool", content=json.dumps(batch))]
    gate.delivered(batch)
    gate.notes(notes(gate)[:1])
    first, second = gate.entries
    assert gate.compact_interpreted(messages) == 1
    pages = json.loads(messages[0]["content"])["pages"]
    assert pages[0]["sha256"] == first and "content" not in pages[0]
    assert pages[0]["reviewer_note"]["finding"] == notes(gate)[0]["finding"]
    from pathlib import Path

    assert Path(pages[0]["delivered_message_archive"]).read_text() == json.dumps(batch)
    assert pages[1]["sha256"] == second and "content" in pages[1]
    assert gate.fully_delivered(second) and not gate.status()["complete"]
    assert gate.compact_interpreted(messages) == 0


@pytest.mark.parametrize("arguments", [
    dict(max_bytes=0), dict(max_bytes=True), dict(max_bytes=1048577),
    dict(max_sources=0), dict(max_sources=True), dict(max_sources=65),
])
def test_batch_resource_limits_are_enforced(tmp_path, arguments):
    gate = inventory(tmp_path, ["A complete source."])
    with pytest.raises(ValueError, match="bytes and"):
        gate.next_batch(**arguments)


def test_batch_image_still_requires_visual_delivery(tmp_path):
    from PIL import Image

    gate = inventory(tmp_path, ["Complete preceding source."])
    picture = gate.root / "image.png"
    Image.new("RGB", (5, 5), "white").save(picture)
    reference = freeze_file(gate.root, picture)
    data = json.loads((gate.invocation / MANIFEST).read_text())
    data["entries"].append(dict(sha256=reference["sha256"], reference=reference,
                                mode="image", aliases=["image.png"]))
    put(gate.invocation / MANIFEST, data)
    gate = ReadingGate(gate.root, gate.invocation)
    gate.delivered(gate.next_batch())
    gate.notes(notes(gate)[:1])
    image = gate.next_batch()
    assert image["view"] == "image"
    gate.delivered(image)
    with pytest.raises(ValueError, match="complete source"):
        gate.notes(notes(gate)[1:])
    gate.image_delivered(image["sha256"])
    assert gate.notes(notes(gate)[1:])["complete"]


def test_native_reviewer_receives_every_batch_source_before_noting(tmp_path, monkeypatch):
    import httpx
    import smolagents.models
    from openai import OpenAI

    from conjecture_solver import workspace_agent as wa
    from tests.test_workspace_protocol import response

    gate = inventory(tmp_path, ["Measured front trajectory.", "Independent numerical control."])
    requests = []

    def provider(request):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            assert "read_required_material_batch" in body["messages"][0]["content"]
            message = response(("read", "read_required_material_batch", {}))
        elif len(requests) == 2:
            delivered = json.loads(body["messages"][-1]["content"])
            assert {page["sha256"] for page in delivered["pages"]} == set(gate.entries)
            assert all("content" in p for p in delivered["pages"])
            message = response(("notes", "review_material_notes", dict(records=notes(gate))))
        else:
            message = response(text='{"decision":"continue"}')
        return httpx.Response(200, json=dict(
            id="test", created=0, model="local", object="chat.completion",
            choices=[dict(index=0, message=message, finish_reason="stop")],
            usage=dict(prompt_tokens=10, completion_tokens=5),
        ))

    monkeypatch.setattr(smolagents.models.OpenAIServerModel, "create_client", lambda self: OpenAI(
        **self.client_kwargs, http_client=httpx.Client(transport=httpx.MockTransport(provider))))
    result = wa.run_agent("Read every source before deciding", gate.invocation,
                          dict(model="local", base_url="http://127.0.0.1:1"), judge=True,
                          review_root=gate.root,
                          required_reading_manifest=gate.invocation / MANIFEST,
                          required_reading_sha256=gate.identity, wall_seconds=30)
    assert json.loads(result)["decision"] == "continue" and len(requests) == 3
    assert ReadingGate(gate.root, gate.invocation, gate.identity).require_complete()["complete"]
