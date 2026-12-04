"""Full-source reading, interpretation and intervention gates; no paid model calls."""

import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from conjecture_solver import global_goal_review as review
from conjecture_solver.research_service import ResearchService, put
from conjecture_solver.review_assets import freeze_file, read_asset
from conjecture_solver.review_reading import MANIFEST, ReadingGate, build_inventory
from tests.test_global_goal_review import fake_reviewer, origin, verdict
from tests.test_global_goal_review import sup as sup


def manifest(tmp_path, text="The measured trajectory constrains the causal interpretation."):
    root = tmp_path / "study"
    root.mkdir()
    invocation = root / "invocation"
    invocation.mkdir()
    source = root / "paper.txt"
    source.write_text(text)
    reference = freeze_file(root, source)
    data = dict(review_root=str(root), entries=[dict(
        sha256=reference["sha256"], reference=reference, mode="text", aliases=["paper.txt"],
    )])
    put(invocation / MANIFEST, data)
    digest = hashlib.sha256((invocation / MANIFEST).read_bytes()).hexdigest()
    return root, invocation, reference, digest


def finish_gate(gate):
    for digest, entry in gate.entries.items():
        assert entry["mode"] == "text"
        offset = 0
        while offset < entry["reference"]["bytes"]:
            page = read_asset(gate.root, digest, offset=offset)
            gate.delivered(page)
            offset += page["bytes"]
        gate.note(digest, "Read the complete source and retained its scoped finding.",
                  "It constrains the original causal test; approval remains independent.")


def test_full_byte_coverage_and_interpretation_are_both_required(tmp_path):
    root, invocation, source, expected = manifest(tmp_path, "x" * 100)
    gate = ReadingGate(root, invocation, expected)
    digest = source["sha256"]
    gate.delivered(read_asset(root, digest, offset=0, max_bytes=40))
    gate.delivered(read_asset(root, digest, offset=60, max_bytes=40))
    with pytest.raises(ValueError, match="complete source"):
        gate.note(digest, "Incomplete interpretation is insufficient.",
                  "The goal remains unresolved.")
    with pytest.raises(ValueError, match="every existing material"):
        gate.require_complete()
    gate.delivered(read_asset(root, digest, offset=40, max_bytes=20))
    assert gate.fully_delivered(digest)
    assert not gate.status()["complete"]
    gate.note(digest, "The entire source has been delivered.", "The goal linkage remains explicit.")
    assert ReadingGate(root, invocation, expected).require_complete()["complete"]


def test_json_selection_hash_and_forged_bytes_are_not_complete_reads(tmp_path):
    root, invocation, source, expected = manifest(tmp_path, '{"a": 1, "b": 2}')
    gate = ReadingGate(root, invocation, expected)
    gate.delivered(read_asset(root, source["sha256"], json_path="a"))
    assert not gate.fully_delivered(source["sha256"])
    page = read_asset(root, source["sha256"])
    page["content"] = page["content"].replace("1", "3")
    with pytest.raises(ValueError, match="differs from"):
        gate.delivered(page)
    put(invocation / MANIFEST, dict(review_root=str(root), entries=[]))
    with pytest.raises(ValueError, match="identity changed"):
        ReadingGate(root, invocation, expected)


def test_inventory_includes_large_text_c_sources_and_archive_data(tmp_path):
    service = ResearchService.create(tmp_path / "study", "Explain the physical discrepancy")
    (service.work / "solver.c").write_text("/* complete source */\n")
    (service.work / "copy.c").write_text("/* complete source */\n")
    (service.work / "large.csv").write_text("0,1,2\n" * 180000)
    (service.work / "credentials.json").write_text('{"api_key":"private"}')
    with tarfile.open(service.work / "data.tar.gz", "w:gz") as archive:
        raw = b"time,position\n1,2\n"
        info = tarfile.TarInfo("nested/result.csv")
        info.size = len(raw)
        archive.addfile(info, io.BytesIO(raw))
    invocation = service.root / "invocation"
    invocation.mkdir()
    data = build_inventory(service.root, invocation, dict(root=service), dict(goal="original"))
    aliases = [alias for e in data["entries"] for alias in e["aliases"]]
    assert "root:research/large.csv" in aliases
    assert "root:research/data.tar.gz!nested/result.csv" in aliases
    sources = [e for e in data["entries"] if "root:research/solver.c" in e["aliases"]]
    assert len(sources) == 1 and "root:research/copy.c" in sources[0]["aliases"]
    assert not any("credentials.json" in alias for alias in aliases)
    assert any(e["path"].endswith("credentials.json") for e in data["exclusions"])


def test_unsupported_binary_is_a_blocker_not_an_inspected_hash(tmp_path):
    service = ResearchService.create(tmp_path / "study", "An actual scientific question")
    (service.work / "observations.dat").write_bytes(b"\x00\x01scientific binary")
    invocation = service.root / "invocation"
    invocation.mkdir()
    build_inventory(service.root, invocation, dict(root=service), {})
    gate = ReadingGate(service.root, invocation)
    assert gate.status()["blocked_count"] == 1
    with pytest.raises(ValueError, match="every existing material"):
        gate.require_complete()


@pytest.mark.parametrize("missing", [False, True])
def test_missing_or_changed_bound_input_blocks_full_reading(tmp_path, missing):
    service = ResearchService.create(tmp_path / "study", "Explain the physical discrepancy")
    identifier = "exp_" + "a" * 16
    workspace = service.root / "experiments" / identifier / "workspace"
    workspace.mkdir(parents=True)
    if not missing:
        (workspace / "input.txt").write_text("Changed source after the experiment")
    put(service.root / "experiments" / (identifier + ".json"), dict(
        id=identifier, status="succeeded", binding=dict(inputs={"input.txt": "0" * 64}),
    ))
    invocation = service.root / "invocation"
    invocation.mkdir()
    build_inventory(service.root, invocation, dict(root=service), {})
    gate = ReadingGate(service.root, invocation)
    assert gate.status()["blocked_count"] == 1
    expected = "unavailable" if missing else "identity changed"
    assert expected in gate.status()["blockers"][0]["reason"]


def test_scientific_symlink_is_not_silently_excluded(tmp_path):
    service = ResearchService.create(tmp_path / "study", "Explain the physical discrepancy")
    source = tmp_path / "measurements.csv"
    source.write_text("time,position\n1,2\n")
    (service.work / "linked.csv").symlink_to(source)
    invocation = service.root / "invocation"
    invocation.mkdir()
    build_inventory(service.root, invocation, dict(root=service), {})
    assert ReadingGate(service.root, invocation).status()["blocked_count"] == 1


def test_all_animated_image_frames_are_required(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    service = ResearchService.create(tmp_path / "study", "Explain the physical discrepancy")
    frames = [Image.new("RGB", (5, 5), color) for color in ("red", "blue")]
    frames[0].save(service.work / "trajectory.gif", save_all=True, append_images=frames[1:])
    invocation = service.root / "invocation"
    invocation.mkdir()
    data = build_inventory(service.root, invocation, dict(root=service), {})
    images = [e for e in data["entries"] if e["mode"] == "image"]
    assert len(images) == 2
    assert {e["aliases"][0] for e in images} == {
        "root:research/trajectory.gif!frame-0.png", "root:research/trajectory.gif!frame-1.png",
    }


def test_pdf_fallback_renders_every_page_even_without_extractable_text(tmp_path, monkeypatch):
    pypdf = pytest.importorskip("pypdf")
    pytest.importorskip("pypdfium2")
    service = ResearchService.create(tmp_path / "study", "Explain the physical discrepancy")
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.add_blank_page(width=150, height=100)
    writer.write(service.work / "paper.pdf")
    monkeypatch.setattr("conjecture_solver.review_reading.shutil.which", lambda _: None)
    invocation = service.root / "invocation"
    invocation.mkdir()
    data = build_inventory(service.root, invocation, dict(root=service), {})
    assert not any(e["mode"] == "blocked" for e in data["entries"])
    assert len([e for e in data["entries"] if e["mode"] == "image"]) == 2


def test_host_rejects_all_decisions_until_full_reading(sup, monkeypatch):
    review.configure(sup.service, dict(require_full_read=True))
    fake_reviewer(sup, monkeypatch, verdict())
    assert not sup.global_review_tick(now=origin(sup) + 3600, background=False)
    state = review.read(review.folder(sup.service) / "state.json")
    assert "Read every existing material" in state["last_error"]
    assert not (review.folder(sup.service) / "latest.json").exists()
    assert not review.active_plan(sup.service)


def test_host_accepts_only_after_reading_the_same_frozen_inventory(sup, monkeypatch):
    review.configure(sup.service, dict(require_full_read=True))

    def complete():
        pending = review.read(review.folder(sup.service) / "state.json")["pending"]
        body = review.read(Path(pending["directory"]) / "packet.json")
        gate = ReadingGate(sup.root, pending["directory"], body["required_reading"]["sha256"])
        finish_gate(gate)
        assert gate.require_complete()["complete"]
        return verdict()

    fake_reviewer(sup, monkeypatch, complete)
    assert sup.global_review_tick(now=origin(sup) + 3600, background=False)
    assert review.read(review.folder(sup.service) / "latest.json")["status"] == "applied"


def test_reviewer_cannot_return_early_before_reading(tmp_path, monkeypatch):
    import httpx
    pytest.importorskip("smolagents")
    import smolagents.models
    from openai import OpenAI

    from conjecture_solver import workspace_agent as wa
    from tests.test_workspace_protocol import response

    root, invocation, reference, expected = manifest(tmp_path)
    sent = []

    def provider(request):
        body = json.loads(request.content)
        sent.append(body)
        if len(sent) == 1:
            message = response(text='{"decision":"continue"}')
        elif len(sent) == 2:
            assert "No decision is accepted" in body["messages"][-1]["content"]
            message = response(("read", "read_required_material", {}))
        elif len(sent) == 3:
            message = response(("note", "review_material_note", dict(
                sha256=reference["sha256"], finding="The trajectory constrains causal inference.",
                relevance="It connects the measured history to the original physical question.",
            )))
        else:
            message = response(text='{"decision":"continue"}')
        return httpx.Response(200, json=dict(
            id="test", created=0, model="local", object="chat.completion",
            choices=[dict(index=0, message=message, finish_reason="stop")],
            usage=dict(prompt_tokens=10, completion_tokens=5),
        ))

    monkeypatch.setattr(smolagents.models.OpenAIServerModel, "create_client", lambda self: OpenAI(
        **self.client_kwargs, http_client=httpx.Client(transport=httpx.MockTransport(provider))))
    value = wa.run_agent("Read every source then decide", invocation,
                         dict(model="local", base_url="http://127.0.0.1:1"), judge=True,
                         review_root=root, required_reading_manifest=invocation / MANIFEST,
                         required_reading_sha256=expected, wall_seconds=30)
    assert json.loads(value)["decision"] == "continue" and len(sent) == 4
    assert ReadingGate(root, invocation, expected).require_complete()["complete"]


def test_full_reading_context_resumes_only_for_same_inventory(tmp_path):
    root, invocation, source, expected = manifest(tmp_path)
    gate = ReadingGate(root, invocation, expected)
    config = dict(model="test", base_url="http://localhost:1")
    messages = [dict(role="user", content="Read every material"),
                dict(role="assistant", content="The measured history is relevant")]
    gate.save_context(messages, config)
    assert ReadingGate(root, invocation, expected).load_context(config) == messages
    gate.delivered(read_asset(root, source["sha256"]))
    gate.note(source["sha256"], "The complete source has a physical measurement.",
              "Its scope constrains interpretation of the original experiment.")
    path = root / source["path"]
    path.write_text("Changed source")
    with pytest.raises(ValueError, match="missing or changed"):
        gate.require_complete()


def test_image_requires_actual_model_delivery_and_interpretation(tmp_path):
    from PIL import Image

    service = ResearchService.create(tmp_path / "study", "Interpret the physical measurement")
    Image.new("RGB", (10, 10), "white").save(service.work / "figure.png")
    invocation = service.root / "invocation"
    invocation.mkdir()
    build_inventory(service.root, invocation, dict(root=service), {})
    gate = ReadingGate(service.root, invocation)
    entry = next(e for e in gate.entries.values() if e["mode"] == "image")
    digest = entry["sha256"]
    with pytest.raises(ValueError, match="complete source"):
        gate.note(digest, "A hash does not count as visual inspection.",
                  "The original figure has not been delivered to the reviewer.")
    gate.image_delivered(digest)
    gate.note(digest, "The supplied figure contains no measured curve.",
              "It cannot support the original physical discrepancy.")
    assert gate.fully_delivered(digest)


def test_numpy_arrays_are_decoded_completely_not_replaced_with_statistics(tmp_path):
    import numpy as np

    service = ResearchService.create(tmp_path / "study", "Interpret all numerical observations")
    values = np.arange(60).reshape(6, 10)
    np.savez(service.work / "reference.npz", all_cells=values)
    invocation = service.root / "invocation"
    invocation.mkdir()
    data = build_inventory(service.root, invocation, dict(root=service), {})
    entry = next(e for e in data["entries"] if "root:research/reference.npz" in e["aliases"])
    assert entry["mode"] == "text"
    decoded = json.loads((service.root / entry["reference"]["path"]).read_bytes())
    assert decoded["arrays"]["all_cells"]["values"] == values.tolist()
    assert decoded["arrays"]["all_cells"]["shape"] == [6, 10]


def test_model_receives_the_actual_required_image(tmp_path, monkeypatch):
    import httpx
    import smolagents.models
    from openai import OpenAI
    from PIL import Image

    from conjecture_solver import workspace_agent as wa
    from tests.test_workspace_protocol import response

    root, invocation, _, _ = manifest(tmp_path)
    picture = root / "figure.png"
    Image.new("RGB", (10, 10), "white").save(picture)
    reference = freeze_file(root, picture)
    put(invocation / MANIFEST, dict(review_root=str(root), entries=[dict(
        sha256=reference["sha256"], reference=reference, mode="image", aliases=["figure.png"],
    )]))
    expected = hashlib.sha256((invocation / MANIFEST).read_bytes()).hexdigest()
    requests = []

    def provider(request):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            message = response(("image", "read_required_material", {}))
        elif len(requests) == 2:
            assert any(item.get("type") == "image_url"
                       and item["image_url"]["url"].startswith("data:image/png;base64,")
                       for msg in body["messages"] if isinstance(msg.get("content"), list)
                       for item in msg["content"])
            message = response(("note", "review_material_note", dict(
                sha256=reference["sha256"], finding="The figure has no numerical trajectory.",
                relevance="It supplies no position evidence for the original goal.",
            )))
        else:
            message = response(text='{"decision":"continue"}')
        return httpx.Response(200, json=dict(
            id="test", created=0, model="local", object="chat.completion",
            choices=[dict(index=0, message=message, finish_reason="stop")],
            usage=dict(prompt_tokens=10, completion_tokens=5),
        ))

    monkeypatch.setattr(smolagents.models.OpenAIServerModel, "create_client", lambda self: OpenAI(
        **self.client_kwargs, http_client=httpx.Client(transport=httpx.MockTransport(provider))))
    wa.run_agent("Read the actual image before deciding", invocation,
                 dict(model="local", base_url="http://127.0.0.1:1"), judge=True,
                 review_root=root, required_reading_manifest=invocation / MANIFEST,
                 required_reading_sha256=expected, wall_seconds=30)
    assert len(requests) == 3
    assert ReadingGate(root, invocation, expected).require_complete()["complete"]
