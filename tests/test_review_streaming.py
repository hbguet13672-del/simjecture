"""Full independent reads send original bytes once and never replay unbounded history."""

import copy
import json
import time
from types import SimpleNamespace

import pytest

from conjecture_solver.research_service import ResearchService, put
from conjecture_solver.review_reading import MANIFEST, ReadingGate
from conjecture_solver.review_streaming import FullReader
from tests.test_review_reading_batch import inventory


class ReaderModel:
    def __init__(self, fail_at=None, bad=False):
        self.requests = []
        self.fail_at, self.bad = fail_at, bad

    def generate(self, messages, **kwargs):
        self.requests.append(copy.deepcopy(messages))
        if len(self.requests) == self.fail_at:
            raise RuntimeError("Provider unavailable")
        content = messages[0]["content"]
        if "SEGMENTS:\n" in content:
            pages = json.loads(content.split("SEGMENTS:\n", 1)[1])
            notes = [
                dict(
                    id=page["id"],
                    finding="The supplied segment retains a measured value "
                    + page.get("content", "a visually supplied figure")[:300],
                    relevance="This source constrains the original causal claim within its scope.",
                )
                for page in pages
            ]
            if self.bad:
                notes = notes[:-1]
            value = dict(notes=notes)
        else:
            value = dict(
                summary="The complete readings retain scoped observations and unresolved "
                "causal gates. Original source interpretations remain retrievable."
            )
        return SimpleNamespace(content=json.dumps(value), token_usage=None)


class ContextLimit(RuntimeError):
    status_code = 400
    body = "context_length_exceeded"


def reader(gate, model, **kwargs):
    return FullReader(
        gate,
        model,
        dict(model="test", base_url="http://localhost:1"),
        time.time() + 30,
        lambda *a, **k: None,
        **kwargs,
    )


def test_each_original_byte_arrives_once_in_bounded_fresh_contexts(tmp_path):
    texts = ["first measured trajectory\n" * 18000, "second control\n" * 12000]
    gate = inventory(tmp_path, texts)
    model = ReaderModel()
    result = reader(gate, model, batch_bytes=65536).run()
    assert result["coverage"]["complete"]
    delivered = {key: [] for key in gate.entries}
    for messages in model.requests:
        assert len(messages) == 1
        content = messages[0]["content"]
        assert len(content.encode()) < 75000
        for page in json.loads(content.split("SEGMENTS:\n", 1)[1]):
            delivered[page["sha256"]].append(page["content"])
    assert ["".join(delivered[key]) for key in gate.entries] == texts
    assert all(
        note.get("segments") for note in (row["note"] for row in gate.progress["sources"].values())
    )


def test_crash_resume_keeps_reading_progress_without_replaying_completed_batches(tmp_path):
    text = "complete source trajectory\n" * 12000
    gate = inventory(tmp_path, [text])
    first = ReaderModel(fail_at=3)
    with pytest.raises(RuntimeError, match="Provider"):
        reader(gate, first, batch_bytes=65536).run()
    assert not gate.status()["complete"]
    second = ReaderModel()
    resumed = ReadingGate(gate.root, gate.invocation, gate.identity)
    assert reader(resumed, second, batch_bytes=65536).run()["coverage"]["complete"]
    page = json.loads(second.requests[0][0]["content"].split("SEGMENTS:\n", 1)[1])[0]
    assert page["offset"] == 2 * 65536
    assert len(first.requests) + len(second.requests) < 10


def test_context_overflow_halves_batch_and_retries_without_advancing_coverage(tmp_path):
    text = "bounded scientific record\n" * 50000
    gate = inventory(tmp_path, [text])

    class ContextReader(ReaderModel):
        def __init__(self):
            super().__init__()
            self.failed = False

        def generate(self, messages, **kwargs):
            if not self.failed:
                self.requests.append(copy.deepcopy(messages))
                self.failed = True
                raise ContextLimit("context window exceeded")
            return super().generate(messages, **kwargs)

    model = ContextReader()
    result = reader(gate, model).run()
    assert result["coverage"]["complete"]
    first = json.loads(model.requests[0][0]["content"].split("SEGMENTS:\n", 1)[1])
    retry = json.loads(model.requests[1][0]["content"].split("SEGMENTS:\n", 1)[1])
    assert len(first) > len(retry)
    assert retry[0]["offset"] == 0


def test_immutable_sources_reuse_actual_interpretations_only_for_same_goal_and_route(tmp_path):
    gate = inventory(tmp_path, ["A bounded original measurement."])
    reader(gate, ReaderModel()).run()
    invocation = gate.root / "next-review"
    invocation.mkdir()
    put(invocation / MANIFEST, gate.manifest)
    next_gate = ReadingGate(gate.root, invocation)
    model = ReaderModel()
    assert reader(next_gate, model).run()["coverage"]["complete"]
    assert not model.requests
    key = next(iter(gate.entries))
    assert next_gate.progress["sources"][key]["reused_reading"]
    changed = gate.root / "changed-goal"
    changed.mkdir()
    put(changed / MANIFEST, gate.manifest)
    put(gate.root / "research.json", dict(hypothesis="A different scientific goal"))
    other = ReaderModel()
    reader(ReadingGate(gate.root, changed), other).run()
    assert len(other.requests) == 1


def test_invalid_interpretation_never_makes_complete_source_accepted(tmp_path):
    gate = inventory(tmp_path, ["A complete source retaining real values."])
    with pytest.raises(ValueError, match="interpret every"):
        reader(gate, ReaderModel(bad=True)).run()
    assert gate.fully_delivered(next(iter(gate.entries)))
    assert not gate.status()["complete"]


def test_wrong_response_id_retries_only_missing_page_and_keeps_valid_notes(tmp_path):
    gate = inventory(tmp_path, ["Measured numerical cell and its scope.\n" * 10000])

    class WrongId(ReaderModel):
        def generate(self, messages, **kwargs):
            response = super().generate(messages, **kwargs)
            if len(self.requests) == 1:
                body = json.loads(response.content)
                body["notes"][1]["id"] = "a-hallucinated-source-hash"
                response.content = json.dumps(body)
            return response

    model = WrongId()
    assert reader(gate, model, batch_bytes=262144).run()["coverage"]["complete"]
    first = json.loads(model.requests[0][0]["content"].split("SEGMENTS:\n", 1)[1])
    repair = json.loads(model.requests[1][0]["content"].split("SEGMENTS:\n", 1)[1])
    assert all(page["id"] == f"s{index}" for index, page in enumerate(first))
    assert len(repair) == 1 and repair[0]["offset"] == first[1]["offset"]
    assert repair[0]["sha256"] == first[1]["sha256"]


def test_missing_middle_page_survives_failed_repair_and_resume_skips_later_valid_pages(tmp_path):
    gate = inventory(tmp_path, ["Physical measurements with provenance.\n" * 10000])

    class MissingThenOffline(ReaderModel):
        def generate(self, messages, **kwargs):
            response = super().generate(messages, **kwargs)
            if len(self.requests) == 1:
                body = json.loads(response.content)
                body["notes"].pop(1)
                response.content = json.dumps(body)
            return response

    first = MissingThenOffline(fail_at=2)
    with pytest.raises(RuntimeError, match="Provider"):
        reader(gate, first, batch_bytes=262144).run()
    resumed = ReadingGate(gate.root, gate.invocation, gate.identity)
    second = ReaderModel()
    assert reader(resumed, second, batch_bytes=262144).run()["coverage"]["complete"]
    pages = json.loads(second.requests[0][0]["content"].split("SEGMENTS:\n", 1)[1])
    assert pages[0]["offset"] == 65536
    assert not any(page["offset"] in {0, 131072, 196608} for page in pages)


def test_source_change_or_tampered_cached_interpretation_requires_fresh_reading(tmp_path):
    gate = inventory(tmp_path, ["A complete original measurement."])
    original = reader(gate, ReaderModel())
    original.run()
    key = next(iter(gate.entries))
    cached = original.cache / (key + ".json")
    record = json.loads(cached.read_text())
    record["note"]["finding"] = "Forged source interpretation"
    put(cached, record)
    invocation = gate.root / "fresh-review"
    invocation.mkdir()
    put(invocation / MANIFEST, gate.manifest)
    model = ReaderModel()
    reader(ReadingGate(gate.root, invocation), model).run()
    assert len(model.requests) == 1
    source = gate.root / gate.entries[key]["reference"]["path"]
    source.write_text("Changed source")
    invocation = gate.root / "changed-source"
    invocation.mkdir()
    put(invocation / MANIFEST, gate.manifest)
    with pytest.raises(ValueError, match="missing or changed"):
        reader(ReadingGate(gate.root, invocation), ReaderModel()).run()


def test_image_requires_actual_visual_request_and_source_notes(tmp_path):
    from PIL import Image

    from conjecture_solver.review_assets import freeze_file

    gate = inventory(tmp_path, ["Initial measured source."])
    picture = gate.root / "figure.png"
    Image.new("RGB", (5, 5), "white").save(picture)
    ref = freeze_file(gate.root, picture)
    data = gate.manifest
    data["entries"].append(
        dict(sha256=ref["sha256"], reference=ref, mode="image", aliases=["figure"])
    )
    put(gate.invocation / MANIFEST, data)
    model = ReaderModel()
    current = ReadingGate(gate.root, gate.invocation)
    reader(current, model).run()
    assert any(
        len(messages) == 2 and messages[1]["content"][0]["type"] == "image_url"
        for messages in model.requests
    )
    assert current.progress["sources"][ref["sha256"]]["image_delivered"]


def test_athena_snapshot_is_fully_scanned_and_reviewed_as_bounded_spatial_statistics(tmp_path):
    import numpy as np

    from conjecture_solver.review_reading import build_inventory

    service = ResearchService.create(
        tmp_path / "study", "Assess the spatial state in the original plasma question"
    )
    values = np.zeros((40, 40, 10), dtype="<f8")
    values[:, :, 0] = np.arange(40 * 40).reshape(40, 40)
    values[:, :, 8] = 2.5
    source = service.work / "state_0000.bin"
    source.write_bytes(values.tobytes())
    invocation = service.root / "invocation"
    invocation.mkdir()
    build_inventory(service.root, invocation, dict(root=service), {})
    gate = ReadingGate(service.root, invocation)
    key = next(key for key, row in gate.entries.items() if "state_0000.bin" in row["aliases"][0])
    entry = gate.entries[key]
    assert entry["mode"] == "structured"
    view = json.loads((service.root / entry["structured_view"]["path"]).read_text())
    assert view["audit"]["all_source_bytes_scanned"] == len(values.tobytes())
    assert view["audit"]["all_fields_scanned"] == 40 * 40 * 10
    assert len(view["fields"]["density"]["spatial_mean_grid"]) == 16
    assert view["fields"]["density"]["maximum"] == 1599
    model = ReaderModel()
    result = reader(gate, model).run()
    assert result["coverage"]["complete"]
    assert len(model.requests) == 1
    progress = ReadingGate(service.root, invocation).progress["sources"][key]
    assert progress["reader_request"]
    assert progress["complete_view_ranges"] == [[0, entry["complete_view"]["bytes"]]]
    assert progress["note"]["segments"]

    next_invocation = service.root / "next-invocation"
    next_invocation.mkdir()
    put(next_invocation / MANIFEST, gate.manifest)
    next_gate = ReadingGate(service.root, next_invocation)
    model = ReaderModel()
    assert reader(next_gate, model).run()["coverage"]["complete"]
    assert not model.requests


def test_context_text_with_embedded_binary_is_read_through_explicit_escape_adapter(tmp_path):
    from conjecture_solver.review_reading import build_inventory

    service = ResearchService.create(tmp_path / "study", "Assess recorded tool evidence")
    source = service.work / "tool_logs/context-pages" / ("a" * 64 + ".txt")
    source.parent.mkdir(parents=True)
    raw = b"Tool output before\x00\xff and after"
    source.write_bytes(raw)
    invocation = service.root / "invocation"
    invocation.mkdir()
    build_inventory(service.root, invocation, dict(root=service), {})
    gate = ReadingGate(service.root, invocation)
    key = next(key for key, row in gate.entries.items() if source.name in row["aliases"][0])
    assert gate.entries[key]["mode"] == "structured"
    view = json.loads((service.root / gate.entries[key]["structured_view"]["path"]).read_text())
    assert view["content"] == "Tool output before\x00\\xff and after"
    assert view["audit"]["all_source_bytes_scanned"] == len(raw)
    result = reader(gate, ReaderModel()).run()
    assert result["coverage"]["complete"]


def test_statistics_alone_cannot_complete_a_numeric_source(tmp_path):
    import numpy as np

    from conjecture_solver.review_reading import build_inventory

    service = ResearchService.create(tmp_path / "study", "Assess every measured cell")
    source = service.work / "state_0000.bin"
    source.write_bytes(np.ones((40, 40, 10), dtype="<f8").tobytes())
    invocation = service.root / "invocation"
    invocation.mkdir()
    build_inventory(service.root, invocation, dict(root=service), {})
    gate = ReadingGate(service.root, invocation)
    key = next(key for key, row in gate.entries.items() if "state_0000.bin" in row["aliases"][0])
    view = json.loads((service.root / gate.entries[key]["structured_view"]["path"]).read_text())
    gate.structured_delivered(key, view, "navigation-only")
    assert not gate.fully_delivered(key)
    with pytest.raises(ValueError, match="complete source"):
        gate.note(key, "Statistics alone are insufficient.", "The actual values remain unread.")
    full_view = service.root / gate.entries[key]["complete_view"]["path"]
    decoded = [json.loads(row) for row in full_view.read_text().splitlines()[1:]]
    assert sum(row.get("repeat", 1) if isinstance(row, dict) else 1 for row in decoded) == 40 * 40
    assert all(len(row["values"] if isinstance(row, dict) else row) == 10 for row in decoded)


def test_large_numeric_csv_is_scanned_and_read_as_bounded_time_space_grid(tmp_path):
    from conjecture_solver.review_reading import NUMERIC_CSV_ADAPTER, build_inventory

    service = ResearchService.create(tmp_path / "study", "Assess the measured spatial history")
    source = service.work / "slices.csv"
    with source.open("w", encoding="utf-8", newline="") as stream:
        stream.write("time_ns,x_mm,y_mm,rho,p\n")
        for t in range(20):
            for y in range(32):
                for x in range(32):
                    stream.write(f"{t},{x / 8},{y / 8},{t + x / 10 + y / 100},0.095\n")
    assert source.stat().st_size >= 512 * 1024
    invocation = service.root / "invocation"
    invocation.mkdir()
    build_inventory(service.root, invocation, dict(root=service), {})
    gate = ReadingGate(service.root, invocation)
    key = next(key for key, row in gate.entries.items() if "slices.csv" in row["aliases"][0])
    entry = gate.entries[key]
    assert entry["mode"] == "text"
    view = json.loads((service.root / entry["navigation_view"]["path"]).read_text())
    assert view["adapter"] == NUMERIC_CSV_ADAPTER
    assert view["audit"]["all_rows_scanned"] == 20 * 32 * 32
    assert len(view["spatial_time_grids"]) == 16
    assert len(view["spatial_time_grids"][0]["fields"]["rho"]) == 8
    model = ReaderModel()
    assert reader(gate, model).run()["coverage"]["complete"]
    assert len(model.requests) == 1
    assert len(model.requests[0][0]["content"].encode()) < 1200000


def test_full_source_interpretations_are_hierarchically_reduced_without_raw_replay(tmp_path):
    gate = inventory(tmp_path, [f"Measured unique source {i}. " + "x" * 1300 for i in range(100)])

    class LongNotes(ReaderModel):
        def generate(self, messages, **kwargs):
            response = super().generate(messages, **kwargs)
            data = json.loads(response.content)
            for note in data.get("notes", []):
                note["finding"] = "Measured condition. " + "bounded numerical evidence. " * 12
                note["relevance"] = "Original goal limits. " + "No causal acceptance. " * 12
            response.content = json.dumps(data)
            return response

    model = LongNotes()
    result = reader(gate, model).run()
    assert result["synthesis_levels"] >= 1
    assert sum(len(row.encode()) for row in result["memory"]) <= 65536
    full = gate.root / result["full_interpretations"]["path"]
    assert len(json.loads(full.read_text())["sources"]) == 100
    assert max(len(req[0]["content"].encode()) for req in model.requests) < 270000
