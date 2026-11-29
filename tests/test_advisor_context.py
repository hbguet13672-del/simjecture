"""Paging must retain scientific bytes and supply real readback, not opaque pointers."""

import hashlib
import json

import pytest

from conjecture_solver.advisor_context import PAGED_SCHEMA, AdvisorArchive
from conjecture_solver.advisor_observation import full_executor_observation
from conjecture_solver.workspace_protocol import inline_tool_pages, page_tool_observations


def archive(tmp_path, messages):
    return AdvisorArchive(
        tmp_path,
        full_executor_observation(
            {
                "input": messages,
                "tools": [{"type": "function", "function": {"name": "terminal"}}],
                "model": "strong-worker",
                "reasoning_effort": "high",
            }
        ),
    )


def test_utf8_pages_restore_exact_source_and_authoritative_request(tmp_path):
    text = "弓激波 Δx=0.5 mm; not proof of Hall physics.\n" * 500
    a = archive(tmp_path, [{"role": "user", "content": text}])
    restored = bytearray()
    offset = 0
    while True:
        result = a.invoke(
            "read_advisor_source",
            {
                "source_id": "m00000",
                "offset": offset,
                "max_bytes": 79,
            },
            max_bytes=79,
        )
        restored.extend(result["text"].encode())
        assert result["offset"] == offset
        if result["next_offset"] is None:
            break
        offset = result["next_offset"]
    assert bytes(restored) == a.documents["m00000"]["raw"]
    assert text in restored.decode()
    full = (tmp_path / a.request_path).read_bytes()
    assert hashlib.sha256(full).hexdigest() == a.request_sha256
    assert json.loads(full)["input"][0]["content"] == text


def test_search_reads_middle_of_large_assistant_write_arguments(tmp_path):
    code = (
        "# setup\n" * 3000
        + "control_ratio = 0.0006 / 0.01  # relative period\n"
        + "# tail\n" * 3000
    )
    a = archive(
        tmp_path,
        [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "write",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps(
                                {
                                    "path": "simulation.py",
                                    "content": code,
                                }
                            ),
                        },
                    }
                ],
            }
        ],
    )
    packet = a.packet(5000, None)
    assert packet["observation_schema"] == PAGED_SCHEMA
    assert "control_ratio" not in json.dumps(packet)
    hit = a.invoke("search_advisor_sources", {"query": "control_ratio"}, max_bytes=4000)["matches"][
        0
    ]
    page = a.invoke(
        "read_advisor_source",
        {"source_id": hit["source_id"], "offset": hit["offset"], "max_bytes": 4096},
        max_bytes=4096,
    )
    assert "0.0006 / 0.01" in page["text"]
    raw = (tmp_path / page["source_path"]).read_bytes()
    assert raw[page["offset"] : page["end_offset"]].decode() == page["text"]
    assert hashlib.sha256(raw).hexdigest() == page["sha256"]


def test_existing_worker_pages_are_retrievable_only_with_bound_identity(tmp_path):
    text = "Raw Hall counterexample Δx=0.5 mm\n" * 400
    messages = [{"role": "tool", "tool_call_id": "observed", "content": text}]
    pages = {}
    page_tool_observations(tmp_path, messages, pages)
    inline_tool_pages(messages, pages)
    a = archive(tmp_path, messages)
    assert a.documents["p00000"]["raw"].decode() == text
    first = a.invoke("read_advisor_source", {"source_id": "p00000"}, max_bytes=1000)
    assert text.encode()[first["offset"] : first["end_offset"]].decode() == first["text"]
    assert first["end_offset"] <= 1000 and first["next_offset"] is not None
    page = (
        tmp_path / "tool_logs/context-pages" / (hashlib.sha256(text.encode()).hexdigest() + ".txt")
    )
    page.write_text("changed after the worker request")
    b = archive(tmp_path, messages)
    assert "p00000" not in b.documents and b.unresolved_pages
    # The already frozen archive still provides its original bytes after the source changes.
    assert (
        "0.5 mm" in a.invoke("read_advisor_source", {"source_id": "p00000"}, max_bytes=1000)["text"]
    )


def test_archive_cannot_execute_tools_or_read_arbitrary_paths_and_honors_allowance(tmp_path):
    a = archive(tmp_path, [{"role": "user", "content": "raw scientific evidence " * 200}])
    for name, args in [
        ("terminal", {"command": "echo bad"}),
        ("read_advisor_source", {"source_id": "../../private"}),
        ("read_advisor_source", {"source_id": "m00000", "path": "secret"}),
    ]:
        with pytest.raises(ValueError):
            a.invoke(name, args, max_bytes=100)
    page = a.invoke(
        "read_advisor_source", {"source_id": "m00000", "max_bytes": 16384}, max_bytes=100
    )
    assert len(page["text"].encode()) <= 100 and page["next_offset"] is not None
    assert a.invoke("read_advisor_source", {"source_id": "m00000"}, max_bytes=0).get("error")


def test_catalogue_paginates_all_sources_and_does_not_mark_them_as_read(tmp_path):
    a = archive(
        tmp_path,
        [{"role": "tool", "tool_call_id": str(i), "content": "observation"} for i in range(40)],
    )
    found = []
    offset = 0
    while True:
        result = a.invoke("list_advisor_sources", {"offset": offset, "limit": 7}, max_bytes=1000)
        found.extend(s["source_id"] for s in result["sources"])
        if result["next_offset"] is None:
            break
        offset = result["next_offset"]
    assert found == list(a.documents)
    assert a.coverage()["fully_visible_sources"] == 0
    assert a.coverage()["visible_source_bytes"] == 0
