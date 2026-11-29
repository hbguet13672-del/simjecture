"""Exercise paper discovery and full PDF reads through the real Worker tools."""

import io
import json
import time

import httpx
import pytest

from conjecture_solver.literature import PublicLiteratureSearchClient
from conjecture_solver.research_service import Lab, ResearchService
from conjecture_solver.workspace_agent import agent_tools
from tests.test_literature import _handler

pytest.importorskip("smolagents")


def test_native_and_builtin_workers_retain_search_sources(tmp_path, monkeypatch):
    from conjecture_solver import literature

    client = PublicLiteratureSearchClient(transport=httpx.MockTransport(_handler))
    monkeypatch.setattr(literature, "PublicLiteratureSearchClient", lambda: client)
    service = ResearchService.create(tmp_path / "study", "Compare shock mechanisms.")
    result = Lab(service.root).search_literature(
        "Hall shock structure", "Find the equations and applicable conditions", max_results=3
    )
    assert result["sources"][0]["full_text_url"] == "https://example.org/reference.pdf"
    assert not result["scientific_evidence_eligible"]
    saved = json.loads((service.work / result["record_file"]).read_text())
    assert saved["query"] == "Hall shock structure"
    tools = {t.name: t for t in agent_tools(service.work, time.time() + 60)}
    found = json.loads(
        tools["search_literature"](
            query="Hall shock structure", purpose="Find original equations", max_results=3
        )
    )
    assert found["diagnostics"]["usable_source_count"] == 2
    assert (service.work / found["record_file"]).is_file()


def test_fetch_page_downloads_complete_large_pdf_and_page_labels(tmp_path, monkeypatch):
    pypdf = pytest.importorskip("pypdf")
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.add_blank_page(width=100, height=100)
    writer.add_metadata({"/Title": "x" * 150000})
    output = io.BytesIO()
    writer.write(output)
    original = output.getvalue()
    calls = []

    def handler(request):
        calls.append(request)
        assert "range" not in request.headers
        return httpx.Response(200, content=original, headers={"Content-Type": "application/pdf"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        monkeypatch.setattr(httpx, "stream", client.stream)
        tools = {t.name: t for t in agent_tools(tmp_path, time.time() + 60)}
        record = json.loads(tools["fetch_page"](url="https://papers.example/paper.pdf"))
    assert len(calls) == 1
    assert record["pages"] == 2
    assert (tmp_path / record["pdf_file"]).read_bytes() == original
    text = (tmp_path / record["text_file"]).read_text()
    assert "=== PDF page 1 ===" in text and "=== PDF page 2 ===" in text
    assert not record["scientific_evidence_eligible"]
