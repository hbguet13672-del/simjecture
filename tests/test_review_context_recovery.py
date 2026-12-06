import json

import pytest

from conjecture_solver import workspace_agent as wa
from tests.test_workspace_protocol import response


def test_reviewer_reopens_exact_bytes_after_multi_asset_context_overflow(tmp_path, monkeypatch):
    import httpx

    pytest.importorskip("smolagents")
    import smolagents.models
    from openai import OpenAI

    from conjecture_solver.review_assets import freeze_file

    source = tmp_path / "paper.txt"
    source.write_text("观测。" * 3000)
    digest = freeze_file(tmp_path, source)["sha256"]
    sent = []

    def provider(request):
        body = json.loads(request.content)
        sent.append(body)
        if len(sent) == 2:
            return httpx.Response(400, json={"error": {"type": "exceed_context_size_error"}})
        if len(sent) == 1:
            msg = response(("page", "read_review_asset", {"sha256": digest}))
        elif len(sent) == 3:
            page = json.loads(body["messages"][-1]["content"])
            assert 0 < page["bytes"] <= 2048 and page["next_offset"] == page["bytes"]
            assert source.read_bytes().startswith(page["content"].encode())
            msg = response(
                (
                    "next",
                    "read_review_asset",
                    {"sha256": digest, "offset": page["next_offset"], "max_bytes": 36},
                )
            )
        else:
            page = json.loads(body["messages"][-1]["content"])
            assert (
                page["content"].encode()
                == source.read_bytes()[page["offset"] : page["next_offset"]]
            )
            msg = response(text='{"decision":"continue"}')
        return httpx.Response(
            200,
            json={
                "id": "test",
                "created": 0,
                "model": "local",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    monkeypatch.setattr(
        smolagents.models.OpenAIServerModel,
        "create_client",
        lambda self: OpenAI(
            **self.client_kwargs, http_client=httpx.Client(transport=httpx.MockTransport(provider))
        ),
    )
    value = wa.run_agent(
        "Review this figure",
        tmp_path,
        dict(model="local", base_url="http://127.0.0.1:1"),
        judge=True,
        review_root=tmp_path,
        wall_seconds=30,
    )
    assert json.loads(value) == {"decision": "continue"} and len(sent) == 4
    assert sent[1]["messages"][:-1] == sent[2]["messages"][:-1]
    assert sent[2]["messages"][-1]["tool_call_id"] == "page"
