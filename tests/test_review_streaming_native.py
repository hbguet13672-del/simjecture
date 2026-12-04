"""The actual native judge reads all sources in bounded contexts before deciding."""

import json

import httpx
from openai import OpenAI

from conjecture_solver.review_reading import MANIFEST, ReadingGate
from conjecture_solver.workspace_agent import run_agent
from tests.test_review_reading_batch import inventory


def test_native_global_reader_finishes_many_sources_with_constant_sized_requests(
    tmp_path, monkeypatch
):
    import smolagents.models

    gate = inventory(
        tmp_path, [f"Measured unique condition {i}; value {i / 100}." for i in range(60)]
    )
    requests = []

    def provider(request):
        body = json.loads(request.content)
        requests.append(body)
        content = body["messages"][0]["content"]
        if "SEGMENTS:\n" in content:
            pages = json.loads(content.split("SEGMENTS:\n", 1)[1])
            result = dict(
                notes=[
                    dict(
                        id=page["id"],
                        finding="Measured scoped condition: " + page["content"],
                        relevance="It bounds the original question without accepting causality.",
                    )
                    for page in pages
                ]
            )
            assert len(body["messages"]) == 1
        else:
            assert ReadingGate(gate.root, gate.invocation, gate.identity).status()["complete"]
            assert "MANDATORY FULL READING IS COMPLETE" in body["messages"][-1]["content"]
            result = dict(decision="continue")
        message = dict(role="assistant", content=json.dumps(result), tool_calls=None)
        return httpx.Response(
            200,
            json=dict(
                id="test",
                created=0,
                model="local",
                object="chat.completion",
                choices=[dict(index=0, message=message, finish_reason="stop")],
                usage=dict(prompt_tokens=10, completion_tokens=5),
            ),
        )

    monkeypatch.setattr(
        smolagents.models.OpenAIServerModel,
        "create_client",
        lambda self: OpenAI(
            **self.client_kwargs, http_client=httpx.Client(transport=httpx.MockTransport(provider))
        ),
    )
    result = run_agent(
        "Complete the original global assessment",
        gate.invocation,
        dict(model="local", base_url="http://127.0.0.1:1"),
        judge=True,
        review_root=gate.root,
        required_reading_manifest=gate.invocation / MANIFEST,
        required_reading_sha256=gate.identity,
        wall_seconds=30,
    )
    assert json.loads(result)["decision"] == "continue"
    assert len(requests) == 2  # One bounded 60-source read batch and one adjudication.
    assert (
        len(
            json.loads((gate.invocation / "reading-session/agent-session.json").read_text())[
                "history"
            ]
        )
        == 2
    )
