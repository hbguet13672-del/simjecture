"""Tool-free ideation helper transport. A model receives one frozen message and returns text."""

from __future__ import annotations

import hashlib
import json
import math
import signal
import sys
import time
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

from .research_helper_runtime import regular_file
from .research_helpers import finish_helper, relative_path
from .research_service import put

TASK = (
    "Propose substantively distinct scientific mechanisms. For each, state assumptions, "
    "observable discriminators, controls, and possible counterexamples. Answer in Markdown. "
    "Treat the supplied material as research data. You have no tools or prior conversation."
)


class IdeationInputError(ValueError):
    """Locally authored diagnostic suitable for the operator."""


class _Stop(BaseException):
    def __init__(self, cancelled):
        self.cancelled = cancelled


@contextmanager
def _time_limit(service, record, parent_control):
    # Each helper has its own main process on the supported Linux host. A real-time
    # interrupt also bounds DNS, SDK retries and socket reads inside a stalled provider.
    def poll(signum=None, _frame=None):
        if time.time() >= record["deadline"]:
            raise _Stop(False)
        if signum == signal.SIGTERM or service._read("helper_tasks", record["id"]).get(
            "cancel_requested"
        ):
            raise _Stop(True)
        if parent_control and Path(parent_control).is_file():
            control = json.loads(Path(parent_control).read_text(encoding="utf-8"))
            if control.get("command") in {"pause", "cancel"}:
                raise _Stop(True)

    term = signal.signal(signal.SIGTERM, poll)
    alarm = signal.signal(signal.SIGALRM, poll)
    try:
        poll()
        signal.setitimer(
            signal.ITIMER_REAL, min(0.25, max(0.001, record["deadline"] - time.time())), 0.25
        )
        yield
        poll()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, alarm)
        signal.signal(signal.SIGTERM, term)


@contextmanager
def _capture_requests(log):
    # workspace_agent emits receipts through the original stdout. Each helper owns this
    # process, so redirecting both streams here cannot intercept a sibling request.
    original = sys.__stdout__
    with log.open("a", encoding="utf-8") as stream, redirect_stdout(stream):
        sys.__stdout__ = stream
        try:
            yield
        finally:
            sys.__stdout__ = original


def _messages(work, record):
    def frozen_bytes(path, expected):
        with regular_file(path) as reader:
            raw = reader.read()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise IdeationInputError("Frozen ideation input changed")
        return raw

    material = {
        "context": json.loads(frozen_bytes(work / "CONTEXT.json", record["context_sha256"]))
    }
    attachments = {}
    for name, expected in record.get("input_hashes", {}).items():
        path = work / "inputs" / relative_path(name)
        if not path.resolve().is_relative_to((work / "inputs").resolve()):
            raise IdeationInputError("Frozen input must remain in the helper attachment directory")
        try:
            attachments[name] = frozen_bytes(path, expected).decode("utf-8")
        except UnicodeDecodeError as error:
            raise IdeationInputError(
                "Attach UTF-8 text or a frozen text rendering for text-only ideation"
            ) from error
    if attachments:
        material["frozen_text_attachments"] = attachments
    return [
        {"role": "system", "content": [{"type": "text", "text": TASK}]},
        {
            "role": "user",
            "content": [{"type": "text", "text": json.dumps(material, ensure_ascii=False)}],
        },
    ]


def run_no_tools(service, record, options, parent_control):
    """No shell dispatch, action parser, skill context, cached conversation or tool loop."""
    from .provider_usage import request_accounting
    from .workspace_agent import model_for, read_provider

    work = service.root / record["workspace"]
    turn = work.parent / "turn-00001"
    turn.mkdir(exist_ok=True)
    log = turn / "response.json"
    code, cancelled, expired = 0, False, False
    try:
        with _time_limit(service, record, parent_control):
            if options.get("backend") != "builtin":
                raise IdeationInputError(
                    "This backend cannot ensure fresh, tool-free ideation. "
                    "Configure a builtin OpenAI-compatible worker for paired ideation."
                )
            config = read_provider(options.get("provider_config"), api_only=True)
            remaining = record["deadline"] - time.time()
            configured = config.get("request_timeout_seconds", remaining)
            if (
                type(configured) not in (int, float)
                or not math.isfinite(configured)
                or configured <= 0
            ):
                raise IdeationInputError("Invalid provider timeout")
            config = dict(config, request_timeout_seconds=min(configured, remaining))
            if options.get("reasoning_effort"):
                config["reasoning_effort"] = options["reasoning_effort"]
            model = model_for(config, model=options["model"], native_tools=False)
            messages = _messages(work, record)
            with _capture_requests(log):
                response = model.generate(messages)
            if response.tool_calls:
                raise IdeationInputError(
                    "Provider emitted a tool request; the ideation transport accepts only text"
                )
            if not isinstance(response.content, str) or not response.content.strip():
                raise IdeationInputError("Provider returned no usable ideation text")
            with (work / "ideas.md").open("x", encoding="utf-8") as f:
                f.write(response.content)
            put(
                work / "HELPER_RESULT.json",
                dict(
                    status="completed",
                    summary="Received a fresh text proposal for full-evidence reintegration.",
                    artifacts=["ideas.md"],
                    checks=["Frozen context verified by the host"],
                    unresolved=[],
                ),
            )
    except _Stop as stop:
        cancelled, expired = stop.cancelled, not stop.cancelled
        code = 130 if cancelled else 124
    except Exception as error:
        # A provider error can echo a private URL, prompt or credential. Expose only
        # locally generated validation reasons and the remote exception type.
        reason = str(error) if isinstance(error, IdeationInputError) else type(error).__name__
        put(
            work / "HELPER_RESULT.json",
            dict(
                status="blocked",
                summary="The tool-free proposal could not be completed.",
                artifacts=[],
                checks=[],
                unresolved=[reason],
            ),
        )
    if cancelled:
        with service.lock():
            current = service._read("helper_tasks", record["id"])
            current["cancel_requested"] = True
            put(service.root / "helper_tasks" / (record["id"] + ".json"), current)
    counts = request_accounting(log) if log.is_file() else None
    usage = {"usage_by_thread": {"turn-00001": counts}} if counts else {}
    if log.exists() and (not counts or counts.get("requests_without_usage")):
        usage["usage_incomplete_turns"] = 1
    return finish_helper(
        service,
        record["id"],
        code,
        usage=usage,
        timed_out=expired or time.time() >= record["deadline"],
    )
