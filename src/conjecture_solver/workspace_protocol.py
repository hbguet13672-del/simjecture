"""Builtin native tool history, with explicit opt-in hooks for protocol evaluation.

No text is parsed into executable tool calls. Completion probes are supplied by
trusted host code, never by a model response or provider configuration.
Research workers use saved-work checkpoints instead of a tool-free generated summary;
interactive conversations retain their existing completion policy.
"""

import copy
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path


def context_limit_message(text):
    """Recognize an explicit provider limit, including a gateway's upstream envelope."""
    return bool(re.search(
        r"exceed_context_size_error|context_length_exceeded|"
        r"(?:input|prompt|request) exceeds (?:the |available )?context (?:window|size)|"
        r"maximum context length|context window (?:is |has been )?exceeded",
        text, re.IGNORECASE,
    ))


def context_size_error(error):
    if getattr(error, "status_code", None) not in (400, 413, 422, 500, 502, 503, 504):
        return False
    body = getattr(error, "body", None)
    return isinstance(body, (dict, str)) and context_limit_message(
        json.dumps(body, ensure_ascii=False) if isinstance(body, dict) else body
    )


def context_page(root, raw, suffix):
    root = Path(root).resolve()
    directory = root / "tool_logs" / "context-pages"
    if directory.is_symlink() or directory.parent.is_symlink():
        raise ValueError("Context pages must stay inside the research workspace")
    digest = hashlib.sha256(raw).hexdigest()
    directory.mkdir(exist_ok=True, parents=True)
    dest = directory / (digest + suffix)
    if (
        not dest.is_file() or dest.is_symlink()
        or hashlib.sha256(dest.read_bytes()).hexdigest() != digest
    ):
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as handle:
            handle.write(raw)
        os.replace(handle.name, dest)
    return dest.relative_to(root).as_posix()


def context_reference(root, value):
    """Replace a large derived view with a hash-bound, losslessly readable JSON page."""
    raw = json.dumps(value, ensure_ascii=False).encode()
    relative = context_page(root, raw, ".json")
    result = dict(
        format="context_reference_v1", path=relative, bytes=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(),
        readback="Use read_file on this path; follow next_offset to read the full JSON.",
        authority="Full original context retained; this reference adds no scientific evidence.",
    )
    if isinstance(value, (dict, list)):
        result["items"] = len(value)
    return result


def bounded_context_fields(root, context, *, max_bytes=128000, preserve=()):
    """Page the largest optional fields; retain assignments and operator authority verbatim."""
    result = dict(context)
    largest_first = sorted(
        context,
        key=lambda k: len(json.dumps(context[k], ensure_ascii=False).encode()), reverse=True,
    )
    for key in largest_first:
        if len(json.dumps(result, ensure_ascii=False).encode()) <= max_bytes:
            break
        if key in preserve:
            continue
        raw_size = len(json.dumps(context[key], ensure_ascii=False).encode())
        if raw_size > 2048:
            result[key] = context_reference(root, context[key])
    return result


def page_tool_observations(root, messages, pages, preserve_call_ids=()):
    """Keep native calls, operator text and full results; shorten only oversized tool turns."""
    count = 0
    for row in messages:
        content = row.get("content")
        if (
            row["role"] != "tool"
            or row.get("tool_call_id") in preserve_call_ids
            or not isinstance(content, str)
        ):
            continue
        raw = content.encode()
        if len(raw) <= 4096:
            continue
        key = (row.get("tool_call_id"), hashlib.sha256(raw).hexdigest())
        if key in pages:
            continue
        relative = context_page(root, raw, ".txt")
        # Tool results commonly end with a statistical summary, an error or an artifact path.
        # Keep both ends within the preview budget and expose a valid UTF-8 readback offset.
        head = raw[:700].decode(errors="ignore")
        tail = raw[-700:].decode(errors="ignore")
        next_offset = len(head.encode())
        tail_offset = len(raw) - len(tail.encode())
        pages[key] = (
            f"Full tool result ({len(raw)} bytes, sha256 {key[1]}) retained in {relative}.\n"
            f"First {next_offset} bytes:\n{head}\n"
            f"[Bytes {next_offset}..{tail_offset - 1} omitted. "
            f"Use read_file(path={json.dumps(relative)}, offset={next_offset}, max_bytes=2048) "
            f"and follow next_offset to read them.]\n"
            f"Last {len(raw) - tail_offset} bytes:\n{tail}"
        )
        count += 1
    return count


def inline_tool_pages(messages, pages):
    for row in messages:
        if row["role"] == "tool" and isinstance(row.get("content"), str):
            key = (row.get("tool_call_id"), hashlib.sha256(row["content"].encode()).hexdigest())
            if key in pages:
                row["content"] = pages[key]


def page_scientific_history(root, messages, pages):
    """Page old large tool outputs while preserving the latest scientific result batch."""
    from .local_advisor import scientific_boundary

    boundary = scientific_boundary(messages)
    if not boundary:
        return 0
    target = boundary["call_id"]
    preserve = {target}
    for row in messages:
        if row["role"] == "assistant":
            calls = row.get("tool_calls") or []
            if any(call["id"] == target for call in calls):
                preserve.update(call["id"] for call in calls)
                break
    count = page_tool_observations(root, messages, pages, preserve_call_ids=preserve)
    inline_tool_pages(messages, pages)
    return count


class ProviderRequestFailure(BaseException):
    """Leave the agent loop so the supervisor, not the model, retries transport."""

    def __init__(self, cause):
        super().__init__("Provider request failed")
        self.cause = cause


ACTION_INSTRUCTION = (
    "When work remains, make the next structured tool call in this same response. "
    "A progress sentence may accompany that call; do not send a standalone promise "
    "to act. When the requested turn is finished, call final_answer directly, without "
    "first writing a separate final answer in prose."
)


def native_messages(messages):
    """Preserve native call IDs and tool results instead of flattening them to prose."""
    from smolagents.models import get_clean_message_list

    result = []
    for message in messages:
        if not isinstance(message, dict):
            message = json.loads(message.model_dump_json())
        message = copy.deepcopy(message)
        role = {"tool-call": "assistant", "tool-response": "user"}.get(
            message["role"], message["role"]
        )
        content = message.get("content")
        # Reuse the library's image encoder, but do not let its message cleaner
        # discard tool_calls/tool_call_id or merge different tool results.
        if isinstance(content, list):
            content = get_clean_message_list(
                [{"role": "user", "content": content}], convert_images_to_image_urls=True
            )[0]["content"]
            if role == "assistant":
                content = "\n".join(p.get("text", "") for p in content)
        row = {"role": role, "content": content}
        if message.get("tool_calls"):
            row["tool_calls"] = message["tool_calls"]
            for call in row["tool_calls"]:
                arguments = call["function"]["arguments"]
                if not isinstance(arguments, str):
                    call["function"]["arguments"] = json.dumps(arguments)
                else:
                    try:
                        json.loads(arguments)
                    except ValueError:
                        # A length-truncated call can be present in an old checkpoint.
                        # Encode its original text as a diagnostic for the provider.
                        # This history conversion does not dispatch a tool.
                        call["function"]["arguments"] = json.dumps(
                            {"invalid_arguments_as_received": arguments}, ensure_ascii=False
                        )
                        row["content"] = (row["content"] or "") + (
                            "\nA historical tool call had incomplete JSON arguments. "
                            "Consult its recorded tool response before retrying."
                        )
        if "tool_call_id" in message:
            row["tool_call_id"] = message["tool_call_id"]
        result.append(row)
    return result


def step_messages(step):
    """Read receipts captured from executed structured calls, never model prose."""
    if hasattr(step, "native_receipts"):
        messages = copy.deepcopy(step.native_receipts)
        if getattr(step, "error", None):
            for message in messages:
                if message["role"] == "tool" and str(message["content"]).startswith(
                    "Tool call or batch interrupted"
                ):
                    message["content"] += "\nRecorded error: " + str(step.error)[:24000]
        return messages
    return [json.loads(m.model_dump_json()) for m in step.to_messages()]


def agent_type(*, native_tools=False, checkpoint=False, steering_dir=None):
    """Construct only after the optional builtin-agent dependency is installed."""
    from smolagents import ToolCallingAgent
    from smolagents.agents import ActionOutput, ToolOutput
    from smolagents.memory import TaskStep
    from smolagents.models import ChatMessage

    if not native_tools and not checkpoint and steering_dir is None:
        return ToolCallingAgent

    class ProtocolAgent(ToolCallingAgent):
        def _inject_steering(self):
            if steering_dir is None:
                return False
            from .web.steering import consume_pending_steering, format_steering_injection
            from .workspace_agent import emit

            pending = consume_pending_steering(steering_dir)
            if not pending:
                return False
            detail = pending[-1].get("message", "")[:240]
            emit("activity", state="steering", label="Applying steering", detail=detail)
            self.memory.steps.append(TaskStep(task=format_steering_injection(pending)))
            return True

        def write_memory_to_messages(self, summary_mode=False):
            self._inject_steering()
            if not native_tools:
                return super().write_memory_to_messages(summary_mode=summary_mode)
            messages = self.memory.system_prompt.to_messages(summary_mode=summary_mode)
            for step in self.memory.steps:
                messages.extend(step_messages(step))
            return messages

        def _step_stream(self, memory_step):
            for event in super()._step_stream(memory_step):
                if (
                    isinstance(event, ActionOutput)
                    and event.is_final_answer
                    and self._inject_steering()
                ):
                    memory_step.is_final_answer = False
                    yield ActionOutput(output=None, is_final_answer=False)
                    continue
                yield event

        def process_tool_calls(self, chat_message, memory_step):
            if not native_tools:
                yield from super().process_tool_calls(chat_message, memory_step)
                return
            calls = json.loads(chat_message.model_dump_json()).get("tool_calls") or []
            advisor = getattr(self.model, "local_advisor", None)
            review = None
            if advisor and advisor.mode == "active":
                try:
                    review = advisor.review_batch(calls)
                except ValueError as error:
                    # Report a blocked native batch without dispatching any tool, even final_answer.
                    reason = f"No action executed. {error}"
                    advisor.emit("local_advisor_review_blocked", reason=str(error),
                                 action_call_ids=[c["id"] for c in calls])
                    memory_step.tool_calls = []
                    memory_step.observations = reason
                    memory_step.native_receipts = [
                        {"role": "assistant", "content": chat_message.content, "tool_calls": calls},
                        *[
                            {"role": "tool", "tool_call_id": c["id"], "content": reason}
                            for c in calls
                        ],
                    ]
                    return
            from .workspace_agent import emit

            emit("tool_batch_started", call_ids=[c["id"] for c in calls])
            outputs = {}
            try:
                for event in super().process_tool_calls(chat_message, memory_step):
                    if isinstance(event, ToolOutput):
                        outputs[event.id] = event.observation
                        if advisor and advisor.mode == "active":
                            advisor.record_followup(event, review)
                    yield event
            finally:
                if calls:
                    memory_step.native_receipts = [
                        {
                            "role": "assistant",
                            "content": chat_message.content,
                            "tool_calls": calls,
                        },
                        *[
                            {
                                "role": "tool",
                                "tool_call_id": call["id"],
                                "content": outputs.get(
                                    call["id"],
                                    "Tool call or batch interrupted before its result "
                                    "was recorded. "
                                    "Inspect current state before retrying; success is unverified.",
                                ),
                            }
                            for call in calls
                        ],
                    ]
                emit("tool_batch_finished", call_ids=[c["id"] for c in calls])

        def provide_final_answer(self, task):
            if not checkpoint:
                return super().provide_final_answer(task)
            from .workspace_agent import emit

            # The upstream max-step handler still records max_steps_error. This
            # is a saved-work checkpoint, never a successful or accepted result.
            emit("checkpoint", reason="action_limit", generated_summary=False)
            return ChatMessage(
                role="assistant",
                content=(
                    "Action limit reached. This turn is incomplete. Resume from saved files "
                    "and recorded tool results; verify pending work and required deliverables."
                ),
            )

    return ProtocolAgent


def history_archive(root, messages):
    """Store each exact message once; manifests reference shared immutable messages."""
    records = []
    for message in messages:
        raw = json.dumps(message, ensure_ascii=False).encode()
        records.append(dict(path=context_page(root, raw, ".json"), bytes=len(raw),
                            sha256=hashlib.sha256(raw).hexdigest()))
    raw = json.dumps(dict(format="message_index_v1", messages=records),
                     ensure_ascii=False).encode()
    return dict(format="message_index_v1", path=context_page(root, raw, ".json"),
                sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
                messages=len(messages),
                readback="read_file the index, then its message paths; follow next_offset",
                authority="Exact original messages; historical interpretations remain unreviewed")


def restore_context_page(root, relative):
    """Restore a losslessly packed cache object at its original hash-bound path on demand."""
    import re
    import sqlite3
    import zlib

    root = Path(root).resolve()
    relative = Path(relative).as_posix()
    match = re.fullmatch(r"tool_logs/context-pages/([a-f0-9]{64})\.(?:json|txt)", relative)
    if not match:
        return None
    dest = root / relative
    if dest.exists():
        return dest
    archive = root / "tool_logs/context-cache.sqlite3"
    if not archive.is_file():
        return None
    if archive.is_symlink() or dest.parent.is_symlink() or dest.parent.parent.is_symlink():
        raise ValueError("Context cache must stay within the workspace")
    with sqlite3.connect(archive.as_uri() + "?mode=ro", uri=True) as db:
        row = db.execute("SELECT content FROM pages WHERE path=?", (relative,)).fetchone()
    if row is None:
        return None
    raw = zlib.decompress(row[0])
    if hashlib.sha256(raw).hexdigest() != match[1]:
        raise ValueError("Packed context page identity mismatch")
    actual = context_page(root, raw, dest.suffix)
    if actual != relative:
        raise ValueError("Packed context page path mismatch")
    return dest


def compact_context_pages(root):
    """Pack cache bytes before removing redundant loose files; experiments are never touched."""
    import re
    import sqlite3
    import zlib

    root = Path(root).resolve()
    directory = root / "tool_logs/context-pages"
    archive = root / "tool_logs/context-cache.sqlite3"
    if not directory.is_dir():
        return dict(files=0, original_bytes=0, stored_bytes=0)
    if directory.is_symlink() or directory.parent.is_symlink() or archive.is_symlink():
        raise ValueError("Context cache must stay within the workspace")
    count = before = 0
    with sqlite3.connect(archive) as db:
        db.execute("CREATE TABLE IF NOT EXISTS pages (path TEXT PRIMARY KEY, content BLOB)")
        for path in sorted(directory.iterdir()):
            match = re.fullmatch(r"([a-f0-9]{64})\.(?:json|txt)", path.name)
            if not match or path.is_symlink() or not path.is_file():
                continue
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != match[1]:
                raise ValueError("Context page changed; original retained")
            relative = path.relative_to(root).as_posix()
            packed = zlib.compress(raw, 6)
            db.execute("INSERT OR REPLACE INTO pages VALUES (?,?)", (relative, packed))
            db.commit()
            saved = db.execute("SELECT content FROM pages WHERE path=?", (relative,)).fetchone()[0]
            if zlib.decompress(saved) != raw:
                raise ValueError("Cache archive verification failed; original retained")
            # Commit and verify before unlinking, so interruption cannot lose a page.
            if path.read_bytes() != raw:
                raise ValueError("Context page changed during compaction; original retained")
            path.unlink()
            count += 1
            before += len(raw)
    return dict(files=count, original_bytes=before, stored_bytes=archive.stat().st_size)
