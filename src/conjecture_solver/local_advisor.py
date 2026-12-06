"""Consult step16 at a research decision and bind its review to the strong Worker."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import shlex
import time
from pathlib import Path
from urllib import error, request

from .advisor_observation import (
    RESEARCH_ADVISOR_PROMPT,
    canonical_executor_request,
    executor_advice_block,
    full_executor_observation,
)

MODEL = "Simjecture-Qwen3.5-9B-RL16-Q4_K_M"
ENDPOINT = "http://127.0.0.1:18765"
MAX_OUTPUT = 1024
# On the 8 GiB local runtime even a 62K prompt exceeds the consultation's
# time allowance once readback and generation are included. Measured prefill
# fell below 170 token/s after 40K tokens in the six-hour bow-shock run.
# Keep complete-input conditioning for ordinary requests; use explicit readback for
# larger ones even when the server's physical window could hold them.
FULL_INPUT_TOKEN_LIMIT = 16384
PAGED_INPUT_TOKEN_TARGET = 8192
REVIEW_TOOL = "examine_scientific_advice"


def check_resolution(advice):
    """Check an explicit proposal's own numbers; leave free-form prose unparsed."""
    from .scientific_exploration import Resolution

    start = advice.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(advice[start:])
        if not isinstance(obj, dict):
            return None
        if obj.get("name") == "propose_research_direction":
            obj = obj["arguments"]["direction"]
        resolution = Resolution.model_validate(obj["resolution"])
    except (ValueError, KeyError, TypeError):
        return None
    ratio = resolution.predicted_difference / resolution.measurement_resolution
    if not math.isfinite(ratio):
        return None
    return dict(**resolution.model_dump(), ratio=ratio)


def decision_message(advice, check, coverage=None, provenance=None):
    guidance = (
        "Before acting, independently check decision-critical inequalities, units and "
        "boundary conditions against the research question or receipts. Treat a suggested "
        "tool call as a candidate. Keep useful controls even when a numerical conclusion "
        "fails. If this changes the decision, explain the correction in its existing rationale."
    )
    if check:
        guidance += (
            f" From the advisor's own resolution fields, the predicted difference "
            f"({check['predicted_difference']:.8g}) divided by the stated resolution "
            f"({check['measurement_resolution']:.8g}) is {check['ratio']:.8g}. "
            "Compare this ratio with 1 and verify those inputs independently."
        )
    if coverage:
        guidance += (
            " This suggestion used paged_executor_request_v1 retrieval, not complete-input "
            f"conditioning. {coverage['fully_visible_sources']} of {coverage['source_count']} "
            "archived source views were fully supplied to the advisor; the remainder were "
            "partly supplied or unread. Check any decision-critical omitted evidence in your "
            "own full context. Source visibility does not establish understanding."
        )
    if provenance:
        guidance += "\nAdvisor evidence provenance (workspace-relative paths): " + json.dumps(
            provenance, ensure_ascii=False)
    return executor_advice_block(advice) + "\nWorker verification: " + guidance


def science_file(path):
    path = Path(path)
    admin = {"sources", "index", "readme", "research_brief", "research_guide", "lab", "tool"}
    return path.stem.casefold() not in admin and path.suffix.casefold() in {
        ".txt", ".md", ".csv", ".tsv", ".json", ".jsonl", ".dat",
    } and "tool_logs/context-pages/" not in path.as_posix()


def terminal_scientific_source(command, output):
    """Recognize a successful read of actual primary material in a native terminal receipt."""
    status, _, body = output.partition("\n")
    if status.strip() != "Exit code: 0" or not body.strip() or not isinstance(command, str):
        return None
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|")
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        tokens = list(lexer)
    except ValueError:
        return None
    readers = {"cat", "head", "tail", "grep", "rg", "sed", "awk", "less", "more"}
    program = None
    for token in tokens:
        if token and all(c in ";&|" for c in token):
            program = None
        elif program is None:
            program = Path(token).name
        elif program in readers and not token.startswith("-") and science_file(token):
            return token
    return None


def scientific_boundary(messages):
    """Find the latest completed native observation on which a scientific choice can be based."""
    calls = {}
    for row in messages:
        if row.get("role") == "assistant":
            calls.update({call["id"]: call["function"] for call in row.get("tool_calls", [])})
    for row in reversed(messages):
        if row.get("role") != "tool":
            continue
        call = calls.get(row.get("tool_call_id"), {})
        name = call.get("name")
        args = call.get("arguments") or {}
        try:
            args = json.loads(args) if isinstance(args, str) else args
        except ValueError:
            continue
        if not isinstance(args, dict):
            continue
        output = row.get("content")
        if not isinstance(output, str) or not output.strip():
            continue
        if "Tool call or batch interrupted" in output or output.startswith("Error"):
            continue
        try:
            structured = json.loads(output)
        except ValueError:
            structured = None
        if isinstance(structured, dict) and (
            structured.get("ok") is False or structured.get("error")
        ):
            continue
        if name in {"propose_research_direction", "run_direction_probe", "analyze_research_data"}:
            return {"source_tool": name, "call_id": row["tool_call_id"]}
        if name == "research_direction" and args.get("action") in {
            "propose", "select", "observe", "measure", "reflect",
        }:
            return {"source_tool": name, "action": args["action"], "call_id": row["tool_call_id"]}
        path = None
        if name == "read_file" and science_file(str(args.get("path", ""))):
            path = args["path"]
        if name == "terminal":
            path = terminal_scientific_source(args.get("command"), output)
        if path:
            return {"source_tool": name, "path": path, "call_id": row["tool_call_id"]}
    return None


def decision_boundary(messages, seen=(), seen_evidence=None):
    """Use competing designs or new measured outcomes to identify a scientific choice."""
    seen_evidence = seen_evidence or {}
    functions = {
        call["id"]: call["function"]
        for row in messages if row.get("role") == "assistant"
        for call in row.get("tool_calls") or []
    }
    for row in reversed(messages):
        if row.get("role") != "tool":
            continue
        call = functions.get(row.get("tool_call_id"), {})
        if call.get("name") not in {"research_direction", "analyze_research_data"}:
            continue
        try:
            output = json.loads(row.get("content", ""))
        except (TypeError, ValueError):
            continue
        if not isinstance(output, dict) or output.get("ok") is False or output.get("error"):
            continue
        choices = []
        observed = {}
        for node in output.get("nodes", []):
            if node.get("kind") != "direction":
                continue
            if (
                node.get("status") in {"open", "active"}
                and node.get("test") and node.get("mechanism")
            ):
                choices.append({
                    key: node.get(key) for key in (
                        "mechanism", "observable", "test", "controls", "predictions", "outcomes",
                    )
                })
            for result in node.get("observations") or []:
                if result.get("status") in {"checked_diagnostic", "checked_observation"}:
                    values = result.get("observed_metrics") or {}
                    if values:
                        observed[result["experiment"]] = values
        for measured in output.get("rows", []):
            if measured.get("execution") != "succeeded":
                continue
            values = {
                name: cell["value"] for name, cell in (measured.get("metrics") or {}).items()
                if cell.get("status") == "available" and cell.get("value") is not None
            }
            if values and measured.get("id"):
                observed[measured["id"]] = values
        alternatives = sorted({json.dumps(c, sort_keys=True, ensure_ascii=False) for c in choices})
        for exp, values in list(observed.items()):
            if all(value == seen_evidence.get(exp, {}).get(key) for key, value in values.items()):
                del observed[exp]
        if observed:
            # A fresh receipt changes what can be inferred. Re-reading the tree versus the same
            # measured result must not spend another consultation on the same evidence.
            basis = {"measured": observed}
            kind = "measured_result"
        elif len(alternatives) >= 2:
            basis = {"alternatives": alternatives}
            kind = "competing_directions"
        else:
            continue
        digest = hashlib.sha256(canonical_executor_request(basis)).hexdigest()
        if digest in seen:
            return None
        return dict(
            source_tool=call["name"], call_id=row["tool_call_id"], kind=kind,
            decision_sha256=digest,
            evidence=observed,
        )
    return None


def review_tool():
    from smolagents import tool

    @tool
    def examine_scientific_advice(
        advice_id: str, decision: str, retained: str, rationale: str,
    ) -> str:
        """Record the strong researcher's decision on a pending 9B suggestion.

        Args:
            advice_id: ID supplied with the advisory message.
            decision: adopt, revise, or reject.
            retained: Specific usable part and any correction; empty if rejected.
            rationale: Scientific grounds for the decision.
        """
        # The native dispatcher validates and records the first call before any actions run.
        return json.dumps({"advice_id": advice_id, "decision": decision}, ensure_ascii=False)

    return examine_scientific_advice


class WorkerAdvisor:
    def __init__(self, mode, deadline, emit):
        self.mode = mode
        self.deadline = deadline
        self.emit = emit
        self.consulted = False
        self.at_decision = False
        self.pending = None
        self.followup = None
        self.state_file = None
        self.root = None
        self.last_oversize = None
        self.seen = set()
        self.seen_evidence = {}
        self.history_file = None

    @classmethod
    def for_study(cls, root, deadline, emit, *, study_turn=None):
        root = Path(root)
        manifest = root.parent / "research.json"
        if root.name != "research" or not manifest.is_file():
            return None
        if study_turn is not None:
            purpose = Path(study_turn) / "purpose.json"
            if purpose.is_file() and json.loads(purpose.read_text()).get("role") in {
                "report_writer",
                "report_reviewer",
            }:
                return None
        config = json.loads(manifest.read_text())
        if config.get("workflow_policy", "reviewed") == "science_first":
            return None
        mode = config.get("scientific_taste", {}).get("local_advisor")
        if mode not in ("active", "shadow"):
            return None
        instance = cls(mode, deadline, emit)
        instance.at_decision = True
        instance.root = root
        instance.history_file = root.parent / "supervisor" / "advisor-decisions.json"
        if instance.history_file.is_file():
            data = json.loads(instance.history_file.read_text())
            instance.seen = set(data["decisions"] if isinstance(data, dict) else data)
            if isinstance(data, dict):
                instance.seen_evidence = data.get("evidence", {})
        if mode == "active":
            instance.state_file = root.parent / "supervisor" / "pending-advisor-review.json"
            if instance.state_file.is_file():
                saved = json.loads(instance.state_file.read_text())
                if saved.get("phase") == "reviewed":
                    instance.followup = saved
                else:
                    instance.pending = saved
                instance.consulted = True
        return instance

    def review_batch(self, calls):
        """Validate the Worker decision synchronously, before its parallel tool dispatch."""
        reviews = [call for call in calls if call["function"]["name"] == REVIEW_TOOL]
        if self.pending is None:
            if reviews:
                raise ValueError("There is no pending advisor suggestion to review")
            return None
        if not reviews or reviews != [calls[0]]:
            raise ValueError("Call examine_scientific_advice first, then the actions you choose")
        args = calls[0]["function"].get("arguments")
        if isinstance(args, str):
            args = json.loads(args)
        required = {"advice_id", "decision", "retained", "rationale"}
        if not isinstance(args, dict) or set(args) != required or not all(
            isinstance(args[k], str) for k in required
        ):
            raise ValueError("Supply the advice ID, decision, retained part and scientific reason")
        if args["advice_id"] != self.pending["id"] or args["decision"] not in {
            "adopt", "revise", "reject",
        }:
            raise ValueError("Review the current advice ID and choose adopt, revise or reject")
        if not args["rationale"].strip() or (
            bool(args["retained"].strip()) == (args["decision"] == "reject")
        ):
            raise ValueError("Give scientific grounds and specify precisely what you retain")
        record = dict(**args, review_call_id=calls[0]["id"],
                      action_call_ids=[c["id"] for c in calls[1:]])
        self.emit("local_advisor_review", **record)
        self.pending = None
        self.followup = None
        if args["decision"] in {"adopt", "revise"}:
            self.followup = dict(phase="reviewed", **record)
        self.save_followup()
        return record

    def save_followup(self):
        if self.state_file is None:
            return
        if self.followup is None:
            self.state_file.unlink(missing_ok=True)
        else:
            from .research_service import put

            put(self.state_file, self.followup)

    def record_followup(self, event, review):
        """Bind actual next actions to a reviewed suggestion; a receipt is not causal proof."""
        if not self.followup or event.tool_call.name in {REVIEW_TOOL, "final_answer"}:
            return
        name = event.tool_call.name
        raw = str(event.observation)
        try:
            result = json.loads(raw)
        except ValueError:
            result = None
        result = result if isinstance(result, dict) else {}
        experiment = (
            result.get("id") if name in {"run_direction_probe", "analyze_research_data"} else None
        )
        if not isinstance(experiment, str) or not experiment.startswith("exp_"):
            experiment = None
        self.emit(
            "local_advisor_followup_action",
            advice_id=self.followup["advice_id"],
            review_call_id=self.followup["review_call_id"],
            decision=self.followup["decision"],
            relation="same_review_batch" if review else "subsequent_action",
            call_id=event.id,
            tool=name,
            observation_sha256=hashlib.sha256(raw.encode()).hexdigest(),
            experiment=experiment,
            receipt_status=result.get("status") if experiment else None,
        )
        if experiment:
            self.followup = None
            self.save_followup()

    def with_pending(self, original):
        p = self.pending
        text = (
            p["message"] + "\nAdvice ID: " + p["id"]
            + ". Before executing tools, make examine_scientific_advice your first tool call. "
            "Adopt, revise or reject the suggestion with scientific reasons. "
            "You may include the chosen actions after it in the same response."
        )
        return dict(original, messages=[*original["messages"], {"role": "user", "content": text}])

    def prepare(self, original, request_id):
        if self.pending:
            return self.with_pending(original)
        boundary = (
            decision_boundary(original["messages"], self.seen, self.seen_evidence)
            if self.at_decision else None
        )
        if self.followup and boundary is None:
            followup = self.followup
            context = (
                f"Earlier 9B advice {followup['advice_id']} was reviewed as "
                f"{followup['decision']}. Retained element: {followup['retained']}. "
                f"Worker rationale: {followup['rationale']}. Continue the actual research "
                "decision from current evidence. The next actions and first registered "
                "experiment can be traced back to this review."
            )
            return dict(original, messages=[
                *original["messages"], {"role": "user", "content": context},
            ])
        if self.consulted and not self.at_decision:
            return original
        if self.at_decision and boundary is None:
            return original
        request_bytes = canonical_executor_request(original)
        request_size = len(request_bytes)
        original_request_hash = hashlib.sha256(request_bytes).hexdigest()
        if self.last_oversize and (
            self.last_oversize[1] == (boundary or {}).get("decision_sha256")
            and request_size >= self.last_oversize[0]
        ):
            return original
        self.consulted = True
        started = time.monotonic()
        # Give the executor time to use the advice within the same turn.
        deadline = started + min(480, (self.deadline - time.time()) / 3)
        record = dict(mode=self.mode, request_id=request_id, model=MODEL)
        record["original_chat_sha256"] = original_request_hash
        record["advisor_chat_sha256"] = original_request_hash
        if boundary:
            record["scientific_boundary"] = boundary
        result = original
        archive = None
        transcript = []

        def call(route, payload=None):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Advisor time allocation exhausted")
            data = None if payload is None else json.dumps(payload, allow_nan=False).encode()
            req = request.Request(
                ENDPOINT + route, data=data, headers={"Content-Type": "application/json"}
            )
            # Local research data stays on the fixed loopback route, including on machines
            # with an outbound HTTP proxy. Never follow an endpoint redirect.
            with local_http.open(req, timeout=remaining) as response:
                return json.load(response)

        try:
            if "input" in original or {"extra_headers", "api_key"} & original.keys():
                raise ValueError("Unsupported worker transport fields")
            props = call("/props")
            capacity = int(props["default_generation_settings"]["n_ctx"])
            # The GPU service reports its Windows path to the WSL client.
            basename = props.get("model_path", "").replace(chr(92), "/").split("/")[-1]
            if basename.casefold() != (MODEL + ".gguf").casefold():
                raise ValueError("Unexpected local model")

            def preflight(chat):
                rendered = call("/apply-template", chat)["prompt"]
                record["rendered_prompt_bytes"] = len(rendered.encode())
                tokens = call(
                    "/tokenize", dict(content=rendered, add_special=True, parse_special=True)
                )["tokens"]
                return len(tokens)

            # Rename only the transport key. Keep this identity bound to the ORIGINAL
            # complete request, including when the advisor later uses a paged protocol.
            payload = dict(original)
            payload["input"] = payload.pop("messages")
            observation = full_executor_observation(payload)
            record.update(
                observation_schema=observation["observation_schema"],
                executor_request_sha256=observation["executor_request_sha256"],
                executor_payload_bytes=len(canonical_executor_request(payload)),
                observation_bytes=len(json.dumps(observation, ensure_ascii=False).encode()),
                input_encoding="chat_completions_messages_as_input_v1",
                context_limit=capacity,
            )
            chat = dict(messages=[
                {"role": "system", "content": RESEARCH_ADVISOR_PROMPT},
                {"role": "user", "content": json.dumps(
                    observation, ensure_ascii=False, sort_keys=True)},
            ], chat_template_kwargs={"enable_thinking": False})
            token_count = preflight(chat)
            physical_overflow = token_count + MAX_OUTPUT > capacity
            if self.root and (physical_overflow or token_count > FULL_INPUT_TOKEN_LIMIT):
                from .advisor_context import (
                    CONTROL_INSTRUCTION,
                    PAGED_SCHEMA,
                    PAGING_PROMPT,
                    AdvisorArchive,
                    control_format,
                )

                archive = AdvisorArchive(self.root, observation)
                record.update(
                    original_prompt_tokens_preflight=token_count,
                    original_observation_bytes=record["observation_bytes"],
                    observation_schema=PAGED_SCHEMA,
                    input_encoding="frozen_executor_archive_readback_v1",
                    complete_request_path=archive.request_path,
                    context_manifest=archive.manifest_path,
                    full_request_conditioned=False,
                    paging_trigger="physical_context_limit" if physical_overflow else
                        "local_prefill_time_budget",
                    full_input_token_limit=FULL_INPUT_TOKEN_LIMIT,
                    readback_control="constrained_json_v1",
                )
                # Leave room for actual readback and tool-call turns, not just generation.
                target = min(PAGED_INPUT_TOKEN_TARGET, max(0, (capacity - MAX_OUTPUT) // 2))
                record["initial_page_token_target"] = target
                byte_budget = min(98304, max(2048, target * 3))
                while True:
                    packet = archive.packet(byte_budget, boundary)
                    chat = dict(messages=[
                        {"role": "system", "content":
                            RESEARCH_ADVISOR_PROMPT + "\n\n" + PAGING_PROMPT},
                        {"role": "user", "content": json.dumps(packet, ensure_ascii=False)},
                        {"role": "user", "content": CONTROL_INSTRUCTION},
                    ], response_format=control_format(allow_finish=False),
                        chat_template_kwargs={"enable_thinking": False})
                    token_count = preflight(chat)
                    if token_count <= target or byte_budget <= 2048:
                        break
                    byte_budget = max(2048, byte_budget // 2)
                archive.mark_visible(part for source in packet["visible_sources"]
                                     for part in source["ranges"])
                record["advisor_chat_sha256"] = hashlib.sha256(
                    canonical_executor_request(chat)).hexdigest()
                record["observation_bytes"] = len(json.dumps(packet, ensure_ascii=False).encode())

            from .advisor_context import (
                CONTROL_INSTRUCTION,
                FINAL_INSTRUCTION,
                MAX_TOOL_CALLS,
                MAX_TOOL_ROUNDS,
                advice_format,
                control_format,
            )

            tool_count = 0
            read_allowance = min(65536, max(0, (capacity - MAX_OUTPUT) * 2 // 3))
            advice = None
            phase = "retrieval" if archive else "advice"
            for round_index in range(MAX_TOOL_ROUNDS + 1):
                record["prompt_tokens_preflight"] = token_count
                if token_count + MAX_OUTPUT > capacity:
                    record["status"] = "context_limit"
                    break
                response = call(
                    "/v1/chat/completions",
                    dict(
                        **chat,
                        model=MODEL,
                        max_tokens=256 if phase == "retrieval" else MAX_OUTPUT,
                        temperature=0.0 if phase == "retrieval" else 0.7,
                        stream=False,
                    ),
                )
                choice = response["choices"][0]
                usage = response["usage"]
                transcript.append({"chat": json.loads(json.dumps(chat)), "response": response,
                                   "prompt_tokens_preflight": token_count})
                totals = record.setdefault("usage", {})
                for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    totals[key] = totals.get(key, 0) + usage.get(key, 0)
                record.update(finish_reason=choice.get("finish_reason"),
                              inference_calls=round_index + 1)
                if response.get("timings"):
                    record.setdefault("inference_timings", []).append(response["timings"])
                if abs(usage["prompt_tokens"] - token_count) > 1:
                    record["status"] = "input_length_mismatch"
                    break
                message = choice["message"]
                if phase == "retrieval":
                    if choice.get("finish_reason") != "stop" or message.get("tool_calls"):
                        record["status"] = "incomplete_retrieval"
                        break
                    control = json.loads(message.get("content") or "")
                    fields = {"operation", "source_id", "offset", "max_bytes", "query", "limit"}
                    if not isinstance(control, dict) or set(control) != fields:
                        raise ValueError("Expected a constrained advisor archive control object")
                    name = control["operation"]
                    chat["messages"].append({"role": "assistant", "content": message["content"]})
                    if name != "finish":
                        parameters = {
                            "read_advisor_source": ("source_id", "offset", "max_bytes"),
                            "search_advisor_sources": ("query", "offset", "limit"),
                            "list_advisor_sources": ("offset", "limit"),
                        }
                        try:
                            if name not in parameters or tool_count >= MAX_TOOL_CALLS:
                                raise ValueError(
                                    "Only bounded, read-only archive operations are allowed")
                            tool_count += 1
                            args = {key: control[key] for key in parameters[name]}
                            before = len(archive.calls)
                            returned = archive.invoke(name, args, max_bytes=read_allowance)
                            if len(archive.calls) > before:
                                read_allowance -= sum(r["end_offset"] - r["offset"]
                                                      for r in archive.calls[-1]["ranges"])
                        except (ValueError, TypeError, KeyError) as exc:
                            returned = {"error": str(exc)}
                        chat["messages"].append({
                            "role": "user", "content": json.dumps(
                                {"advisor_archive_result": returned}, ensure_ascii=False),
                        })
                    has_read = any(entry["ranges"] for entry in archive.calls)
                    if (name == "finish" or round_index == MAX_TOOL_ROUNDS - 1
                            or tool_count >= MAX_TOOL_CALLS or read_allowance < 32):
                        if not has_read:
                            record["status"] = "retrieval_failed"
                            break
                        phase = "advice"
                        chat["response_format"] = advice_format()
                        chat["messages"].append({"role": "user", "content": FINAL_INSTRUCTION})
                    else:
                        chat["response_format"] = control_format(allow_finish=has_read)
                        chat["messages"].append({"role": "user", "content": CONTROL_INSTRUCTION})
                    token_count = preflight(chat)
                    continue
                raw = (message.get("content") or "").strip()
                if choice.get("finish_reason") != "stop" or message.get("tool_calls"):
                    record["status"] = "incomplete_output"
                    break
                advice = json.loads(raw)["advice"] if archive else raw
                if not isinstance(advice, str):
                    raise ValueError("Expected advice text")
                advice = advice.strip()
                if choice.get("finish_reason") != "stop" or not advice:
                    record["status"] = "incomplete_output"
                elif advice == "<NO_ADVICE>":
                    record["status"] = "abstained"
                else:
                    record.update(advice=advice, status=self.mode)
                    check = check_resolution(advice)
                    if check:
                        record["resolution_check"] = check
                    if self.mode == "active":
                        self.pending = dict(id=request_id, message=decision_message(
                            advice, check, archive.coverage() if archive else None,
                            archive.provenance() if archive else None))
                        if self.state_file is not None:
                            from .research_service import put

                            self.state_file.parent.mkdir(parents=True, exist_ok=True)
                            put(self.state_file, self.pending)
                        result = self.with_pending(original)
                        record["prepared_chat_sha256"] = hashlib.sha256(
                            canonical_executor_request(result)
                        ).hexdigest()
                break
            if record.get("status") == "context_limit" and self.at_decision:
                self.last_oversize = (request_size, (boundary or {}).get("decision_sha256"))
                self.consulted = False
            if boundary and record.get("status") in {"active", "shadow", "abstained"}:
                self.seen.add(boundary["decision_sha256"])
                if self.history_file is not None:
                    from .research_service import put

                    self.history_file.parent.mkdir(parents=True, exist_ok=True)
                    for exp, values in boundary["evidence"].items():
                        self.seen_evidence.setdefault(exp, {}).update(values)
                    put(self.history_file, {
                        "decisions": sorted(self.seen), "evidence": self.seen_evidence,
                    })
        except (
            OSError,
            http.client.HTTPException,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
        ) as exc:
            record.update(status="unavailable", error_type=type(exc).__name__)
            if isinstance(exc, error.HTTPError):
                record["http_status"] = exc.code
        if archive:
            from .workspace_protocol import context_page

            record.update(retrieval_calls=archive.calls, source_coverage=archive.coverage())
            try:
                record["readback_transcript"] = context_page(
                    self.root, canonical_executor_request({"turns": transcript}), ".json")
            except OSError:
                record["transcript_save_failed"] = True
        self.emit("local_scientific_advisor", seconds=time.monotonic() - started, **record)
        return result


class LocalOnly(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


local_http = request.build_opener(request.ProxyHandler({}), LocalOnly())
