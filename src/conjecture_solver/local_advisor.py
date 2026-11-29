"""Consult step16 at a research decision and bind its review to the strong Worker."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import shlex
import time
from copy import deepcopy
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
REVIEW_TOOL = "examine_scientific_advice"


def check_resolution(advice):
    """Check an explicit proposal's own numbers; leave free-form prose unparsed."""
    from .autonomous_exploration import Resolution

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


def decision_message(advice, check):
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


def decision_boundary(messages):
    """Use competing designs or new measured outcomes to identify a scientific choice."""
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
        return dict(
            source_tool=call["name"], call_id=row["tool_call_id"], kind=kind,
            decision_sha256=hashlib.sha256(canonical_executor_request(basis)).hexdigest(),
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
        mode = json.loads(manifest.read_text()).get("scientific_taste", {}).get("local_advisor")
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
        boundary = decision_boundary(original["messages"]) if self.at_decision else None
        if boundary and (
            boundary["decision_sha256"] in self.seen or (
                boundary["evidence"] and all(
                    cell == self.seen_evidence.get(experiment, {}).get(key)
                    for experiment, values in boundary["evidence"].items()
                    for key, cell in values.items()
                )
            )
        ):
            boundary = None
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

            def preflight(original):
                # The built-in executor uses Chat Completions. Rename only its message-list
                # key for the training observation; the original body is exactly recoverable.
                payload = dict(original)
                payload["input"] = payload.pop("messages")
                observation = full_executor_observation(payload)
                record.update(
                    observation_schema=observation["observation_schema"],
                    executor_request_sha256=observation["executor_request_sha256"],
                    executor_payload_bytes=len(canonical_executor_request(payload)),
                    observation_bytes=len(json.dumps(
                        observation, ensure_ascii=False, sort_keys=True
                    ).encode()),
                    input_encoding="chat_completions_messages_as_input_v1",
                )
                messages = [
                    {"role": "system", "content": RESEARCH_ADVISOR_PROMPT},
                    {
                        "role": "user",
                        "content": json.dumps(observation, ensure_ascii=False, sort_keys=True),
                    },
                ]
                chat = dict(messages=messages, chat_template_kwargs={"enable_thinking": False})
                rendered = call("/apply-template", chat)["prompt"]
                record["rendered_prompt_bytes"] = len(rendered.encode())
                tokens = call(
                    "/tokenize", dict(content=rendered, add_special=True, parse_special=True)
                )["tokens"]
                return chat, len(tokens)

            chat, token_count = preflight(original)
            if token_count + MAX_OUTPUT > capacity and boundary and self.root:
                from .workspace_protocol import page_scientific_history

                advisor_request = deepcopy(original)
                pages = {}
                count = page_scientific_history(self.root, advisor_request["messages"], pages)
                if count:
                    record.update(
                        original_prompt_tokens_preflight=token_count,
                        original_executor_request_sha256=record["executor_request_sha256"],
                        advisor_chat_sha256=hashlib.sha256(
                            canonical_executor_request(advisor_request)
                        ).hexdigest(),
                        paged_tool_results=count,
                        context_page_files=sorted({
                            f"tool_logs/context-pages/{digest}.txt" for _, digest in pages
                        }),
                    )
                    chat, token_count = preflight(advisor_request)

            record.update(context_limit=capacity, prompt_tokens_preflight=token_count)
            if token_count + MAX_OUTPUT > capacity:
                record["status"] = "context_limit"
                if self.at_decision:
                    # A genuinely shorter common Worker request can be consulted later.
                    self.last_oversize = (request_size, (boundary or {}).get("decision_sha256"))
                    self.consulted = False
            else:
                response = call(
                    "/v1/chat/completions",
                    dict(
                        **chat,
                        model=MODEL,
                        max_tokens=MAX_OUTPUT,
                        temperature=0.7,
                        stream=False,
                    ),
                )
                if boundary:
                    self.seen.add(boundary["decision_sha256"])
                    if self.history_file is not None:
                        from .research_service import put

                        self.history_file.parent.mkdir(parents=True, exist_ok=True)
                        for exp, values in boundary["evidence"].items():
                            self.seen_evidence.setdefault(exp, {}).update(values)
                        put(self.history_file, {
                            "decisions": sorted(self.seen), "evidence": self.seen_evidence,
                        })
                choice = response["choices"][0]
                usage = response["usage"]
                record.update(usage=usage, finish_reason=choice.get("finish_reason"))
                advice = (choice["message"].get("content") or "").strip()
                if abs(usage["prompt_tokens"] - token_count) > 1:
                    record["status"] = "input_length_mismatch"
                elif choice.get("finish_reason") != "stop" or not advice:
                    record["status"] = "incomplete_output"
                elif advice == "<NO_ADVICE>":
                    record["status"] = "abstained"
                else:
                    record.update(advice=advice, status=self.mode)
                    check = check_resolution(advice)
                    if check:
                        record["resolution_check"] = check
                    if self.mode == "active":
                        self.pending = dict(id=request_id, message=decision_message(advice, check))
                        if self.state_file is not None:
                            from .research_service import put

                            self.state_file.parent.mkdir(parents=True, exist_ok=True)
                            put(self.state_file, self.pending)
                        result = self.with_pending(original)
                        record["prepared_chat_sha256"] = hashlib.sha256(
                            canonical_executor_request(result)
                        ).hexdigest()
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
        self.emit("local_scientific_advisor", seconds=time.monotonic() - started, **record)
        return result


class LocalOnly(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


local_http = request.build_opener(request.ProxyHandler({}), LocalOnly())
