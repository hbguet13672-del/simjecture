"""Optional step16 advice at the first model decision of each built-in research worker turn."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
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


class WorkerAdvisor:
    def __init__(self, mode, deadline, emit):
        self.mode = mode
        self.deadline = deadline
        self.emit = emit
        self.consulted = False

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
        return cls(mode, deadline, emit) if mode in ("active", "shadow") else None

    def prepare(self, original, request_id):
        if self.consulted:
            return original
        self.consulted = True
        started = time.monotonic()
        # Give the executor time to use the advice within the same turn.
        deadline = started + min(480, (self.deadline - time.time()) / 3)
        record = dict(mode=self.mode, request_id=request_id, model=MODEL)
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
            # The built-in executor uses Chat Completions. Rename only its message-list
            # key for the training observation; the original body is exactly recoverable.
            payload = dict(original)
            payload["input"] = payload.pop("messages")
            observation = full_executor_observation(payload)
            record.update(
                observation_schema=observation["observation_schema"],
                executor_request_sha256=observation["executor_request_sha256"],
                original_chat_sha256=hashlib.sha256(
                    canonical_executor_request(original)
                ).hexdigest(),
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
            props = call("/props")
            capacity = int(props["default_generation_settings"]["n_ctx"])
            # The GPU service reports its Windows path to the WSL client.
            basename = props.get("model_path", "").replace(chr(92), "/").split("/")[-1]
            if basename.casefold() != (MODEL + ".gguf").casefold():
                raise ValueError("Unexpected local model")
            rendered = call("/apply-template", chat)["prompt"]
            tokens = call(
                "/tokenize", dict(content=rendered, add_special=True, parse_special=True)
            )["tokens"]
            record.update(context_limit=capacity, prompt_tokens_preflight=len(tokens))
            if len(tokens) + MAX_OUTPUT > capacity:
                record["status"] = "context_limit"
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
                choice = response["choices"][0]
                usage = response["usage"]
                record.update(usage=usage, finish_reason=choice.get("finish_reason"))
                advice = (choice["message"].get("content") or "").strip()
                if abs(usage["prompt_tokens"] - len(tokens)) > 1:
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
                        result = dict(
                            original,
                            messages=[
                                *original["messages"],
                                {"role": "user", "content": decision_message(advice, check)},
                            ],
                        )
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
