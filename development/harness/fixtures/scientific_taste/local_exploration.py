"""Let a local model choose pendulum measurements and interpret their actual native receipts."""

import argparse
import ipaddress
import json
import shutil
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from conjecture_solver.research_service import Lab, ResearchService

from .directed_exploration import GOAL, PROTOCOL, direction, observe


def ask(base, model, message, fields, timeout):
    properties = {key: {"type": value} for key, value in fields.items()}
    schema = {
        "type": "object",
        "properties": properties,
        "required": list(fields),
        "additionalProperties": False,
    }
    body = {
        "model": model,
        "messages": [{"role": "user", "content": message}],
        "temperature": 0,
        "max_tokens": 900,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "decision", "strict": True, "schema": schema},
        },
    }
    request = Request(
        base.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=timeout) as response:
        record = json.load(response)
    choice = record["choices"][0]
    if choice["finish_reason"] != "stop":
        raise ValueError("The model did not complete its structured decision")
    return json.loads(choice["message"]["content"]), record.get("usage")


def run(root, base, model, budget):
    if root.exists() and any(root.iterdir()):
        raise ValueError("Choose a new or empty output directory for the local model study")
    hostname = urlsplit(base).hostname
    if not hostname or (hostname != "localhost" and not ipaddress.ip_address(hostname).is_loopback):
        raise ValueError("Choose a loopback inference endpoint for this local demonstration")
    if budget < 60:
        raise ValueError("Allow at least 60 seconds for measurement and handoff")
    service = ResearchService.create(
        root,
        GOAL,
        completion_policy="explore",
        wall_seconds=budget,
        report_reserve_seconds=15,
        execution_backend="process-cooperative",
    )
    service.freeze_protocol(PROTOCOL)
    shutil.copyfile(
        Path(__file__).with_name("pendulum_probe.py"), service.work / "pendulum_probe.py"
    )
    lab = Lab(root)
    context = (
        GOAL + " " + PROTOCOL + " You have one or at most two distinct release conditions. "
        "Choose angles from rest between 0 and 120 degrees. Obtain a useful human "
        "measurement decision. Predict the fractional excess relative to linear theory "
        "as a decimal. No angle or scientific conclusion is preselected."
    )
    steps = []
    measures = []
    handoff = None
    fields = {
        "angle_degrees": "number",
        "predicted_fractional_excess": "number",
        "reason": "string",
        "if_detectable": "string",
        "if_below_resolution": "string",
    }

    def decision(prompt, shape, cutoff):
        seconds = cutoff - time.time()
        if seconds <= 0:
            raise TimeoutError("Time reserved for handoff")
        response, usage = ask(base, model, prompt, shape, seconds)
        steps.append({"prompt": prompt, "response": response, "usage": usage})
        return response

    try:
        plan = decision(
            context + " Choose the first high-value test.",
            fields,
            service.manifest["deadline"] - 15,
        )
        for ordinal in (1, 2):
            angle = float(plan["angle_degrees"])
            if not 0 < angle < 120 or any(abs(angle - m["angle_deg"]) < 0.01 for m in measures):
                raise ValueError("Invalid or repeated release angle selected by the model")
            name = f"direction_model_{ordinal}"
            spec = direction(
                name,
                "direction_model_1" if measures else "root",
                f"Evaluate a release at {angle} degrees",
                angle,
                plan["reason"],
                float(plan["predicted_fractional_excess"]),
                1.0,
                [measures[-1]["receipt"]] if measures else [],
            )
            spec["outcomes"]["resolved"]["decision"] = plan["if_detectable"]
            spec["outcomes"]["unresolved"]["decision"] = plan["if_below_resolution"]
            if measures:
                spec["discrimination_test"] = dict(
                    parameter="Release angle from rest",
                    threshold="A 1% period displacement on the timing apparatus",
                    opposite_decisions=plan["if_detectable"] + " / " + plan["if_below_resolution"],
                )
            measures.append(observe(lab, spec, angle))
            feedback = context + " Actual verified native solver receipts: " + json.dumps(measures)
            remaining = service.manifest["deadline"] - time.time()
            can_continue = ordinal == 1 and remaining > 30
            prompt = feedback + (
                " Decide if testing one more scientifically distinct angle would change what a "
                "human should measure. Choose continue_study false if the result is adequate. "
                if can_continue
                else " Prepare the finite evidence-based handoff now. "
            )
            prompt += (
                "Give the measured numbers, decision, limitation and remaining question. "
                "Identify the next specific test, what limits its usefulness or feasibility now, "
                "and when it should be reconsidered. Use one short sentence for each text field."
            )
            shape = {
                "recommendation": "string",
                "limitation": "string",
                "open_question": "string",
                "next_test": "string",
                "blocker": "string",
                "reconsider_when": "string",
            }
            if can_continue:
                shape.update(continue_study="boolean", **fields)
            followup = decision(prompt, shape, service.manifest["deadline"] - 2)
            more = can_continue and followup["continue_study"]
            lab.explore(
                "reflect",
                {
                    "direction": name,
                    "finding": followup["recommendation"],
                    "decision": "pivot" if more else "close",
                    "next_question": followup["open_question"],
                    "evidence_refs": [measures[-1]["receipt"]],
                },
            )
            if not more:
                handoff = dict(
                    summary=followup["recommendation"],
                    limitations=[followup["limitation"]],
                    open_questions=[followup["open_question"]],
                    continuation_assessment={
                        "tests": [
                            {
                                "test": followup["next_test"],
                                "blocker": followup["blocker"],
                                "reconsider_when": followup["reconsider_when"],
                            }
                        ]
                    },
                )
                break
            plan = followup
    except (ValueError, OSError, TimeoutError, KeyError) as exc:
        current = lab.explore("checkpoint")
        eligible = set(current["handoff_requirements"]["directions"])
        tests = [
            {"test": node["test"], "direction": node["id"]}
            for node in current["nodes"]
            if node["id"] in eligible
        ] or [{"test": "Obtain the next timing decision using the actual pendulum receipts."}]
        for test in tests:
            test.update(
                blocker=f"The local demonstration stopped at {type(exc).__name__}: {exc}"[:2400],
                reconsider_when="The error is resolved and compute time is available.",
            )
        handoff = dict(
            continuation_assessment={"tests": tests},
            summary="The local model run ended with the available receipt record.",
            limitations=[f"{type(exc).__name__}: {exc}"],
            open_questions=[GOAL],
        )
    tree = lab.explore("deliver", handoff)
    record = {
        "model": model,
        "decisions": steps,
        "measurements": measures,
        "delivery": tree["delivery"],
        "scope": "Local model decisions with a supplied solver and structured prompts",
    }
    (root / "model-decisions.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="Loopback OpenAI-compatible /v1 URL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wall-seconds", type=int, default=180)
    args = parser.parse_args()
    result = run(args.output.resolve(), args.base_url, args.model, args.wall_seconds)
    print(
        json.dumps(
            {
                "decisions": len(result["decisions"]),
                "measurements": result["measurements"],
                "delivery": result["delivery"]["status"],
            }
        )
    )


if __name__ == "__main__":
    main()
