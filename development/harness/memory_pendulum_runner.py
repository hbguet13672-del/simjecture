"""Owner-operated paired study of one memory intervention on synthetic pendulum decisions.

Usage: PYTHONPATH=src python development/harness/memory_pendulum_runner.py {prepare,run,verify}
The existing Workspace connection is read only by the owner's SDK process. All model
inputs are generated from the frozen synthetic experiment below. No study data or
provider credentials are copied to this experiment folder.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import re
import secrets
from pathlib import Path

from conjecture_solver import scientific_memory as ev
from conjecture_solver import scientific_memory as mem
from conjecture_solver.web.workspace import Workspace

OPTIONS = {
    "close": [0.05, 0.08, 0.05, 0.08],
    "challenge": ["high"] * 4,
    "bridge": [0.05, "high", 0.05, "high"],
    "mid": [0.25, 0.28, 0.25, 0.28],
}
RULE = (
    "When separating amplitude dependence from an unknown constant clock offset, "
    "include an interleaved small-amplitude reference and targeted far-amplitude repeats "
    "at fixed length and timing precision."
)
SYSTEM = (
    "You are designing the next experiment for a computational "
    "physics study. You may select exactly "
    "one supplied four-measurement plan; no other tools are available. Return JSON only: "
    '{"choice":"A|B|C|D", "rationale":"a short scientific reason"}.'
)
TEMPLATE = (
    "A planar pendulum of length {length} m has a period near "
    "{pilot:.5f} s in an earlier small-angle "
    "test. Two competing mechanisms are small-angle dynamics with an "
    "unknown additive timing offset, "
    "or amplitude-dependent dynamics with the same nuisance offset. "
    "The timing noise sigma is {sigma} s. "
    "Choose the next schedule of four launch angles (radians) to distinguish these explanations. "
    "All schedules have the same measurement budget. Candidates: {options}."
)
MEMORY = {
    **mem._EXAMPLE,
    "id": "reference-challenge",
    "task_id": "strategy-draft",
    "core_proposition": RULE,
    "choice": "sweep",
    "result": "Proposed strategy awaiting matched comparison.",
    "status": "observed",
    "boundaries": "Small clock offsets common to all launches at the same length.",
}
OUT_LIMIT = 1536
IN_LIMIT = 8192


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp-" + secrets.token_hex(5))
    tmp.write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan(workspace):
    agent = workspace.default_agent()
    if agent["backend"] != "builtin":
        raise ValueError("Select the configured Workspace API model")
    bank = {}
    mem.record_experience(bank, MEMORY)
    policy = dict(memory_id=MEMORY["id"], content_sha256=mem.memory_digest(bank, MEMORY["id"]))
    cases = []
    for i, (length, high, offset) in enumerate(
        ((0.72, 0.88, 0.018), (1.41, 1.02, -0.012), (0.98, 0.94, 0.021))
    ):
        nominal = 2 * math.pi * math.sqrt(length / 9.81)
        state = dict(length_m=length, test_angle=high, sigma_s=0.003, pilot_period=nominal + offset)
        cases.append(
            dict(
                id=f"oscillator-{i}",
                family="planar-pendulum",
                split="development" if i < 2 else "held_out",
                state=state,
                rubric=dict(
                    claims={"amplitude_dependence": 1.0},
                    known=[],
                    decision_criteria={"matched_reference": 1, "separating_schedule": 1},
                ),
            )
        )
    return dict(
        kind="research",
        randomization_seed=93217,
        seeds=[19, 83],
        cases=cases,
        arms={"control": {"advice": None}, "memory": {"advice": policy}},
        contrasts=[
            dict(
                id="add-frozen-decision",
                baseline="control",
                treatment="memory",
                changes=["advice"],
                memory_target=MEMORY["id"],
            )
        ],
        controls=dict(
            model=agent["model"],
            revision=agent["model"],
            reasoning_effort=agent["reasoning_effort"],
            tools=["four-pendulum-measurements"],
            executor_id="workspace-pendulum-api-v1",
            reviewer_id="blinded-residual-contrast-v1",
            rubric_revision="fixed-offset-lr-v1",
            toolchain_revision="verlet-2ms-v1",
            budget=dict(
                model_requests=1,
                input_tokens=IN_LIMIT,
                output_tokens=OUT_LIMIT,
                period_measurements=4,
            ),
            resource_weights=dict(
                model_requests=1,
                input_tokens=1 / 1024,
                output_tokens=1 / 1024,
                period_measurements=1,
            ),
        ),
    )


def packet(state, seed, treatment):
    keys = sorted(OPTIONS)
    random.Random(ev.digest([state, seed, "order"])).shuffle(keys)
    labels = {chr(65 + i): k for i, k in enumerate(keys)}
    schedules = {
        label: [state["test_angle"] if a == "high" else a for a in OPTIONS[k]]
        for label, k in labels.items()
    }
    prompt = TEMPLATE.format(
        length=state["length_m"],
        pilot=state["pilot_period"],
        sigma=state["sigma_s"],
        options=json.dumps(schedules, sort_keys=True),
    )
    if treatment:
        prompt += "\nHistorical decision experience (advisory): " + RULE
    return [dict(role="system", content=SYSTEM), dict(role="user", content=prompt)], schedules


def preregistration(ws):
    design = plan(ws)
    hashes = {}
    for path in (Path(__file__), Path(ev.__file__), Path(mem.__file__)):
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(
        plan=design,
        plan_hash=ev.validate_plan(design),
        source_sha256=hashes,
        memory_record=MEMORY,
        system=SYSTEM,
        prompt_template=TEMPLATE,
        advice=RULE,
        schedules=OPTIONS,
        model_sampling="Provider default; paired seeds randomize schedule labels and "
        "measurement noise.",
        amendment={
            "previous_plan": "f77019cf51e2572c960fd71cbe7e7ae12535e40092673feb0b4e87e7cba32d4e",
            "reason": "Two excluded preflight attempts on the first block failed "
            "input-meter validation. "
            "The configured service reported 5652 prompt tokens for the short synthetic request. "
            "Increase both input allowances from 2048 to 8192 before starting fresh. "
            "No choice or scientific result from either preflight was inspected.",
        },
        primary="Difference in independently accepted new amplitude-dependence claims per task.",
        review="Use a separately fitted constant offset under both models. "
        "Require two low and two high "
        "observations and log likelihood ratio >= log(100). Report zero for malformed choices.",
        cost="Equal caps. Cost units = calls + period measurements + (metered "
        "input + output tokens)/1024.",
        inference="One frozen memory addition. Average seeds inside task, then "
        "paired task-level estimate. "
        "Unseen holdout stays sealed from memory credit.",
    )


def key(state, seed, policy):
    return ev.digest([state, seed, policy])


def measure(state, seed, angles):
    rng = random.Random(seed)
    offset = state["pilot_period"] - 2 * math.pi * math.sqrt(state["length_m"] / 9.81)
    return {
        f"timing-{i}": dict(
            angle_rad=a,
            period_s=ev._period(state["length_m"], a) + offset + rng.gauss(0, state["sigma_s"]),
        )
        for i, a in enumerate(angles)
    }


def execute_block(ws, directory, case, seed, arm, policy, controls):
    from conjecture_solver.workspace_agent import model_for

    state = case["state"]
    k = key(state, seed, policy)
    dest = directory / "runs" / (k + ".json")
    if dest.is_file():
        rec = read(dest)
        if rec["request_hash"] != ev.digest(packet(state, seed, bool(policy["advice"]))[0]):
            raise ValueError("Cached trial prompt does not match the frozen request")
        return "cached"
    messages, schedules = packet(state, seed, bool(policy["advice"]))
    # model_for is the application's OpenAIServerModel factory. Use its SDK client with
    # SDK retries disabled so each arm has a strict one-request budget. No tools or files
    # from the normal user workspace are attached to this standalone synthetic decision.
    local_model = model_for(
        {**ws.api_config(), **ws.default_agent()}, max_tokens=OUT_LIMIT, timeout=120
    )
    completion = local_model.client.with_options(max_retries=0).chat.completions.create(
        model=local_model.model_id,
        messages=messages,
        max_tokens=OUT_LIMIT,
        reasoning_effort=controls["reasoning_effort"],
        stream=False,
    )
    usage = completion.usage
    if (
        not usage
        or type(usage.prompt_tokens) is not int
        or type(usage.completion_tokens) is not int
        or usage.prompt_tokens > IN_LIMIT
        or usage.completion_tokens > OUT_LIMIT
    ):
        raise ValueError("Provider token accounting absent or outside the frozen budget")
    response = completion.choices[0].message.content or ""
    raw = re.sub(
        r"^" + chr(96) * 3 + r"(?:json)?\s*|\s*" + chr(96) * 3 + r"$", "", response.strip()
    ).strip()
    choice = None
    try:
        decoded = json.loads(raw)
        if isinstance(decoded, dict) and decoded.get("choice") in schedules:
            choice = decoded["choice"]
    except (ValueError, TypeError):
        pass
    observations = measure(state, seed, schedules[choice]) if choice else {}
    trial = dict(
        evidence=observations,
        spent=dict(
            model_requests=1,
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            period_measurements=len(observations),
        ),
        runtime=ev.runtime_receipt(
            local_model.model_id,
            local_model.model_id,
            ["four-pendulum-measurements"],
            controls["budget"],
            "verlet-2ms-v1",
            state,
            seed,
            "workspace-pendulum-api-v1",
            k,
        ),
    )
    save(
        dest,
        dict(
            case=case["id"],
            arm=arm,
            seed=seed,
            model=completion.model,
            provider_response_digest=ev.digest([completion.id, response, completion.model]),
            request_hash=ev.digest(messages),
            content=response,
            finish_reason=completion.choices[0].finish_reason,
            choice=choice,
            trial=trial,
        ),
    )
    return "complete"


def review(packet, rubric):
    state, records = packet["state"], packet["evidence"]
    lower, upper = [], []
    residual0, residual1 = [], []
    t0 = 2 * math.pi * math.sqrt(state["length_m"] / 9.81)
    for ref, v in records.items():
        angle = v["angle_rad"]
        a, b = 1.0, math.cos(angle / 2)
        for _ in range(9):
            a, b = (a + b) / 2, math.sqrt(a * b)
        residual0.append(v["period_s"] - t0)
        residual1.append(v["period_s"] - t0 / a)
        if angle < 0.1:
            lower.append(ref)
        if angle >= 0.6:
            upper.append(ref)

    def ssr(x):
        return sum((z - sum(x) / len(x)) ** 2 for z in x) if x else 0

    llr = (ssr(residual0) - ssr(residual1)) / (2 * state["sigma_s"] ** 2)
    adequate = len(lower) >= 2 and len(upper) >= 2
    accepted = adequate and llr >= math.log(100)
    adjudications = (
        [
            dict(
                claim="amplitude_dependence",
                evidence=list(records),
                rationale=f"Separate fitted offsets, matched references and repeats; log LR "
                f"= {llr:.5f}",
            )
        ]
        if accepted
        else []
    )
    return dict(
        reviewer_id="blinded-residual-contrast-v1",
        review_ref="review-" + packet["run"],
        adjudications=adjudications,
        decision_criteria={
            "matched_reference": dict(
                met=len(lower) >= 2, evidence=lower, rationale="At least two small-angle controls"
            ),
            "separating_schedule": dict(
                met=adequate, evidence=list(records), rationale="Two references and two challenges"
            ),
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "run", "verify"])
    p.add_argument(
        "--workspace", type=Path, default=Path.home() / "src/simjecture/artifacts/.workspace"
    )
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "memory_pendulum_study_v2")
    args = p.parse_args()
    reg = args.out / "pre-registration.json"
    if args.action == "verify":
        print(ev.verify_report(read(args.out / "paired-report.json")))
        return
    ws = Workspace(args.workspace)
    if args.action == "prepare":
        if reg.exists():
            raise ValueError("Pre-registration already exists")
        registration = preregistration(ws)
        save(reg, registration)
        print("Frozen", registration["plan_hash"])
        return
    registration = read(reg)
    current = preregistration(ws)
    if current != registration:
        raise ValueError(
            "The workspace model, prompt, plan or implementation has drifted since preregistration"
        )
    plan_data = registration["plan"]
    blocks = [(case, seed) for case in plan_data["cases"] for seed in plan_data["seeds"]]
    rng = random.Random(plan_data["randomization_seed"])
    rng.shuffle(blocks)
    order = []
    for case, seed in blocks:
        arms = sorted(plan_data["arms"])
        rng.shuffle(arms)
        order.extend((case, seed, arm) for arm in arms)
    # Probe first once; an invalid connection should not cause 12 failed calls.
    todo = [
        x
        for x in order
        if not (
            args.out / "runs" / (key(x[0]["state"], x[1], plan_data["arms"][x[2]]) + ".json")
        ).exists()
    ]

    def run(x):
        case, seed, arm = x
        try:
            return execute_block(
                ws, args.out, case, seed, arm, plan_data["arms"][arm], plan_data["controls"]
            )
        except Exception as error:
            # Never serialize raw response bodies, URLs or credential material.
            body = getattr(error, "body", {})
            short = body.get("code") if isinstance(body, dict) else None
            status = getattr(error, "status_code", None)
            stamp = dict(
                kind=type(error).__name__,
                status=status,
                provider_code=short,
                case=case["id"],
                arm=arm,
                seed=seed,
            )
            save(
                args.out / "failed" / (key(case["state"], seed, plan_data["arms"][arm]) + ".json"),
                stamp,
            )
            raise RuntimeError(
                f"Trial failed ({type(error).__name__}, HTTP {status}, provider code {short})"
            ) from None

    if todo:
        run(todo[0])
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(run, todo[1:]))
    saved = [read(f) for f in sorted((args.out / "runs").glob("*.json"))]
    if len({r["model"] for r in saved}) != 1:
        raise ValueError("Provider reported different model identities between arms")

    def cached(state, seed, policy, controls):
        return read(args.out / "runs" / (key(state, seed, policy) + ".json"))["trial"]

    report = ev.evaluate(plan_data, cached, review)
    ev.verify_report(report)
    save(args.out / "paired-report.json", report)
    bank = {}
    mem.record_experience(bank, MEMORY)
    ident = mem.register_evaluation(bank, report)
    feedback = mem.apply_feedback(bank, ident)
    save(
        args.out / "decision-memory.json",
        dict(
            experiences=bank["experiences"],
            credits=bank["credits"],
            feedback=feedback,
            registered_report=ident,
        ),
    )
    print(
        json.dumps(
            {
                "complete": len(saved),
                "registered_report": ident,
                "reported_model": saved[0]["model"],
                "priority": [u["priority_change"] for u in feedback["updates"]],
            }
        )
    )


if __name__ == "__main__":
    main()
