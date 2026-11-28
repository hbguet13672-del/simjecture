"""Randomized, paired assessment of frozen research policies and ideas.

The study owner supplies an executor and an independent review adapter. The executor
receives public task data and equal resource caps. The reviewer receives only raw
evidence under opaque run identifiers and the preregistered adjudication rubric.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import random
import secrets
import statistics
from collections import defaultdict
from pathlib import Path


def digest(value):
    raw = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def number(value, name):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _positive_map(values, name, *, zero=False):
    if not isinstance(values, dict) or not values:
        raise ValueError(f"{name} must contain resource dimensions")
    for key, value in values.items():
        if (
            not isinstance(key, str)
            or not key
            or number(value, name) < 0
            or (value == 0 and not zero)
        ):
            raise ValueError(f"Invalid {name} dimension")


def _ids(values, name, minimum=1):
    if not isinstance(values, list) or len(values) < minimum or len(values) != len(set(values)):
        raise ValueError(f"Provide at least {minimum} distinct {name}")
    if any(not isinstance(x, str) or not x.strip() for x in values):
        raise ValueError(f"Invalid {name}")


def validate_plan(plan):
    if plan.get("kind") not in {"demonstration", "research"}:
        raise ValueError("Declare demonstration or research")
    controls = plan["controls"]
    for name in (
        "model",
        "revision",
        "executor_id",
        "reviewer_id",
        "rubric_revision",
        "toolchain_revision",
    ):
        if not isinstance(controls.get(name), str) or not controls[name].strip():
            raise ValueError(f"Freeze {name}")
    if controls["executor_id"] == controls["reviewer_id"]:
        raise ValueError("Executor and reviewer identities must differ")
    _ids(controls["tools"], "tool permissions")
    _positive_map(controls["budget"], "budget")
    _positive_map(controls["resource_weights"], "resource_weights")
    if set(controls["resource_weights"]) != set(controls["budget"]):
        raise ValueError("Cost weights must match all budget dimensions")
    if type(plan["randomization_seed"]) is not int:
        raise ValueError("Freeze an integer randomization_seed")
    seeds = plan["seeds"]
    if len(seeds) < 2 or any(type(x) is not int for x in seeds) or len(seeds) != len(set(seeds)):
        raise ValueError("At least two distinct paired seeds are required")
    arms = plan["arms"]
    _ids(list(arms), "arm IDs", 2)
    dimensions = set(next(iter(arms.values())))
    if not dimensions or any(set(config) != dimensions for config in arms.values()):
        raise ValueError("All arms must declare the same policy dimensions")
    _ids([contrast["id"] for contrast in plan["contrasts"]], "contrast IDs")
    for contrast in plan["contrasts"]:
        left, right = arms[contrast["baseline"]], arms[contrast["treatment"]]
        changed = sorted(k for k in left if left[k] != right[k])
        if not changed or changed != sorted(contrast["changes"]):
            raise ValueError("Contrast must declare every changed factor")
        if contrast.get("memory_target") and len(changed) != 1:
            raise ValueError("Idea/strategy credit requires single-factor attribution")
        if contrast.get("memory_target") and plan["kind"] == "research":
            policy = right[changed[0]]
            if (
                not isinstance(policy, dict)
                or policy.get("memory_id") != contrast["memory_target"]
                or not isinstance(policy.get("content_sha256"), str)
                or len(policy["content_sha256"]) != 64
            ):
                raise ValueError(
                    "Treatment policy must bind its frozen memory ID and content digest"
                )
    cases = plan["cases"]
    _ids([c["id"] for c in cases], "task IDs")
    seen = {}
    for case in cases:
        if case.get("split") not in {"development", "held_out"} or not case.get("family"):
            raise ValueError("Freeze task partition and family")
        # A held-out case cannot alias a training state under a different task ID.
        key = digest(case["state"])
        if key in seen and seen[key] != case["split"]:
            raise ValueError("State leakage across evaluation partitions")
        seen[key] = case["split"]
        claims = case["rubric"]["claims"]
        _positive_map(claims, "claim weights")
        if set(case["rubric"]["known"]) - set(claims):
            raise ValueError("Baseline knowledge must use canonical rubric IDs")
        if not case["rubric"].get("decision_criteria"):
            raise ValueError("Preregister observable cross-experiment decision criteria")
        _positive_map(case["rubric"]["decision_criteria"], "decision weights")
    return digest(plan)


def runtime_receipt(
    actual_model,
    actual_revision,
    actual_tools,
    actual_caps,
    actual_toolchain,
    state,
    seed,
    executor_id,
    adapter_run_ref,
):
    """Construct from observed runner configuration, immutable input and metering records."""
    return dict(
        model=actual_model,
        revision=actual_revision,
        tools=sorted(actual_tools),
        budget=actual_caps,
        toolchain_revision=actual_toolchain,
        state_digest=digest(state),
        seed=seed,
        executor_id=executor_id,
        adapter_run_ref=adapter_run_ref,
    )


def _check_runtime(row, controls, state, seed):
    observed = row["runtime"]
    expected = runtime_receipt(
        controls["model"],
        controls["revision"],
        controls["tools"],
        controls["budget"],
        controls["toolchain_revision"],
        state,
        seed,
        controls["executor_id"],
        observed.get("adapter_run_ref"),
    )
    if not expected["adapter_run_ref"] or expected != observed:
        raise ValueError(
            "Observed runtime identity, toolchain, budget, seed or "
            "scientific state differs from plan"
        )


def _review_metrics(controls, case, trial, verdict):
    spent = trial["spent"]
    _positive_map(spent, "measured spending", zero=True)
    if set(spent) != set(controls["budget"]):
        raise ValueError("Missing resource meter")
    if any(v > controls["budget"][k] for k, v in spent.items()):
        raise ValueError("Budget exceeded: the paired protocol was violated")
    evidence = trial["evidence"]
    if not isinstance(evidence, dict) or any(not k or v is None for k, v in evidence.items()):
        raise ValueError("Evidence must consist of addressable raw receipts")
    if verdict["reviewer_id"] != controls["reviewer_id"] or not verdict.get("review_ref"):
        raise ValueError("Missing independent review identity or receipt")
    rubric = case["rubric"]
    accepted = set()
    for record in verdict["adjudications"]:
        cid, refs = record["claim"], record["evidence"]
        if cid not in rubric["claims"] or cid in accepted:
            raise ValueError("Unknown or duplicate reviewed knowledge increment")
        if not refs or set(refs) - set(evidence) or not record.get("rationale"):
            raise ValueError("A scientific increment requires inspectable evidence and rationale")
        accepted.add(cid)
    decisions = verdict["decision_criteria"]
    if set(decisions) != set(rubric["decision_criteria"]):
        raise ValueError("All preregistered decision criteria require adjudication")
    for value in decisions.values():
        if type(value["met"]) is not bool or not value.get("rationale"):
            raise ValueError("Missing decision rationale or verdict")
        if set(value["evidence"]) - set(evidence) or (value["met"] and not value["evidence"]):
            raise ValueError("Successful decision criteria need inspected evidence")
    new = accepted.difference(rubric["known"])
    gain = sum(rubric["claims"][k] for k in new)
    cost = sum(v * controls["resource_weights"][k] for k, v in spent.items())
    if cost <= 0:
        raise ValueError("A measured return requires a positive metered cost")
    quality = sum(rubric["decision_criteria"][k] for k, v in decisions.items() if v["met"])
    return dict(
        discoveries=len(new),
        knowledge_gain=gain,
        decision_quality=quality / sum(rubric["decision_criteria"].values()),
        cost=cost,
        gain_per_cost=gain / cost,
    )


def _estimate(task_values, rng):
    """Inference unit is a task. Repeats first average within their common task."""
    effect = statistics.mean(task_values)
    count = len(task_values)
    result = dict(task_count=count, mean=effect, interval95=None, sign_flip_p=None)
    if count < 2:
        return result
    samples = sorted(statistics.mean(rng.choices(task_values, k=count)) for _ in range(2000))
    result["interval95"] = [samples[49], samples[1949]]
    if count <= 14:
        signs = itertools.product((-1, 1), repeat=count)
        total = 2**count
        offset = 0
    else:
        total = 10000
        signs = ([rng.choice((-1, 1)) for _ in range(count)] for _ in range(total))
        offset = 1
    larger = sum(
        abs(sum(a * b for a, b in zip(task_values, s, strict=True)) / count) >= abs(effect) - 1e-12
        for s in signs
    )
    result["sign_flip_p"] = (larger + offset) / (total + offset)
    return result


def _contrasts(plan, rows):
    by_key = {(r["case"], r["seed"], r["arm"]): r for r in rows}
    result = []
    for contrast in plan["contrasts"]:
        slices = {}
        for split in ("development", "held_out"):
            cases = [c for c in plan["cases"] if c["split"] == split]
            if not cases:
                continue
            values = defaultdict(list)
            pairs = []
            for c in cases:
                diffs = defaultdict(list)
                for seed in plan["seeds"]:
                    baseline = by_key[(c["id"], seed, contrast["baseline"])]
                    r = by_key[(c["id"], seed, contrast["treatment"])]
                    diff = {
                        k: r["metrics"][k] - baseline["metrics"][k] for k in baseline["metrics"]
                    }
                    pairs.append(dict(case=c["id"], seed=seed, delta=diff))
                    for k, v in diff.items():
                        diffs[k].append(v)
                for k, d in diffs.items():
                    values[k].append(statistics.mean(d))
            slices[split] = dict(
                pairs=pairs,
                metrics={
                    k: _estimate(
                        v,
                        random.Random(
                            digest([plan["randomization_seed"], contrast["id"], split, k])
                        ),
                    )
                    for k, v in values.items()
                },
            )
        result.append({**contrast, "partitions": slices})
    return result


def evaluate(plan, execute, review):
    """Run complete randomized blocks. Callbacks are trusted, separately provisioned adapters.

    execute(public_task, seed, frozen_policy, controls) -> {evidence,spent,runtime}
    review(blinded_packet, rubric) -> {reviewer_id, review_ref, adjudications, decision_criteria}
    Adapters must meter actual usage, enforce caps, and reset all writable run state.
    """
    plan = copy.deepcopy(plan)
    plan_hash = validate_plan(plan)
    controls = plan["controls"]
    if execute is review:
        raise ValueError("Independent executor and review adapters required")
    rng = random.Random(plan["randomization_seed"])
    pending, rows = [], []
    blocks = [(c, s) for c in plan["cases"] for s in plan["seeds"]]
    rng.shuffle(blocks)
    for case, seed in blocks:
        arms = sorted(plan["arms"])
        rng.shuffle(arms)
        for arm in arms:
            token = secrets.token_hex(16)
            trial = execute(
                copy.deepcopy(case["state"]),
                seed,
                copy.deepcopy(plan["arms"][arm]),
                copy.deepcopy(controls),
            )
            if set(trial) != {"evidence", "spent", "runtime"}:
                raise ValueError(
                    "Executor must return measured usage, observed runtime identity "
                    "and raw receipts"
                )
            _check_runtime(trial, controls, case["state"], seed)
            pending.append((token, case, seed, arm, copy.deepcopy(trial)))
    # Review in an independently shuffled order and omit policy, execution order, and costs.
    rng.shuffle(pending)
    for token, case, seed, arm, trial in pending:
        packet = dict(
            run=token, state=copy.deepcopy(case["state"]), evidence=copy.deepcopy(trial["evidence"])
        )
        verdict = copy.deepcopy(review(packet, copy.deepcopy(case["rubric"])))
        metrics = _review_metrics(controls, case, trial, verdict)
        rows.append(
            dict(
                run=token,
                case=case["id"],
                seed=seed,
                arm=arm,
                state_digest=digest(case["state"]),
                spent=trial["spent"],
                runtime=trial["runtime"],
                evidence=trial["evidence"],
                review=verdict,
                metrics=metrics,
            )
        )
    if len({r["runtime"]["adapter_run_ref"] for r in rows}) != len(rows):
        raise ValueError("Replicates require independent execution receipts")
    if len({r["review"]["review_ref"] for r in rows}) != len(rows):
        raise ValueError("Each blinded run must receive its own review receipt")
    report = dict(
        version=1, plan=plan, plan_hash=plan_hash, runs=rows, contrasts=_contrasts(plan, rows)
    )
    report["id"] = digest(report)
    return report


def verify_report(report):
    """Recompute every score and contrast from receipts before local owner import."""
    if report["id"] != digest({k: v for k, v in report.items() if k != "id"}):
        raise ValueError("Evaluation manifest digest mismatch")
    plan = report["plan"]
    if report["plan_hash"] != validate_plan(plan):
        raise ValueError("Evaluation plan mismatch")
    cases = {c["id"]: c for c in plan["cases"]}
    expected = set(itertools.product(cases, plan["seeds"], plan["arms"]))
    rows = report["runs"]
    keys = {(r["case"], r["seed"], r["arm"]) for r in rows}
    if keys != expected or len(keys) != len(rows):
        raise ValueError("Incomplete or duplicate paired runs")
    for field in (
        [r["run"] for r in rows],
        [r["review"]["review_ref"] for r in rows],
        [r["runtime"]["adapter_run_ref"] for r in rows],
    ):
        if len(set(field)) != len(rows):
            raise ValueError("Repeated run or review receipt")
    for row in rows:
        case = cases[row["case"]]
        _check_runtime(row, plan["controls"], case["state"], row["seed"])
        if row["state_digest"] != digest(case["state"]):
            raise ValueError("Scientific state mismatch")
        if row["metrics"] != _review_metrics(plan["controls"], case, row, row["review"]):
            raise ValueError("Derived score mismatch")
    if report["contrasts"] != _contrasts(plan, rows):
        raise ValueError("Derived paired comparison mismatch")
    return report["id"]


def _period(length, angle):
    # Simulate the first two zero crossings by velocity Verlet and linear interpolation.
    dt = 0.002
    x, v, crossings = angle, 0.0, []
    for i in range(20000):
        half = v - 0.5 * dt * 9.81 / length * math.sin(x)
        nxt = x + dt * half
        v = half - 0.5 * dt * 9.81 / length * math.sin(nxt)
        if x * nxt <= 0:
            crossings.append(dt * (i + x / (x - nxt)))
            if len(crossings) == 2:
                return 2 * (crossings[1] - crossings[0])
        x = nxt
    raise RuntimeError("No full pendulum period measured")


def _pendulum_trial(state, seed, policy, controls):
    rng = random.Random(seed)
    angle = state["test_angle"] if policy["angle"] == "separating" else 0.08
    # Equal measurement budget; same seed gives common random measurement errors.
    angles = [0.05, angle, 0.05, angle] if policy["reference"] else [angle] * 4
    evidence = {}
    for i, a in enumerate(angles):
        measured = _period(state["length_m"], a) + rng.gauss(0, state["sigma_s"])
        evidence[f"period-{i}"] = dict(angle_rad=a, period_s=measured)
    observed = runtime_receipt(
        "deterministic-pendulum-policy",
        "1",
        ["pendulum-timing"],
        {"period_measurements": 4},
        "velocity-verlet-dt-2ms",
        state,
        seed,
        "verlet-plant-v1",
        secrets.token_hex(16),
    )
    return dict(evidence=evidence, spent={"period_measurements": len(evidence)}, runtime=observed)


def _pendulum_review(packet, rubric):
    state, by_id = packet["state"], packet["evidence"]
    linear = 2 * math.pi * math.sqrt(state["length_m"] / 9.81)
    log_lr = 0.0
    low, high = [], []
    for ref, row in by_id.items():
        # Independent analytic prediction from the complete elliptic integral via AGM.
        a, b = 1.0, math.cos(row["angle_rad"] / 2)
        for _ in range(8):
            a, b = (a + b) / 2, math.sqrt(a * b)
        obs, nonlinear = row["period_s"], linear / a
        log_lr += ((obs - linear) ** 2 - (obs - nonlinear) ** 2) / (2 * state["sigma_s"] ** 2)
        (low if row["angle_rad"] < 0.2 else high).append(ref)
    coherent = len(low) >= 2 and len(high) >= 2
    qualified = coherent and log_lr >= math.log(100)
    adj = (
        [
            dict(
                claim="amplitude_dependence",
                evidence=list(by_id),
                rationale=f"Matched control and replicate measurements; log LR {log_lr:.3f}",
            )
        ]
        if qualified
        else []
    )
    return dict(
        reviewer_id="analytic-elliptic-review-v1",
        review_ref=f"review-{packet['run']}",
        adjudications=adj,
        decision_criteria={
            "separating_range": dict(
                met=bool(high), evidence=high, rationale="Large-angle prediction separation"
            ),
            "matched_control": dict(
                met=coherent,
                evidence=list(by_id),
                rationale="Replicate reference and challenge angles per task",
            ),
        },
    )


def demonstration_plan():
    arms = {
        f"{angle}-{'with' if ref else 'without'}-reference": dict(angle=angle, reference=ref)
        for angle in ("nearby", "separating")
        for ref in (False, True)
    }
    cases = []
    for i, length in enumerate((0.55, 0.95, 1.55, 0.72, 1.2, 1.8)):
        cases.append(
            dict(
                id=f"pendulum-{i}",
                family="planar-pendulum",
                split="development" if i < 3 else "held_out",
                state=dict(length_m=length, sigma_s=0.003, test_angle=0.8 + 0.08 * i),
                rubric=dict(
                    claims={"amplitude_dependence": 1.0},
                    known=[],
                    decision_criteria={"separating_range": 1, "matched_control": 1},
                ),
            )
        )
    return dict(
        kind="demonstration",
        randomization_seed=1964,
        seeds=[12, 37, 49],
        cases=cases,
        arms=arms,
        controls=dict(
            model="deterministic-pendulum-policy",
            revision="1",
            tools=["pendulum-timing"],
            executor_id="verlet-plant-v1",
            reviewer_id="analytic-elliptic-review-v1",
            rubric_revision="1",
            toolchain_revision="velocity-verlet-dt-2ms",
            budget={"period_measurements": 4},
            resource_weights={"period_measurements": 1},
        ),
        contrasts=[
            dict(
                id="full-vs-baseline",
                baseline="nearby-without-reference",
                treatment="separating-with-reference",
                changes=["angle", "reference"],
            ),
            dict(
                id="range-ablation",
                baseline="nearby-with-reference",
                treatment="separating-with-reference",
                changes=["angle"],
                memory_target="separating-angle",
            ),
            dict(
                id="control-ablation",
                baseline="separating-without-reference",
                treatment="separating-with-reference",
                changes=["reference"],
                memory_target="matched-control",
            ),
        ],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    demo = commands.add_parser("demo", help="Run paired synthetic pendulum timing experiments")
    demo.add_argument("--out", type=Path)
    verify = commands.add_parser("verify", help="Recompute an exported paired report")
    verify.add_argument("report", type=Path)
    args = parser.parse_args(argv)
    if args.action == "verify":
        print(verify_report(json.loads(args.report.read_text(encoding="utf-8"))))
        return
    report = evaluate(demonstration_plan(), _pendulum_trial, _pendulum_review)
    verify_report(report)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            dict(
                kind=report["plan"]["kind"],
                runs=len(report["runs"]),
                report_id=report["id"],
                contrasts={
                    c["id"]: {p: q["metrics"]["knowledge_gain"] for p, q in c["partitions"].items()}
                    for c in report["contrasts"]
                },
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
