"""Decision experience, conditional reactivation and controlled value feedback."""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import os
import random
import secrets
import statistics
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from .scientific_contracts import Identifier, References, TasteModel, Text, current_conditions
from .scientific_state import Journal, SourceView, transact

# Evaluation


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


# Memory


class Conditions(TasteModel):
    settings: dict[Identifier, str | float | bool] = Field(default_factory=dict)
    resources: dict[Identifier, float] = Field(default_factory=dict)
    capabilities: list[Identifier] = Field(default_factory=list)

    @model_validator(mode="after")
    def finite(self):
        if any(v < 0 or not math.isfinite(v) for v in self.resources.values()):
            raise ValueError("Resource observations must be finite and nonnegative")
        if any(type(v) is float and not math.isfinite(v) for v in self.settings.values()):
            raise ValueError("Settings must be finite")
        return self


class Predicate(TasteModel):
    settings: dict[Identifier, str | float | bool] = Field(default_factory=dict)
    ranges: dict[Identifier, tuple[float | None, float | None]] = Field(default_factory=dict)
    min_resources: dict[Identifier, float] = Field(default_factory=dict)
    capabilities: list[Identifier] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid(self):
        for lower, upper in self.ranges.values():
            if lower is None and upper is None:
                raise ValueError("Specify at least one range bound")
            if lower is not None and upper is not None and lower > upper:
                raise ValueError("Reversed condition range")
            if any(not math.isfinite(x) for x in (lower, upper) if x is not None):
                raise ValueError("Nonfinite bound")
        if any(not math.isfinite(x) or x < 0 for x in self.min_resources.values()):
            raise ValueError("Resource minimums must be nonnegative and finite")
        return self


def _match(predicate, current):
    """Three-valued conjunction: unknown measurements never enable reactivation."""
    tests = []
    for key, value in predicate["settings"].items():
        observed = current["settings"].get(key)
        tests.append(
            None if observed is None else type(observed) is type(value) and observed == value
        )
    for key, (lo, hi) in predicate["ranges"].items():
        value = current["settings"].get(key)
        tests.append(
            None
            if type(value) not in (int, float)
            else ((lo is None or value >= lo) and (hi is None or value <= hi))
        )
    for key, minimum in predicate["min_resources"].items():
        observed = current["resources"].get(key)
        tests.append(None if observed is None else observed >= minimum)
    tests.extend(cap in current["capabilities"] for cap in predicate["capabilities"])
    return False if False in tests else None if None in tests else True


class Experience(TasteModel):
    id: Identifier
    task_id: Identifier
    partition: Literal["learning", "held_out"] = "learning"
    claim_id: Identifier = "root"
    scenario: Text
    core_proposition: Text
    candidates: dict[Identifier, Text] = Field(min_length=2, max_length=24)
    choice: Identifier
    rationale: Text
    trajectory: list[Text] = Field(min_length=1, max_length=80)
    result: Text
    boundaries: Text
    conditions: Conditions
    applicable_when: Predicate = Field(default_factory=Predicate)
    status: Literal["observed", "proposition_falsified", "conditional_failure", "resource_blocked"]
    failed_when: Predicate = Field(default_factory=Predicate)
    evidence_refs: References = Field(default_factory=list)
    review_ref: Identifier | None = None
    contribution_ref: Identifier | None = None
    failure_kind: Literal["scientific", "implementation"] = "scientific"

    @model_validator(mode="after")
    def valid(self):
        if self.choice not in self.candidates or len(set(self.candidates.values())) != len(
            self.candidates
        ):
            raise ValueError("Record distinct alternatives including the actual choice")
        cond = self.conditions.model_dump()
        if self.status == "conditional_failure":
            failed = self.failed_when.model_dump()
            if not any(failed.values()) or _match(failed, cond) is not True:
                raise ValueError(
                    "Conditional failure needs observed conditions satisfying the failure region"
                )
        if self.status == "resource_blocked":
            req = self.applicable_when.model_dump()
            if not (req["min_resources"] or req["capabilities"]):
                raise ValueError("Specify the missing resource or measurement capability")
            needed = Predicate(
                min_resources=req["min_resources"], capabilities=req["capabilities"]
            ).model_dump()
            if _match(needed, cond) is not False:
                raise ValueError(
                    "Missing measurement capability or insufficient measured resources required"
                )
        if self.status == "proposition_falsified" and not self.review_ref:
            raise ValueError("Falsification requires an independently reviewed claim")
        if self.review_ref and not self.evidence_refs:
            raise ValueError("A review must be linked to its actual experiments")
        if len(set(self.evidence_refs)) != len(self.evidence_refs):
            raise ValueError("Duplicate experimental receipt")
        return self


def _parse(cls, obj):
    # From the tool's JSON contract, including JSON arrays for bounded intervals.
    return cls.model_validate_json(json.dumps(obj, allow_nan=False)).model_dump(mode="json")


def _verdict(row, service):
    if service is not None and row.get("failure_kind") == "implementation" and row["evidence_refs"]:
        receipts = [service._taste_reference("experiments", e) for e in row["evidence_refs"]]
        if (
            all(r["status"] == "failed" for r in receipts)
            and row["status"] != "proposition_falsified"
        ):
            return dict(
                outcome="failure",
                source=dict(
                    kind="host_execution_failure",
                    scope="Implementation only; no scientific falsification",
                ),
            )
    if service is not None and row.get("contribution_ref") and not row["review_ref"]:
        from .scientific_contracts import contribution_projection
        from .scientific_state import Journal

        cognition = Journal(service, getattr(service, "lane", "active")).snapshot("cognition")[1]
        approved, _, _ = contribution_projection(service, cognition)
        scoped = approved.get(row["contribution_ref"])
        if (
            scoped
            and set(row["evidence_refs"]) <= set(scoped["experiments"])
            and row["status"] != "proposition_falsified"
        ):
            return dict(
                outcome="success",
                source=dict(
                    kind="reviewed_scoped_contribution",
                    contribution=scoped["id"],
                    scope=scoped["scope"],
                    review=scoped["authority"],
                ),
            )
    if not row["review_ref"]:
        return dict(outcome="pending", source=None)
    if service is None:
        raise ValueError("A live study review is required for reviewed experience")
    service._taste_claim(row["claim_id"])
    service._taste_evidence(row["evidence_refs"], qualified=True, claim=row["claim_id"])
    source = service._taste_reference("reviews", row["review_ref"])
    if (
        source.get("claim") != row["claim_id"]
        or source.get("status") != "resolved"
        or not set(row["evidence_refs"]).issubset(source.get("experiments", []))
    ):
        raise ValueError("Review is unresolved or does not cover this claim and its experiments")
    verdict = source["verdict"]
    if verdict["decision"] not in ("approved", "needs_revision"):
        raise ValueError("Unsupported review decision")
    if row["status"] == "proposition_falsified" and (
        verdict["decision"] != "approved" or verdict["disposition"] != "falsified"
    ):
        raise ValueError("Only an independently accepted falsification can retire a proposition")
    return dict(
        outcome="success" if verdict["decision"] == "approved" else "failure",
        source=dict(
            review=row["review_ref"],
            decision=verdict["decision"],
            disposition=verdict["disposition"],
            rationale=verdict["rationale"],
        ),
    )


def refresh_verdicts(store, service):
    """Refresh derived authority without rewriting frozen choices or historic banks."""
    if service is None:
        return
    for row in store.get("experiences", {}).values():
        try:
            verdict = _verdict(row, service)
            row.pop("evidence_error", None)
        except (OSError, ValueError, KeyError) as exc:
            verdict = dict(outcome="pending", source=None)
            row["evidence_error"] = str(exc)[:1000]
        row.update(verdict)


def record_experience(store, experience, *, service=None):
    row = _parse(Experience, experience)
    verdict = _verdict(row, service)
    entry = {**row, **verdict}
    records = store.get("experiences", {})
    prior = records.get(row["id"])
    if row["id"].startswith("prior-"):
        raise ValueError("Reserved historical memory ID")
    if row["id"] in store.get("insights", {}):
        raise ValueError("An insight already uses this memory ID")
    entry["provenance"] = {"registration": "retrospective"}
    if row["id"] in store.get("precommits", {}):
        raise ValueError("Use complete for a prospectively registered decision")
    if prior and prior != entry:
        mutable = {
            "review_ref",
            "evidence_refs",
            "outcome",
            "source",
            "result",
            "status",
            "failed_when",
            "trajectory",
            "contribution_ref",
            "failure_kind",
        }
        extends_trace = entry["trajectory"][: len(prior["trajectory"])] == prior["trajectory"]
        if (
            prior["outcome"] != "pending"
            or not (row["review_ref"] or row.get("contribution_ref"))
            or not extends_trace
            or any(prior[k] != entry[k] for k in prior if k not in mutable)
        ):
            raise ValueError("An experience ID already identifies a different trajectory")
    store.setdefault("experiences", {})[row["id"]] = entry
    return copy.deepcopy(entry)


class ProspectiveDecision(TasteModel):
    id: Identifier
    task_id: Identifier
    partition: Literal["learning", "held_out"] = "learning"
    claim_id: Identifier = "root"
    scenario: Text
    core_proposition: Text
    candidates: dict[Identifier, Text] = Field(min_length=2, max_length=24)
    choice: Identifier
    rationale: Text
    boundaries: Text
    conditions: Conditions
    applicable_when: Predicate = Field(default_factory=Predicate)


class Completion(TasteModel):
    trajectory: list[Text] = Field(min_length=1, max_length=80)
    result: Text
    status: Literal["observed", "proposition_falsified", "conditional_failure", "resource_blocked"]
    failed_when: Predicate = Field(default_factory=Predicate)
    evidence_refs: References = Field(default_factory=list)
    review_ref: Identifier | None = None
    contribution_ref: Identifier | None = None
    failure_kind: Literal["scientific", "implementation"] = "scientific"


class MemoryUse(TasteModel):
    decision: Identifier
    memories: list[Identifier] = Field(min_length=1, max_length=8)
    reason: Text


def record_memory_use(store, payload, service):
    """Freeze actual adoption before its experiment; the Worker supplies no reward."""
    use = MemoryUse.model_validate(payload).model_dump(mode="json")
    if len(set(use["memories"])) != len(use["memories"]):
        raise ValueError("Cite distinct adopted memories")
    previous = store.get("memory_uses", {}).get(use["decision"])
    if previous:
        if any(previous[k] != use[k] for k in use):
            raise ValueError("Adopted memory and rationale are frozen for this decision")
        return copy.deepcopy(previous)
    workflow = Journal(service, getattr(service, "lane", "active")).snapshot("workflow")[1]
    decision = workflow.get("decisions", {}).get(use["decision"])
    if decision is None:
        raise ValueError("First select an actual native research direction")
    if any(r.get("plan") == decision["plan"] for r in service._all("experiments")):
        raise ValueError("Memory use must be declared before the decision's first experiment")
    refresh_verdicts(store, service)
    conditions = current_conditions(service)
    records, insights = _pool(store, "experiences"), _pool(store, "insights")
    identities = {}
    for mid in use["memories"]:
        row = records.get(mid)
        if row:
            if row["outcome"] != "success" or not _eligible(row, conditions):
                raise ValueError("Adopt only applicable independently supported learning memories")
        else:
            insight = insights.get(mid)
            if not insight or insight["importance"] <= 0 or not all(
                source in records and records[source]["outcome"] in {"success", "failure"}
                and records[source].get("partition", "learning") == "learning"
                for source in insight["sources"]
            ):
                raise ValueError("Adopt only retained insights with reviewed learning sources")
        identities[mid] = memory_digest(store, mid)
    entry = dict(use, identities=identities, plan=decision["plan"], conditions=conditions)
    store.setdefault("memory_uses", {})[use["decision"]] = entry
    return copy.deepcopy(entry)


def refresh_usage_feedback(store, service):
    """Observational usefulness feedback, separate from paired causal evaluations.

    Each content/evidence combination votes once, only after existing independent
    review. Recompute to withdraw credit when evidence or memory content changes.
    """
    uses = store.get("memory_uses", {})
    if not uses:
        store["usage_feedback"] = {}
        return {}
    workflow = Journal(service, getattr(service, "lane", "active")).snapshot("workflow")[1]
    updates, seen = {}, set()
    records = _pool(store, "experiences")
    for did, use in sorted(uses.items()):
        row = records.get(did)
        if not row or row.get("partition", "learning") != "learning" or row.get("evidence_error"):
            continue
        source = row.get("source") or {}
        if (
            row.get("outcome") not in {"success", "failure"}
            or source.get("kind") == "host_execution_failure"
        ):
            continue
        if not (source.get("review") or source.get("kind") == "reviewed_scoped_contribution"):
            continue
        decision = workflow.get("decisions", {}).get(did)
        if not decision or decision["plan"] != use["plan"] or not row["evidence_refs"]:
            continue
        receipts = [service._taste_reference("experiments", eid) for eid in row["evidence_refs"]]
        if any(r.get("plan") != use["plan"] for r in receipts):
            continue
        evidence = sorted(digest(r) for r in receipts)
        for mid, identity in use["identities"].items():
            try:
                if memory_digest(store, mid) != identity:
                    continue
            except ValueError:
                continue
            source_memory = records.get(mid)
            if source_memory and (source_memory["outcome"] != "success"
                                  or source_memory.get("evidence_error")):
                continue
            if not source_memory:
                insight = _pool(store, "insights").get(mid, {})
                if insight.get("importance", 0) <= 0 or not all(
                    ref in records and records[ref]["outcome"] in {"success", "failure"}
                    and not records[ref].get("evidence_error") for ref in insight.get("sources", [])
                ):
                    continue
            block = digest([identity, evidence])
            if block in seen:
                continue
            seen.add(block)
            updates.setdefault(mid, {})[block] = dict(
                decision=did, content_sha256=identity, evidence_refs=row["evidence_refs"],
                authority=source, priority_change=0.05 if row["outcome"] == "success" else -0.05,
                basis="reviewed_observed_usefulness; no counterfactual or causal benefit estimate",
            )
    store["usage_feedback"] = updates
    return updates


def precommit(store, decision, service):
    if service is None:
        raise ValueError("Prospective registration requires the live study journal")
    row = _parse(ProspectiveDecision, decision)
    key = row["id"]
    prior = store.get("precommits", {}).get(key)
    if prior:
        if prior["decision"] != row:
            raise ValueError("The actual choice and decision state are frozen")
        return copy.deepcopy(prior)
    if (
        key in store.get("experiences", {})
        or key in store.get("insights", {})
        or key.startswith("prior-")
        or row["choice"] not in row["candidates"]
        or len(set(row["candidates"].values())) != len(row["candidates"])
    ):
        raise ValueError("A fresh decision ID and distinct candidate options are required")
    service._taste_claim(row["claim_id"])
    checkpoint = dict(
        decision=row,
        prior_experiments=sorted(r["id"] for r in service._all("experiments")),
        prior_reviews=sorted(r["id"] for r in service._all("reviews")),
    )
    checkpoint["digest"] = digest(checkpoint)
    store.setdefault("precommits", {})[key] = checkpoint
    return copy.deepcopy(checkpoint)


def complete(store, key, completion, service):
    checkpoint = store.get("precommits", {}).get(key)
    if checkpoint is None:
        raise ValueError("Register the choice before completing its trajectory")
    outcome = _parse(Completion, completion)
    if set(outcome["evidence_refs"]).intersection(checkpoint["prior_experiments"]) or (
        outcome["review_ref"] and outcome["review_ref"] in checkpoint["prior_reviews"]
    ):
        raise ValueError(
            "A prospectively attributed outcome must use new experiment and review receipts"
        )
    row = _parse(Experience, {**checkpoint["decision"], **outcome})
    if not row["review_ref"] and row["status"] == "proposition_falsified":
        raise ValueError("Falsification requires an independent review")
    verdict = _verdict(row, service)
    entry = dict(
        row,
        **verdict,
        provenance={"registration": "prospective", "checkpoint": checkpoint["digest"]},
    )
    prior = store.get("experiences", {}).get(key)
    if (
        prior
        and prior != entry
        and (
            prior["outcome"] != "pending"
            or not (row["review_ref"] or row.get("contribution_ref"))
            or prior["trajectory"] != row["trajectory"][: len(prior["trajectory"])]
        )
    ):
        raise ValueError("An existing completion may only acquire a review and append observations")
    store.setdefault("experiences", {})[key] = entry
    return copy.deepcopy(entry)


def extraction_batches(store, group_size=4, seed=0):
    """Same-task success/failure contrasts, plus disjoint cross-task successful groups."""
    if type(group_size) is not int or group_size < 2:
        raise ValueError("Sample at least two distinct tasks for cross-task extraction")
    tasks = defaultdict(lambda: defaultdict(list))
    for row in sorted(store.get("experiences", {}).values(), key=lambda r: r["id"]):
        if row.get("partition", "learning") == "learning" and row["outcome"] in (
            "success",
            "failure",
        ):
            tasks[row["task_id"]][row["outcome"]].append(row["id"])
    groups = []

    def add(kind, ids):
        groups.append(dict(id=digest([kind, sorted(ids)]), kind=kind, trajectories=ids))

    rng = random.Random(seed)
    pools = []
    for task in sorted(tasks):
        rows = tasks[task]
        for good in rows["success"]:
            for bad in rows["failure"]:
                add("same_task_contrast", [good, bad])
        successful = list(rows["success"])
        rng.shuffle(successful)
        if successful:
            pools.append(successful)
    while sum(bool(pool) for pool in pools) >= 2:
        available = [pool for pool in pools if pool]
        rng.shuffle(available)
        for i in range(0, len(available) - 1, group_size):
            chunk = available[i : i + group_size]
            if len(chunk) >= 2:
                add("cross_task_successes", [pool.pop() for pool in chunk])
    return groups


def _batch(store, batch_id):
    for item in extraction_batches(store):
        if item["id"] == batch_id:
            return item
    raise ValueError("Unknown extraction batch")


def extraction_prompt(store, batch):
    return dict(
        instructions=(
            "Compare a success with a failure on the same task, or infer common decision practices "
            "across successful tasks. Ground each insight in the actual "
            "choice, alternatives, measured "
            "result and applicability boundaries. Return ADD, EDIT, UPVOTE "
            "or DOWNVOTE operations on "
            "the current insight bank. Cite the supplied trajectory IDs. "
            "Abstain if evidence is inadequate."
        ),
        batch=batch,
        trajectories=[store["experiences"][i] for i in batch["trajectories"]],
        insights={k: v for k, v in store.get("insights", {}).items() if v["importance"] > 0},
    )


class Operation(TasteModel):
    op: Literal["ADD", "EDIT", "UPVOTE", "DOWNVOTE"]
    id: Identifier
    text: Text | None = None
    reason: Text


def apply_operations(store, batch, operations):
    batch = _batch(store, batch["id"])
    ops = [_parse(Operation, op) for op in operations]
    if len({x["id"] for x in ops}) != len(ops):
        raise ValueError("Only one operator per insight and extraction batch")
    committed = store.get("extractions", {}).get(batch["id"])
    if committed:
        if committed["operations"] != ops:
            raise ValueError("This frozen extraction batch was already consumed")
        return copy.deepcopy(committed)
    insights = copy.deepcopy(store.get("insights", {}))
    for op in ops:
        key, verb = op["id"], op["op"]
        row = insights.get(key)
        if verb == "ADD":
            if (
                key.startswith("prior-")
                or key in store.get("experiences", {})
                or (row and row["importance"] > 0)
                or not op["text"]
            ):
                raise ValueError("ADD requires a new insight ID and text")
            row = dict(id=key, text=op["text"], importance=2, sources=[], history=[])
            insights[key] = row
        else:
            if not row or row["importance"] <= 0:
                raise ValueError("EDIT and votes require a retained insight")
            if verb == "EDIT":
                if not op["text"]:
                    raise ValueError("EDIT requires replacement text")
                row["text"] = op["text"]
            row["importance"] += -1 if verb == "DOWNVOTE" else 1
        row["sources"] = sorted(set(row["sources"]) | set(batch["trajectories"]))
        row["history"].append({**op, "batch": batch["id"]})
    result = dict(batch=batch["id"], operations=ops, trajectory_ids=batch["trajectories"])
    store["insights"] = insights
    store.setdefault("extractions", {})[batch["id"]] = result
    return copy.deepcopy(result)


def _eligible(row, conditions):
    if row.get("partition", "learning") != "learning" or row["status"] == "proposition_falsified":
        return False
    if _match(row["applicable_when"], conditions) is not True:
        return False
    return row["status"] != "conditional_failure" or _match(row["failed_when"], conditions) is False


def reactivate(store, previous, current):
    old, new = _parse(Conditions, previous), _parse(Conditions, current)
    result = []
    for row in _pool(store, "experiences").values():
        if row["status"] not in ("conditional_failure", "resource_blocked"):
            continue
        if _eligible(row, old) or not _eligible(row, new):
            continue
        key = digest([row["id"], old, new])
        entry = dict(
            id=key,
            experience=row["id"],
            core_proposition=row["core_proposition"],
            from_conditions=old,
            to_conditions=new,
            status="eligible_for_retest",
            reason=row["status"],
            qualification="Subject to a new experiment and independent review.",
        )
        store.setdefault("reactivations", {})[key] = entry
        result.append(entry)
    return result


_MODEL_SHA = "aa5c27172d77bbd1cbae3628cbac4b26d7c12adabff25d2d4285d0f29159b237"
_TOKENIZER_SHA = "b8be2c30ba5dd723a6d5ee26d013da103d5408d92ddcb23747622f9e48f1d842"


@lru_cache(maxsize=1)
def _mpnet(path):
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    root = Path(path)
    for name, sha in (("model.onnx", _MODEL_SHA), ("tokenizer.json", _TOKENIZER_SHA)):
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                raise ValueError(f"Unexpected ExpeL encoder asset: {name}")
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=384)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"), pad_token="<pad>")
    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(
        str(root / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
    )

    def encode(texts):
        vectors = []
        for i in range(0, len(texts), 8):
            items = tokenizer.encode_batch(texts[i : i + 8])
            mask = np.asarray([r.attention_mask for r in items], dtype="int64")
            ids = np.asarray([r.ids for r in items], dtype="int64")
            states = session.run(["last_hidden_state"], {"input_ids": ids, "attention_mask": mask})[
                0
            ]
            means = (states * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None]
            vectors.extend((means / np.linalg.norm(means, axis=1)[:, None]).tolist())
        return vectors

    return encode


class Query(TasteModel):
    scenario: Text
    conditions: Conditions


def _priority(store, key):
    values = list(store.get("credits", {}).get(key, {}).values())
    for bank in store.get("prior_banks", {}).values():
        values.extend(bank.get("credits", {}).get(key, {}).values())
    # A legacy zero-gain penalty cannot propagate from a saturated local pilot.
    transferable = [
        v
        for v in values
        if v.get("policy_version") == 2
        or v.get("knowledge_gain", {}).get("interval95") != [0.0, 0.0]
    ]
    paired = statistics.mean(v["priority_change"] for v in transferable) if transferable else 0.0
    observed = list(store.get("usage_feedback", {}).get(key, {}).values())
    local = statistics.mean(v["priority_change"] for v in observed) if observed else 0.0
    return max(-0.25, min(0.25, paired + local))


def recall(store, query, k=3, embed=None, *, use_feedback=True):
    query = _parse(Query, query)
    if type(k) is not int or not 1 <= k <= 32:
        raise ValueError("k must be between 1 and 32")
    records = _pool(store, "experiences")
    rows = [
        r
        for r in records.values()
        if r["outcome"] == "success" and _eligible(r, query["conditions"])
    ]
    valid_sources = {r["id"] for r in records.values() if r["outcome"] in {"success", "failure"}}
    applicable = {
        r["id"]
        for r in records.values()
        if r["id"] in valid_sources and _eligible(r, query["conditions"])
    }
    rules = [
        r
        for r in _pool(store, "insights").values()
        if r["importance"] > 0
        and set(r["sources"]) <= valid_sources
        and applicable.intersection(r["sources"])
    ]
    ranked_rules = sorted(
        rules,
        key=lambda r: (
            -(_priority(store, r["id"]) if use_feedback else 0),
            -r["importance"],
            r["id"],
        ),
    )
    if not rows:
        return dict(trajectories=[], insights=ranked_rules, encoding="empty eligible success pool")
    if embed is None:
        path = Path(
            os.environ.get(
                "SIMJECTURE_EXPEL_ENCODER",
                Path.home() / ".local/share/simjecture/models/expel-mpnet",
            )
        )
        if not (path / "model.onnx").is_file() or not (path / "tokenizer.json").is_file():
            raise ValueError(
                "Install the pinned ExpeL encoder under "
                "~/.local/share/simjecture/models/expel-mpnet "
                "or configure SIMJECTURE_EXPEL_ENCODER"
            )
        embed = _mpnet(str(path))
    vectors = embed([query["scenario"]] + [r["scenario"] for r in rows])
    if len(vectors) != len(rows) + 1 or not len(vectors[0]):
        raise ValueError("Embedding cardinality mismatch")
    if any(len(v) != len(vectors[0]) or any(not math.isfinite(x) for x in v) for v in vectors):
        raise ValueError("Invalid embedding vectors")
    scored = []
    for row, vector in zip(rows, vectors[1:], strict=True):
        similarity = sum(a * b for a, b in zip(vectors[0], vector, strict=True))
        priority = _priority(store, row["id"]) if use_feedback else 0
        scored.append(
            dict(
                experience=row,
                similarity=similarity,
                feedback=priority,
                score=similarity + priority,
            )
        )
    # Feedback only reranks a semantic shortlist; a high historical gain cannot
    # cause an unrelated trajectory to displace the entire relevant pool.
    nearest = sorted(scored, key=lambda x: (-x["similarity"], x["experience"]["id"]))[: 4 * k]
    ordered = sorted(nearest, key=lambda x: (-x["score"], x["experience"]["id"]))
    return copy.deepcopy(
        dict(
            trajectories=ordered[:k],
            insights=ranked_rules,
            encoding="semantic inner product; bounded paired feedback if enabled",
        )
    )


def register_evaluation(store, report):
    """Owner-side registration ONLY. The owner authenticates executor/review provenance.

    An unkeyed report hash is an integrity check, not an identity credential.
    This function is deliberately absent from the worker command registry.
    """
    report_id = verify_report(report)
    store.setdefault("owner_evaluations", {})[report_id] = copy.deepcopy(report)
    return report_id


def memory_digest(store, target):
    """Stable content identity for an idea or rule as it existed at preregistration."""
    row = _pool(store, "experiences").get(target)
    if row:
        return digest(
            dict(
                kind="decision",
                core=row["core_proposition"],
                alternatives=row["candidates"],
                choice=row["choice"],
                rationale=row["rationale"],
                scope=row["applicable_when"],
            )
        )
    insight = _pool(store, "insights").get(target)
    if insight:
        return digest(dict(kind="insight", text=insight["text"], sources=insight["sources"]))
    raise ValueError("Unknown memory target")


def apply_feedback(store, report_id):
    report = store.get("owner_evaluations", {}).get(report_id)
    if report is None:
        raise ValueError("Feedback needs an owner-registered independent evaluation")
    if report["plan"]["kind"] != "research":
        raise ValueError("Demonstration results cannot change scientific memory priority")
    if report_id in store.get("applied_reports", {}):
        return copy.deepcopy(store["applied_reports"][report_id])
    delta, credits = [], copy.deepcopy(store.get("credits", {}))
    plan = report["plan"]
    for contrast in report["contrasts"]:
        target = contrast.get("memory_target")
        if not target:
            continue
        if target not in _pool(store, "experiences") and target not in _pool(store, "insights"):
            raise ValueError("Contrast has no corresponding historical decision or insight")
        policy = plan["arms"][contrast["treatment"]][contrast["changes"][0]]
        if policy["content_sha256"] != memory_digest(store, target):
            raise ValueError(
                "The tested treatment differs from the current idea or insight revision"
            )
        partition = contrast["partitions"].get("development")
        if not partition:
            continue
        stats = partition["metrics"]["knowledge_gain"]
        if stats["task_count"] < 2:
            continue
        # Bound the change in retrieval score using a conservative endpoint.
        # A precisely zero return incurs a small retention penalty; wide intervals
        # crossing zero trigger no update. Original trajectories remain auditable.
        lo, hi = stats["interval95"]
        cases = [c for c in plan["cases"] if c["split"] == "development"]
        scale = statistics.mean(sum(c["rubric"]["claims"].values()) for c in cases)
        change = lo / scale if lo > 0 else hi / scale if hi < 0 else -0.05 if lo == hi == 0 else 0.0
        subset = {c["id"]: c for c in cases}
        eligible = [
            r
            for r in report["runs"]
            if r["case"] in subset and r["arm"] in (contrast["baseline"], contrast["treatment"])
        ]

        def ceiling(row, cases_by_id=subset):
            rubric = cases_by_id[row["case"]]["rubric"]
            maximum = sum(v for k, v in rubric["claims"].items() if k not in rubric["known"])
            return row["metrics"]["knowledge_gain"] >= maximum

        saturated = all(ceiling(r) for r in eligible)
        small = stats["task_count"] < 5
        # A ceiling prevents detection of positive gain; a small all-tie pilot
        # provides little power. Neither supports a transferable pruning penalty.
        if saturated or (small and lo == hi == 0):
            change = 0.0
        change = max(-0.25, min(0.25, change))
        # Prevent overlapping tasks/seeds reused by another report from voting twice.
        block_ids = {
            digest(
                [
                    c["state"],
                    s,
                    plan["controls"],
                    plan["arms"][contrast["baseline"]],
                    plan["arms"][contrast["treatment"]],
                ]
            )
            for c in cases
            for s in plan["seeds"]
        }
        bucket = credits.setdefault(target, {})
        if any(block_ids.intersection(v["blocks"]) for v in bucket.values()):
            raise ValueError("Previously credited matched runs cannot be reused")
        entry = dict(
            report=report_id,
            contrast=contrast["id"],
            target=target,
            blocks=sorted(block_ids),
            knowledge_gain=stats,
            priority_change=change,
            policy_version=2,
            observed_ceiling=saturated,
            few_independent_tasks=small,
        )
        bucket[digest([report_id, contrast["id"]])] = entry
        delta.append(entry)
    store["credits"] = credits
    store.setdefault("applied_reports", {})[report_id] = dict(report_id=report_id, updates=delta)
    return copy.deepcopy(store["applied_reports"][report_id])


_EXAMPLE = dict(
    id="angle-study",
    task_id="oscillator",
    scenario="Measure amplitude dependence of period",
    core_proposition="Larger oscillation amplitude increases period.",
    candidates={
        "sweep": "Time two separated amplitudes with replicates",
        "repeat": "Repeat a small angle",
    },
    choice="sweep",
    rationale="Separate period predictions with a matched reference",
    trajectory=["Proposed a paired measurement", "Timed two oscillations"],
    result="Pending review",
    boundaries="Planar oscillations in the measured range",
    conditions={"settings": {"rig": "bench"}},
    status="observed",
)

_OPERATIONS = {
    "experience": {
        "record": dict(required=["experience"], example={"experience": _EXAMPLE}),
        "precommit": dict(
            required=["decision"],
            example={
                "decision": {
                    k: v for k, v in _EXAMPLE.items() if k in ProspectiveDecision.model_fields
                }
            },
        ),
        "complete": dict(
            required=["id", "completion"],
            example={
                "id": "angle-study",
                "completion": {
                    "trajectory": ["Timed the two preregistered amplitudes."],
                    "result": "See approved verdict",
                    "status": "observed",
                    "evidence_refs": ["experiment-id"],
                    "review_ref": "review-id",
                },
            },
        ),
        "batches": dict(required=[], example={}),
        "identity": dict(required=["id"], example={"id": "angle-study"}),
        "prompt": dict(required=["batch_id"], example={"batch_id": "<ID returned by batches>"}),
        "extract": dict(
            required=["batch_id", "operations"],
            example={
                "batch_id": "<ID returned by batches>",
                "operations": [
                    dict(
                        op="ADD",
                        id="matched-reference",
                        text="Repeat the reference condition.",
                        reason="Both accepted trajectories used a matched reference.",
                    )
                ],
            },
        ),
        "recall": dict(
            required=["query"],
            example={
                "query": {
                    "scenario": "Time a pendulum under contrasting amplitudes",
                    "conditions": {"settings": {"rig": "bench"}},
                },
                "k": 3,
            },
        ),
    },
    "reactivation": {
        "scan": dict(
            required=["previous", "current"],
            example={
                "previous": {"resources": {"samples": 2}, "capabilities": []},
                "current": {"resources": {"samples": 10}, "capabilities": ["timing"]},
            },
        )
    },
    "value_feedback": {
        "apply": dict(required=["report_id"], example={"report_id": "<owner-registered SHA256>"}),
        "use": dict(
            required=["decision", "memories", "reason"],
            example=dict(
                decision="decision_example",
                memories=["reviewed_memory"],
                reason="Apply its matched control",
            ),
        ),
        "status": dict(required=[], example={}),
    },
    "evaluation": {
        "reports": dict(required=[], example={}),
        "summary": dict(required=["report_id"], example={"report_id": "<owner-registered SHA256>"}),
    },
}


def memory_schema(module):
    result = dict(module=module, actions=copy.deepcopy(_OPERATIONS[module]))
    if module == "experience":
        result["contracts"] = dict(
            experience=Experience.model_json_schema(),
            decision=ProspectiveDecision.model_json_schema(),
            completion=Completion.model_json_schema(),
            query=Query.model_json_schema(),
            operation=Operation.model_json_schema(),
        )
    if module == "reactivation":
        result["contracts"] = dict(conditions=Conditions.model_json_schema())
    if module == "evaluation":
        result["owner_entrypoint"] = (
            "scientific_memory.evaluate(plan, execute, review); "
            "scientific_memory.register_evaluation(store, report)"
        )
    if module == "value_feedback":
        result["contracts"] = dict(use=MemoryUse.model_json_schema())
    return result


def memory_command(module, action, payload, store, *, service=None):
    if action not in _OPERATIONS.get(module, {}):
        raise ValueError(f"Unknown {module} action {action}")
    required = set(_OPERATIONS[module][action]["required"])
    allowed = required | ({"k"} if action == "recall" else set())
    if set(payload) - allowed or required - set(payload):
        raise ValueError(
            f"Invalid {action} arguments; expected {sorted(required)}, allowed {sorted(allowed)}"
        )
    if action == "precommit":
        return {"checkpoint": precommit(store, payload["decision"], service)}
    if action == "complete":
        return {"experience": complete(store, payload["id"], payload["completion"], service)}
    if action == "record":
        return {"experience": record_experience(store, payload["experience"], service=service)}
    if action == "recall":
        refresh_verdicts(store, service)
        modes = service.frozen_taste_config().extensions if service is not None else {}
        credit_enabled = modes.get("value_feedback", "off") == getattr(service, "lane", "active")
        if credit_enabled:
            refresh_usage_feedback(store, service)
        return recall(store, payload["query"], payload.get("k", 3), use_feedback=credit_enabled)
    if action == "identity":
        return {"memory_id": payload["id"], "content_sha256": memory_digest(store, payload["id"])}
    if action == "batches":
        return {"batches": extraction_batches(store)}
    if action in {"prompt", "extract"}:
        batch = _batch(store, payload["batch_id"])
        if action == "prompt":
            return extraction_prompt(store, batch)
        return apply_operations(store, batch, payload["operations"])
    if action == "scan":
        return {"eligible_for_retest": reactivate(store, payload["previous"], payload["current"])}
    if action == "apply":
        return apply_feedback(store, payload["report_id"])
    if action == "use":
        return record_memory_use(store, payload, service)
    if module == "value_feedback" and action == "status":
        return dict(adoptions=len(store.get("memory_uses", {})),
                    reviewed_uses=store.get("usage_feedback", {}),
                    paired_reports=len(store.get("applied_reports", {})),
                    authority="Observed usefulness and paired research effects are separate")
    reports = store.get("owner_evaluations", {})
    if action == "reports":
        return {
            "reports": [
                dict(id=i, kind=r["plan"]["kind"], runs=len(r["runs"])) for i, r in reports.items()
            ]
        }
    report = reports.get(payload["report_id"])
    if report is None:
        raise ValueError("Unknown owner-registered evaluation")
    # Unseen case identities, results and evidence stay in the owner-side report.
    visible = [
        {
            **contrast,
            "partitions": {k: v for k, v in contrast["partitions"].items() if k == "development"},
        }
        for contrast in report["contrasts"]
    ]
    return dict(
        id=report["id"],
        plan_hash=report["plan_hash"],
        runs=len(report["runs"]),
        kind=report["plan"]["kind"],
        contrasts=copy.deepcopy(visible),
    )


def _pool(store, field):
    entries = dict(store.get(field, {}))
    for bank in store.get("prior_banks", {}).values():
        entries.update(bank.get(field, {}))
    return entries


def inherit_memory(target_store, source_store, source_study):
    """Freeze advisory priors once, keeping original evidence in the parent namespace.

    This owner-side continuation operation never writes a target study claim,
    evidence, review, extraction vote or tested status.
    """
    if not isinstance(source_study, str) or not source_study.strip():
        raise ValueError("Provide a stable source study identity")
    banks = copy.deepcopy(target_store.get("prior_banks", {}))
    # Inherited banks are already namespaced; carry their frozen contents only.
    for name, ancestor in source_store.get("prior_banks", {}).items():
        if name in banks and banks[name]["digest"] != ancestor["digest"]:
            raise ValueError("Historical study snapshot already frozen at another revision")
        banks[name] = copy.deepcopy(ancestor)
    bank = dict(origin=source_study, experiences={}, insights={}, credits={})

    def scoped(key):
        return "prior-" + digest([source_study, key])

    def bind(row):
        return dict(
            copy.deepcopy(row),
            id=scoped(row["id"]),
            origin={
                "study": source_study,
                "local_id": row["id"],
                "authority": "historical_advisory",
            },
        )

    for key, row in source_store.get("experiences", {}).items():
        if row.get("partition", "learning") == "learning" and (
            row["outcome"] != "pending"
            or row["status"] in {"resource_blocked", "conditional_failure"}
        ):
            bank["experiences"][scoped(key)] = bind(row)
    for key, row in source_store.get("insights", {}).items():
        sources = [scoped(s) for s in row["sources"]]
        if row["importance"] > 0 and sources and all(s in bank["experiences"] for s in sources):
            bank["insights"][scoped(key)] = dict(bind(row), sources=sources)
    for key, credit in source_store.get("credits", {}).items():
        if scoped(key) in bank["experiences"] or scoped(key) in bank["insights"]:
            bank["credits"][scoped(key)] = copy.deepcopy(credit)
    bank["digest"] = digest(bank)
    old = banks.get(source_study)
    if old and old["digest"] != bank["digest"]:
        raise ValueError("Parent memory snapshot was already frozen at another revision")
    banks[source_study] = bank
    target_store["prior_banks"] = banks
    return dict(
        study=source_study,
        digest=bank["digest"],
        experiences=len(bank["experiences"]),
        insights=len(bank["insights"]),
        ancestor_banks=len(banks) - 1,
    )


# Harvest


def sync_scoped_issues(service, state):
    cognition = Journal(service, "active").snapshot("cognition")[1]
    from .scientific_contracts import contribution_projection

    accepted, _, _ = contribution_projection(service, cognition)
    changes = []
    for issue in state.get("issues", {}).values():
        before = issue.get("knowledge_refs", [])
        refs = sorted(i for i, r in accepted.items() if r.get("issue_id") == issue["issue_id"])
        if refs == before:
            continue
        issue["knowledge_refs"] = refs
        # This is partial evidence, not satisfaction of the original resolution criteria.
        if refs and issue["status"] == "open":
            issue["status"] = "partial"
        if not refs and before and issue["status"] == "partial":
            issue["status"] = "open"
        changes.append("knowledge/" + issue["issue_id"])
    return changes


def memory_checkpoint(service, lane="active"):
    modes = service.frozen_taste_config().extensions
    modules = {m for m, value in modes.items() if value == lane}
    if not modules.intersection({"experience", "reactivation", "value_feedback"}):
        return {}
    from .scientific_contracts import current_conditions

    source = SourceView(service, lane)
    cognition = Journal(service, lane).snapshot("cognition")[1]
    current = current_conditions(source, cognition)

    def update(store):
        if "experience" in modules:
            refresh_verdicts(store, source)
        previous = store.get("observed_conditions")
        newly_eligible = []
        if "reactivation" in modules and previous is not None and previous != current:
            newly_eligible = reactivate(store, previous, current)
        store["observed_conditions"] = current
        applied = []
        if "value_feedback" in modules:
            refresh_usage_feedback(store, source)
            for rid in store.get("owner_evaluations", {}):
                if rid not in store.get("applied_reports", {}):
                    try:
                        applied.append(apply_feedback(store, rid))
                        store.setdefault("feedback_errors", {}).pop(rid, None)
                    except ValueError as error:
                        store.setdefault("feedback_errors", {})[rid] = str(error)
        return dict(reactivated=newly_eligible, feedback=applied)

    return transact(service, lane, "memory", "memory.host_checkpoint", {}, update)["data"]


if __name__ == "__main__":
    main()
