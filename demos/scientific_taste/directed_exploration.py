"""Offline worked example: turn a numerical pendulum result into a measurable next test."""

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

from conjecture_solver.research_service import Lab, ResearchService

GOAL = (
    "Find a release condition where a human timing a pendulum can distinguish "
    "amplitude-dependent motion from the small-angle law."
)
PROTOCOL = (
    "Use a 1 m frictionless pendulum, g=9.80665 m/s^2. The human timing resolution is 1 "
    "percent of the predicted period. Declare numerical controls and the scope of each "
    "recommendation."
)


def direction(identifier, parent, title, angle, reason, effect, relevance, refs):
    return {
        "id": identifier,
        "parent": parent,
        "title": title,
        "question": (
            f"Can a release at {angle} degrees discriminate the two period predictions with 1 "
            "percent timing resolution?"
        ),
        "mechanism": (
            "Finite-amplitude gravitational restoring torque compared with a linear restoring "
            "torque"
        ),
        "observable": "Fractional period increase relative to the linear prediction",
        "test": (
            f"Integrate from rest at {angle} degrees in two time meshes and compare with the "
            "elliptic-integral reference."
        ),
        "controls": [
            "Keep rod length and g fixed",
            "Check mesh refinement and compare an independent calculation",
        ],
        "estimated_seconds": 3.0,
        "metrics": {
            "period_s": ["period.json", "period_s"],
            "fractional_shift": ["period.json", "fractional_shift_from_small_angle"],
            "reference_error_s": ["period.json", "reference_difference_s"],
        },
        "distinctness": reason,
        "goal_link": (
            "Link the predicted period shift to the timing apparatus threshold so the "
            "researcher can decide whether to schedule a release trial."
        ),
        "decision_target": (
            "Which angle should a researcher prioritize on the available timing apparatus?"
        ),
        "decision_relevance": relevance,
        "resolution": {
            "predicted_difference": effect,
            "measurement_resolution": 0.01,
            "unit": "fractional period",
        },
        "evidence_refs": refs,
        "outcomes": {
            "resolved": {
                "probability": 0.5,
                "knowledge_value": 0.8,
                "prediction": "Period shift exceeds 1 percent",
                "decision": (
                    "Prioritize the release condition for measurement if numerical controls pass."
                ),
            },
            "unresolved": {
                "probability": 0.5,
                "knowledge_value": 0.7,
                "prediction": "Period shift is at or below 1 percent",
                "decision": (
                    "Defer this angle on the available apparatus and revisit the measurement "
                    "regime."
                ),
            },
        },
    }


def observe(lab, spec, angle):
    lab.explore("propose", {"directions": [spec]})
    chosen = lab.explore(
        "select", {"direction": spec["id"], "reason": spec["distinctness"], "claim_id": "root"}
    )
    result = lab.run(
        "pendulum_probe.py",
        args=[str(angle)],
        outputs=["period.json"],
        timeout=15,
        plan=chosen["plan"],
    )
    names = [
        "period_s",
        "fractional_shift_from_small_angle",
        "reference_difference_s",
        "grid_difference_s",
        "max_relative_energy_error",
    ]
    metrics = {name: ["period.json", name] for name in names}
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        row = lab.compare([result["id"]], metrics)["rows"][0]
        if row["execution"] in ("queued", "running"):
            time.sleep(0.1)
            continue
        if row["execution"] != "succeeded" or any(
            cell["status"] != "available" for cell in row["metrics"].values()
        ):
            raise ValueError(
                f"Period measurement produced no verified numerical output: {result['id']}"
            )
        values = {k: v["value"] for k, v in row["metrics"].items()}
        if (
            max(
                values[k]
                for k in (
                    "reference_difference_s",
                    "grid_difference_s",
                    "max_relative_energy_error",
                )
            )
            > 1e-5
        ):
            raise ValueError("The reference or numerical mesh control failed")
        lab.explore("observe", {"direction": spec["id"], "experiment": result["id"]})
        return {"receipt": result["id"], "angle_deg": angle, **values}
    raise TimeoutError(result["id"])


def run(root):
    if root.exists() and any(root.iterdir()):
        raise ValueError("Choose a new or empty output directory for the worked example")
    service = ResearchService.create(
        root,
        GOAL,
        completion_policy="explore",
        wall_seconds=180,
        report_reserve_seconds=20,
        execution_backend="process-cooperative",
    )
    service.freeze_protocol(PROTOCOL)
    shutil.copyfile(
        Path(__file__).with_name("pendulum_probe.py"), service.work / "pendulum_probe.py"
    )
    lab = Lab(root)
    first = direction(
        "direction_calibration",
        "root",
        "Establish timing sensitivity near the linear regime",
        5,
        "Establish a controlled reference and assess whether existing timing precision suffices.",
        0.0005,
        0.5,
        [],
    )
    baseline = observe(lab, first, 5)
    if baseline["fractional_shift_from_small_angle"] >= 0.01:
        raise ValueError("The small-angle premise for this particular worked example failed")
    finding = (
        "At 5 degrees, a mesh-checked fractional shift of "
        f"{baseline['fractional_shift_from_small_angle']:.6f} lies below the apparatus "
        "resolution of 0.01."
    )
    lab.explore(
        "reflect",
        {
            "direction": first["id"],
            "decision": "pivot",
            "finding": finding,
            "next_question": (
                "Can a finite-amplitude release make the contrast measurable under the same "
                "protocol?"
            ),
            "evidence_refs": [baseline["receipt"]],
        },
    )
    second = direction(
        "direction_resolution",
        first["id"],
        "Choose an instrument-resolvable release",
        32,
        "The small-angle control is numerically precise but below instrumental resolution. "
        "Test a release predicted to cross that threshold without a parameter sweep.",
        0.019,
        0.9,
        [baseline["receipt"]],
    )
    second["discrimination_test"] = {
        "parameter": "Release angle from rest in degrees",
        "threshold": "A fractional period excess above the 0.01 timing resolution",
        "opposite_decisions": (
            "Schedule the physical test above the threshold; defer it on this apparatus below "
            "the threshold."
        ),
    }
    target = observe(lab, second, 32)
    if target["fractional_shift_from_small_angle"] <= 0.01:
        raise ValueError("The proposed release failed to exceed timing resolution")
    summary = (
        "Prioritize 32 degrees for a timing measurement: the computed period is "
        f"{target['period_s']:.6f} s, {100 * target['fractional_shift_from_small_angle']:.3f}% "
        "above the linear prediction. Keep the 5-degree result as a calibration control."
    )
    delivery = lab.explore(
        "deliver",
        {
            "summary": summary,
            "limitations": [
                "Numerical comparison for an ideal pendulum only. Joint friction, "
                "release-angle error and systematic timing offsets have not been measured."
            ],
            "open_questions": [
                "Does the 32-degree signal survive the timing uncertainty and damping of the "
                "physical apparatus?"
            ],
        },
    )
    report = {
        "example_type": (
            "Scripted decision path using two actual numerical experiments; no model calls."
        ),
        "operator_direction": GOAL,
        "contrast": [baseline, target],
        "handoff": summary,
        "delivery": delivery,
    }
    (root / "worked-example.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New study directory")
    args = parser.parse_args()
    root = (
        args.output.resolve()
        if args.output
        else Path(tempfile.mkdtemp(prefix="directed-pendulum-"))
    )
    result = run(root)
    print(json.dumps({"study_directory": str(root), "handoff": result["handoff"]}, indent=2))


if __name__ == "__main__":
    main()
