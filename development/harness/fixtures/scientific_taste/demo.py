"""Model-free, low-cost diffusion-versus-uniform-damping experiment via the real Lab API."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from conjecture_solver.research_service import Lab, ResearchService, fingerprint, put
from conjecture_solver.research_taste_evaluation import evaluate

CALCULATION = """import json
import math
import sys
from pathlib import Path

k = int(sys.argv[1])
D, T = 0.4, 0.2
values = []
for n in (64, 128):
    dx = 2*math.pi/n
    steps = math.ceil(T/(0.4*dx*dx/D))
    r = D*(T/steps)/(dx*dx)
    u = [math.sin(k*2*math.pi*j/n) for j in range(n)]
    for _ in range(steps):
        u = [u[j]+r*(u[(j+1)%n]-2*u[j]+u[(j-1)%n]) for j in range(n)]
    values.append(2*sum(u[j]*math.sin(k*2*math.pi*j/n) for j in range(n))/n)
Path("result.json").write_text(json.dumps(dict(
    amplitude=values[-1], coarse_amplitude=values[0],
    refinement_difference=abs(values[1]-values[0]),
    analytic_diffusion=math.exp(-D*k*k*T),
    mean_residual=abs(sum(u)/len(u)), D=D, T=T, k=k,
    controls="periodic boundaries; fixed D,T; CFL <= .4; n=64,128 convergence"
)))
"""


def issue():
    return dict(
        issue_id="issue_decay",
        question="Does periodic-mode decay follow diffusion or uniform damping?",
        priority="P0",
        claim_id="root",
        status="open",
        evidence_gap="Need a k=2 controlled decay test",
        resolution_criteria=[
            "Recorded finite-difference result with convergence and independent review"
        ],
    )


def mechanisms(target="issue_decay"):
    return [
        dict(
            mechanism_id=identifier,
            target=target,
            explanation=explanation,
            applicable_conditions="Linear small-amplitude periodic modes; D=0.4, t=0.2",
            observable_predictions=[prediction],
            coexistence="Additional damping may coexist; test the stated models",
        )
        for identifier, explanation, prediction in [
            (
                "mechanism_diffusion",
                "Diffusive transport damps mode k as exp(-D*k^2*t)",
                "k=2 amplitude near 0.726",
            ),
            (
                "mechanism_damping",
                "Uniform local damping, calibrated at k=1, gives exp(-D*t)",
                "k=2 amplitude near 0.923",
            ),
        ]
    ]


def candidate(identifier="candidate_modes", *, target="issue_decay", k=2, seconds=2.0):
    predictions = []
    for mechanism, value in [
        ("mechanism_diffusion", math.exp(-0.4 * k * k * 0.2)),
        ("mechanism_damping", math.exp(-0.4 * 0.2)),
    ]:
        predictions.append(
            dict(
                mechanism=mechanism,
                observable="Normalized sine-mode amplitude",
                expected=f"Amplitude {value:.6f} within 0.005",
                conditions="D=0.4, t=0.2, periodic domain",
                numerical_controls=["Refine n=64 to n=128 at CFL<=0.4"],
                discriminator=(
                    "Nonoverlapping amplitude ranges at k=2 distinguish these model predictions"
                ),
                metric="amplitude",
                lower=value - 0.005,
                upper=value + 0.005,
            )
        )
    return dict(
        candidate_id=identifier,
        target=target,
        operation=f"Evolve Fourier mode k={k} and compare two grid resolutions",
        distinctness=f"Vary wave number to k={k}; compare k-squared transport with local damping",
        execution=dict(source="diffusion.py", args=[str(k)], outputs=["result.json"], timeout=10.0),
        predictions=predictions,
        controls=[
            dict(
                name="Convergence and stability",
                kind="numerical",
                arrangement="Same physical D,t; periodic n=64,128; CFL<=0.4",
            ),
            dict(
                name="Fixed physical model",
                kind="physical",
                arrangement="Preserve diffusivity and final time across modes",
            ),
        ],
        expected_evidence="Recorded amplitude, mean residual and grid-refinement difference",
        outcome_decisions={
            "diffusive": "Test other modes and independent scientific review",
            "damping": "Inspect implemented transport; do not infer from execution alone",
            "neither": "Investigate mixed mechanisms or numerical error",
        },
        estimated_seconds=seconds,
        estimated_storage_bytes=16384,
        estimated_cost=0.0,
        cost_unit="USD",
        cheaper_alternative=(
            "k=1 calibration run is cheaper but cannot distinguish calibrated mechanisms"
        ),
        score=dict(
            D=0.95 if k == 2 else 0.1,
            I=1.0,
            U=0.9 if k == 2 else 0.2,
            F=0.95,
            reasons={
                "D": "Analytic models differ at k=2 but coincide at calibration k=1",
                "I": "Core decay mechanism is the target question",
                "U": "New wave number tests distinct model predictions",
                "F": "Bounded explicit finite-difference calculation with convergence controls",
            },
        ),
    )


def run_demo(root, *, mock_review=False):
    service = ResearchService.create(
        root,
        "For k=2 at t=0.2, periodic diffusion D=0.4 gives amplitude exp(-0.32) within 0.005.",
        wall_seconds=120,
        execution_backend="process-cooperative",
        completion_policy="answer",
        scientific_taste={"mode": "active"},
    )
    service.freeze_protocol(
        "Keep physical parameters fixed; verify convergence and periodic mean conservation."
    )
    (service.work / "diffusion.py").write_text(CALCULATION)
    lab = Lab(service.root)
    lab.taste("issue", dict(issue=issue(), reason="Initial scientific checkpoint"))
    for mechanism in mechanisms():
        lab.taste("mechanism", mechanism)
    search = lab.taste(
        "search",
        dict(
            search_id="search_decay",
            trigger="initial",
            target="issue_decay",
            budget_seconds=30.0,
            candidates=[candidate(), candidate("candidate_calibration", k=1, seconds=1.0)],
        ),
    )
    choice = lab.taste(
        "select",
        dict(search=search["search_id"], reason="Choose the distinct wave-number predictions"),
    )
    receipt = lab.run(**choice["run_arguments"])
    stop = time.monotonic() + 30
    while time.monotonic() < stop:
        receipt = service._read("experiments", receipt["id"])
        if receipt["status"] not in {"queued", "running"}:
            break
        time.sleep(0.05)
    if receipt["status"] != "succeeded":
        raise RuntimeError(f"Demo execution failed: {receipt}")
    metrics = lab.compare(
        [receipt["id"]],
        {
            "amplitude": ["result.json", "amplitude"],
            "refinement": ["result.json", "refinement_difference"],
            "mean": ["result.json", "mean_residual"],
        },
    )
    cells = metrics["rows"][0]["metrics"]
    assert abs(cells["amplitude"]["value"] - math.exp(-0.32)) < 0.005
    assert cells["refinement"]["value"] < 0.005
    assert cells["mean"]["value"] < 1e-12
    feedback = lab.taste(
        "feedback",
        dict(
            search="search_decay",
            experiment=receipt["id"],
            metrics={"amplitude": ["result.json", "amplitude"]},
            interpretation=(
                "Consistent with diffusion and conflicts with the calibrated "
                "uniform damping prediction; not a proof"
            ),
        ),
    )
    review = None
    if mock_review:
        review = lab.review(
            [receipt["id"]],
            "Controlled k=2 calculation agrees with the finite analytic prediction",
            challenge=dict(
                strategy="Try k=2 beyond k=1 calibration; refine the grid",
                experiments=[receipt["id"]],
                outcome="Amplitude within .005 and stable refinement",
            ),
        )
        # Explicit test double, never presented as real independent scientific acceptance.
        service.record_verdict(
            review["id"],
            dict(
                claim_id="root",
                decision="approved",
                disposition="supported",
                rationale=(
                    "MOCK REVIEW ONLY: test of host protocol, not an independent "
                    "scientific evaluation"
                ),
                evidence_gaps=[],
                next_test=None,
            ),
            packet_sha256=fingerprint(service.packet(service.review_body(review))),
        )
        row = lab.taste("get", dict(kind="issues", id="issue_decay"))
        row.pop("revision_history")
        row.update(status="resolved", review_refs=[review["id"]])
        lab.taste("issue", dict(issue=row, reason="MOCK independent review protocol test"))
    lab.taste("sync")
    summary = dict(
        experiment=receipt["id"],
        recommendation=search["recommended"],
        selected=choice["candidate"],
        plan=choice["plan"]["id"],
        metrics=metrics,
        feedback=feedback,
        mock_review=mock_review,
        scientific_claim="Mock approval is not real scientific acceptance"
        if mock_review
        else "Issue remains partial pending independent scientific review",
        evaluation=evaluate(service),
    )
    put(service.root / "demo_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mock-review",
        action="store_true",
        help="Exercise host closure with an explicitly labelled test double",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output directory; never overwrite existing research")
    result = run_demo(args.output, mock_review=args.mock_review)
    print(
        json.dumps(
            {k: result[k] for k in ("experiment", "selected", "mock_review", "scientific_claim")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
