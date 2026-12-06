"""Run one offline diffusion study with the active Harness and print its JSON summary."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from pathlib import Path

from conjecture_solver.research_service import Lab, ResearchService, put

if __package__:
    from . import demo
else:
    import demo


CLAIM = "In a periodic domain, mode k decays as exp(-D*k^2*t) with D=0.4 at t=0.2."
TARGET = "issue_decay"
SEARCH = "search_decay"
EXPERIENCE = "decay_design"
MODELS = ("mechanism_diffusion", "mechanism_damping")
METRICS = {k: ["result.json", k] for k in ("amplitude", "refinement_difference", "mean_residual")}
OED_SOURCE = "https://doi.org/10.1007/s11222-022-10078-2"


def extension(lab, module, action, **inputs):
    return lab.taste("extension", dict(module=module, action=action, inputs=inputs))["data"]


def repair_timestep(lab):
    dx = 2 * math.pi / 128
    unsafe_r = 0.4 * 0.02 / dx**2
    if unsafe_r <= 0.5:
        raise RuntimeError(
            "Expected the fixed demonstration timestep to violate the stability bound"
        )
    return extension(
        lab,
        "repair",
        "search",
        case="timestep",
        core=dict(
            proposition=CLAIM,
            mechanism="Linear diffusion",
            domain="Periodic source-free diffusion",
            observable="Normalized Fourier amplitude",
            falsifier="Converged amplitude conflicts with the analytic prediction",
            invariant_controls=["Same D=0.4 and T=0.2", "Periodic grid", "64/128 point refinement"],
        ),
        original={"timestep": "fixed"},
        domains={
            "timestep": {
                "fixed": dict(
                    implementation="Uniform dt=0.02",
                    cost=1.0,
                    edit_penalty=0.0,
                    test="Evaluate the explicit stability factor on the fine grid",
                ),
                "adaptive": dict(
                    implementation="Set the number of steps using CFL<=0.4 on each grid",
                    cost=2.0,
                    edit_penalty=1.0,
                    test=(
                        "Check grid refinement "
                        "and residual mean under conservative periodic updates"
                    ),
                ),
            }
        },
        conflicts=[
            dict(
                assignments={"timestep": "fixed"},
                defect=f"D * dt / dx^2 is {unsafe_r:.4f} on the fine grid; FTCS requires <=0.5.",
                source=(
                    "FTCS amplification factor 1-4r*sin(theta/2)^2; "
                    "development/harness/fixtures/scientific_taste/demo.py"
                ),
            )
        ],
        budget=5.0,
        unit="demonstration_cost_units",
    )


def rank_modes(lab, candidates):
    designs = []
    for c in candidates:
        k = int(c["execution"]["args"][0])
        means = (math.exp(-0.4 * k**2 * 0.2), math.exp(-0.4 * 0.2))
        laws = {
            m: dict(
                gaussian_mixture=[dict(weight=1.0, mean=mu, sd=0.05)],
                provenance="Analytic mean with an illustrative predeclared standard deviation 0.05",
                conditioning="Known D and T; demonstration measurement error independent of mode",
            )
            for m, mu in zip(MODELS, means, strict=True)
        }
        designs.append(
            dict(
                candidate=c["candidate_id"],
                metric="amplitude",
                metric_path=METRICS["amplitude"],
                laws=laws,
            )
        )
    return extension(
        lab,
        "oed",
        "rank",
        search=SEARCH,
        designs=designs,
        prior=dict.fromkeys(MODELS, 0.5),
        prior_source="Equal priors for this worked example",
        model_space=(
            "Two pure models; combined diffusion and uniform damping fall outside this comparison."
        ),
        cost_unit="wall_seconds",
        budget=30.0,
    )


def measure(lab, arguments):
    receipt = lab.run(**arguments)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        row = lab.compare([receipt["id"]], METRICS)["rows"][0]
        if row["execution"] not in ("queued", "running"):
            if row["execution"] != "succeeded":
                raise RuntimeError(f"Local experiment ended with {row['execution']}")
            if any(v["status"] != "available" for v in row["metrics"].values()):
                raise ValueError(
                    "A registered output metric is missing or failed artifact verification"
                )
            values = {name: cell["value"] for name, cell in row["metrics"].items()}
            if (
                abs(values["amplitude"] - math.exp(-0.32)) >= 0.005
                or values["refinement_difference"] >= 0.005
                or values["mean_residual"] >= 1e-12
            ):
                raise ValueError(f"Diffusion solver controls failed: {values}")
            return receipt["id"], values
        time.sleep(0.05)
    raise TimeoutError(f"Timed out reading experiment receipt {receipt['id']}")


def run(root):
    service = ResearchService.create(
        root,
        CLAIM,
        wall_seconds=120,
        execution_backend="process-cooperative",
        scientific_taste={
            "mode": "active",
            "extensions": dict.fromkeys(("repair", "oed", "progress", "experience"), "active"),
        },
    )
    service.freeze_protocol(
        "Preserve periodic boundaries, D, T, and the two-grid convergence test."
    )
    lab = Lab(service.root)
    lab.taste("issue", dict(issue=demo.issue(), reason="Compare competing decay mechanisms"))
    for mechanism in demo.mechanisms():
        lab.taste("mechanism", mechanism)
    repair = repair_timestep(lab)
    if repair["proposals"][0]["plan"] != {"timestep": "adaptive"}:
        raise ValueError("The fixed-CFL solver does not implement the selected repair")
    (service.work / "diffusion.py").write_text(demo.CALCULATION, encoding="utf-8")
    candidates = [demo.candidate(), demo.candidate("candidate_calibration", k=1, seconds=1.0)]
    lab.taste(
        "search",
        dict(
            search_id=SEARCH,
            trigger="mechanisms",
            target=TARGET,
            budget_seconds=30.0,
            candidates=candidates,
        ),
    )
    design = rank_modes(lab, candidates)
    selection = lab.taste(
        "select", dict(search=SEARCH, reason="Use prospective information gain per wall second")
    )
    if (
        selection["candidate"] != design["recommended"]
        or selection["candidate"] != "candidate_modes"
    ):
        raise ValueError("Expected the registered model-discriminating k=2 experiment")
    conditions = {"settings": {"boundary": "periodic", "diffusivity": 0.4, "end_time": 0.2}}
    extension(
        lab,
        "experience",
        "precommit",
        decision=dict(
            id=EXPERIENCE,
            task_id="periodic_diffusion",
            scenario="Choose a mode that distinguishes pure decay laws",
            core_proposition=CLAIM,
            candidates={c["candidate_id"]: c["operation"] for c in candidates},
            choice=selection["candidate"],
            rationale=selection["plan"]["statement"],
            boundaries="Linear periodic modes with fixed D and T; mixed damping is untested",
            conditions=conditions,
            applicable_when=conditions,
        ),
    )
    experiment, values = measure(lab, selection["run_arguments"])
    feedback = lab.taste(
        "feedback",
        dict(
            search=SEARCH,
            experiment=experiment,
            metrics=METRICS,
            interpretation=(
                "Evaluate frozen model predictions against "
                "the recorded amplitude and numerical controls."
            ),
        ),
    )
    posterior = extension(lab, "oed", "observe", search=SEARCH, feedback=feedback["id"])
    progress = extension(lab, "progress", "status")
    memory = extension(
        lab,
        "experience",
        "complete",
        id=EXPERIENCE,
        completion=dict(
            trajectory=[
                "Compared k=1 and k=2 before selection",
                "Executed the admitted two-grid periodic solver",
                f"Read amplitude and convergence controls from {experiment}",
            ],
            result=f"Measured normalized mode amplitude {values['amplitude']:.9f}",
            status="observed",
            evidence_refs=[experiment],
        ),
    )["experience"]
    summary = dict(
        demonstration=(
            "One local finite-difference experiment. Priors and predictive noise are illustrative."
        ),
        scientific_question=demo.issue()["question"],
        repair=dict(
            core_sha256=repair["core_sha256"],
            implementation=repair["proposals"][0]["plan"],
            alternatives=len(repair["proposals"]),
        ),
        design=dict(
            source=OED_SOURCE,
            criterion=design["criterion"],
            selected=selection["candidate"],
            ranking=[
                {k: r[k] for k in ("candidate", "information_nats", "cost", "gain_per_cost")}
                for r in design["ranking"]
            ],
        ),
        experiment=dict(id=experiment, receipt_sha256=posterior["receipt_sha256"], metrics=values),
        posterior=posterior["posterior"],
        progress=dict(
            terminal_receipts=progress["engineering"],
            verified_scientific_updates=len(progress["verified"]),
            provisional_splits=len(progress["provisional_splits"]),
        ),
        experience={
            k: memory[k]
            for k in ("id", "outcome", "provenance", "applicable_when", "evidence_refs")
        },
        independent_review="Pending; the available result is a numerical observation.",
    )
    put(service.root / "extended-study-summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        help="Fresh study directory; defaults to a new directory under artifacts/",
    )
    args = parser.parse_args()
    if args.output is None:
        base = Path.cwd() / "artifacts"
        base.mkdir(exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=base, prefix="extended-study-"))
    else:
        root = args.output.resolve()
        root.parent.mkdir(parents=True, exist_ok=True)
        root.mkdir(exist_ok=False)
    print(json.dumps(dict(study_directory=str(root), **run(root)), indent=2))


if __name__ == "__main__":
    main()
