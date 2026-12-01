"""Paired native study launch and blind evaluation."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import fcntl
import hashlib
import json
import random
import secrets
import shutil
import time
from pathlib import Path

from conjecture_solver import scientific_memory as ev
from conjecture_solver.scientific_contracts import MODULES, enabled
from conjecture_solver.mvp_launch import start_managed_campaign
from conjecture_solver.research_service import ResearchService, put
from conjecture_solver.research_taste_evaluation import evaluate as study_metrics
from conjecture_solver.study_launch import NativeStudyRequest, materialize_native, resume_native
from conjecture_solver.study_status import read, supervisor_directory

FACTORS = tuple(name for name in MODULES if name != "evaluation")
SEED_TEXT = "\nPaired experimental seed: {seed}. Use this seed for stochastic measurements."
TERMINAL = {"completed", "cancelled", "budget_exhausted", "failed"}
# Never accept per-arm changes in the underlying study request or in operator privileges.
COMMON_FIELDS = {
    "backend",
    "model",
    "judge_model",
    "judge_backend",
    "director_model",
    "reasoning_effort",
    "director_reasoning_effort",
    "judge_reasoning_effort",
    "judge_executable",
    "agent_executable",
    "provider_config",
    "judge_provider_config",
    "execution_backend",
    "capability_directory",
    "director_enabled",
    "completion_policy",
    "allow_solver_development",
    "max_wall_seconds",
    "max_command_seconds",
    "max_total_bytes",
    "max_experiment_bytes",
    "report_reserve_seconds",
    "artifact_policy",
    "method_review_scope",
}


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def toolchain(native):
    path = native["capability_directory"]
    if path in ("none", None):
        return ev.digest(["native-lab", None])
    root = Path(path).expanduser().resolve(strict=True)
    if not root.is_dir() or path == "auto":
        raise ValueError("Freeze an explicit capability tree or use 'none'")
    return ev.digest(
        [(str(f.relative_to(root)), file_hash(f)) for f in sorted(root.rglob("*")) if f.is_file()]
    )


def role_contract(native):
    """Freeze actual public routing and role-specific allowances without storing credentials."""
    from conjecture_solver.agent_routes import review_route
    from conjecture_solver.workspace_agent import read_provider

    r = NativeStudyRequest(
        **native, hypothesis="freeze", output_directory="/tmp/unallocated", campaign_id="freeze"
    )
    judge = review_route(
        r.backend,
        r.agent_executable or r.backend,
        r.provider_config,
        judge_backend=r.judge_backend,
        judge_executable=r.judge_executable,
        judge_provider_config=r.judge_provider_config,
    )
    settings = {}
    for role, backend, model, effort, exe, profile in (
        (
            "worker",
            r.backend,
            r.model,
            r.reasoning_effort,
            r.agent_executable or r.backend,
            r.provider_config,
        ),
        (
            "director",
            r.backend,
            r.director_model or r.model,
            r.director_reasoning_effort or r.reasoning_effort,
            r.agent_executable or r.backend,
            r.provider_config,
        ),
        (
            "reviewer",
            judge["backend"],
            r.judge_model or r.model,
            r.judge_reasoning_effort or r.reasoning_effort,
            judge["executable"],
            judge["provider_config"],
        ),
    ):
        actor = dict(backend=backend, requested_model=model, reasoning_effort=effort)
        if backend == "builtin":
            cfg = read_provider(profile, api_only=True)
            actor["endpoint_digest"] = ev.digest(cfg["base_url"])
            actor["provider_profile"] = {
                k: cfg.get(k)
                for k in ("model", "reasoning_effort", "max_tokens", "request_timeout_seconds")
            }
        else:
            located = shutil.which(exe)
            actor["executable"] = exe
            actor["executable_digest"] = file_hash(Path(located)) if located else None
        settings[role] = actor
    budget = {
        k: getattr(r, k)
        for k in (
            "max_wall_seconds",
            "max_command_seconds",
            "max_experiment_bytes",
            "max_total_bytes",
            "report_reserve_seconds",
        )
    }
    return dict(
        roles=settings,
        common_native_budgets=budget,
        capabilities=toolchain(native),
        execution_backend=r.execution_backend,
    )


def input_identity(case):
    return ev.digest([case["state"]["hypothesis"], case["state"]["protocol"]])


def build(spec, kind):
    native = spec["native"]
    unknown = set(native) - COMMON_FIELDS
    if unknown:
        raise ValueError(f"Unsupported common launch fields: {sorted(unknown)}")
    if kind == "research" and native["execution_backend"] == "process-cooperative":
        raise ValueError("Use a supported isolated runtime for research studies")
    # Validate with the same Pydantic model as the web/CLI launch path before allocating studies.
    NativeStudyRequest(
        **native,
        hypothesis="contract validation",
        output_directory="/tmp/unused-study",
        campaign_id="preflight",
    )
    controls = dict(
        model=native["model"],
        revision=spec["revision"],
        executor_id="native-study-controller",
        reviewer_id=spec["blind_reviewer"],
        tools=["native-lab", "frozen-capabilities"],
        rubric_revision=spec["rubric_revision"],
        toolchain_revision=toolchain(native),
        budget={"study_starts": 1},
        resource_weights={"study_starts": 1},
    )
    if native.get("max_total_bytes") is not None:
        controls["budget"]["artifact_bytes"] = native["max_total_bytes"]
        controls["resource_weights"]["artifact_bytes"] = 1 / 1048576
    arms = {"off": dict.fromkeys(FACTORS, "off"), "full": dict.fromkeys(FACTORS, "active")}
    arms.update({"without-" + m: {**arms["full"], m: "off"} for m in FACTORS})
    contrasts = [
        dict(id="new-modules-full-vs-off", baseline="off", treatment="full", changes=list(FACTORS))
    ]
    contrasts.extend(
        dict(id=m + "-ablation", baseline="without-" + m, treatment="full", changes=[m])
        for m in FACTORS
    )
    cases = copy.deepcopy(spec["cases"])
    if len({input_identity(c) for c in cases}) != len(cases):
        raise ValueError("Repeated scientific hypotheses and instructions belong in one task block")
    rater = spec["endpoint_review"]
    if (
        not isinstance(rater.get("method"), str)
        or not rater.get("tools")
        or not isinstance(rater.get("budget"), dict)
    ):
        raise ValueError(
            "Freeze the external blinded review route, tool permissions and budget policy"
        )
    if any(ev.number(v, "rater budget") <= 0 for v in rater["budget"].values()):
        raise ValueError("Explicit endpoint-review limits must be positive")
    controls["endpoint_review"] = rater
    plan = dict(
        kind=kind,
        controls=controls,
        arms=arms,
        contrasts=contrasts,
        cases=cases,
        randomization_seed=spec["randomization_seed"],
        seeds=spec["seeds"],
    )
    ev.validate_plan(plan)
    return plan


def prepare(spec, out, kind="research"):
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a new campaign directory")
    out.mkdir(parents=True, exist_ok=True)
    plan = build(spec, kind)
    rng = random.Random(plan["randomization_seed"])
    blocks = [(c["id"], s) for c in plan["cases"] for s in plan["seeds"]]
    rng.shuffle(blocks)
    runs = []
    for case, seed in blocks:
        arms = sorted(plan["arms"])
        rng.shuffle(arms)
        for arm in arms:
            runs.append(dict(id="s" + secrets.token_hex(12), case=case, seed=seed, arm=arm))
    data = dict(
        plan=plan,
        plan_hash=ev.digest(plan),
        native=spec["native"],
        role_contract=role_contract(spec["native"]),
        runs=runs,
    )
    data["digest"] = ev.digest(data)
    put(out / "owner-plan.json", data)
    return data


def frozen(out):
    data = read(out / "owner-plan.json")
    if not data or data["digest"] != ev.digest({k: v for k, v in data.items() if k != "digest"}):
        raise ValueError("Owner plan is missing or changed")
    if (
        ev.validate_plan(data["plan"]) != data["plan_hash"]
        or toolchain(data["native"]) != data["plan"]["controls"]["toolchain_revision"]
        or role_contract(data["native"]) != data["role_contract"]
    ):
        raise ValueError("Plan or native toolchain drifted after registration")
    return data


def request(data, row, out):
    c = next(c for c in data["plan"]["cases"] if c["id"] == row["case"])
    modes = {"evaluation": "active", **data["plan"]["arms"][row["arm"]]}
    return NativeStudyRequest(
        **data["native"],
        hypothesis=c["state"]["hypothesis"],
        instruction=c["state"]["protocol"] + SEED_TEXT.format(seed=row["seed"]),
        campaign_id=row["id"],
        output_directory=str(out / "studies" / row["id"]),
        scientific_taste={"mode": "active", "ledger": True, "search": True, "extensions": modes},
    )


def execute_native(out, data, row, fixture=False, resume=False):
    req = request(data, row, out)
    root = Path(req.output_directory)
    marker = out / "meter" / (row["id"] + ".json")
    if marker.is_file():
        return
    if (root / "study-launch.json").exists():
        if fixture:
            raise ValueError("Use a fresh smoke directory")
        state = read(supervisor_directory(root) / "state.json").get("status")
        if state in TERMINAL:
            if state in {"failed", "cancelled"}:
                raise ValueError("A cancelled/failed study needs adjudication before inclusion")
            # Recover a completed native study whose controller was interrupted before metering.
            plan = None
        elif resume:
            plan = resume_native(root)
        else:
            raise ValueError(
                "Existing incomplete native study; use --resume after reviewing its status"
            )
    else:
        plan = materialize_native(req)
    if fixture:
        service = ResearchService(root)
        # Normal experiment submission and receipt collection; fixture inspects no arm policy.
        src = service.work / "timing_fixture.py"
        src.write_text(
            "import json, math\nfrom pathlib import Path\n"
            "Path('result.json').write_text(json.dumps({'period':2*math.pi/math.sqrt(9.81)}))\n"
        )
        receipt = service.run(
            src.name, outputs=["result.json"], timeout=10, stage="exploration", key="clock-fixture"
        )
        until = time.monotonic() + 25
        while receipt["status"] in {"queued", "running"} and time.monotonic() < until:
            time.sleep(0.05)
            receipt = service._read("experiments", receipt["id"])
        if receipt["status"] != "succeeded":
            raise ValueError(f"Native timing fixture failed: {receipt['status']}")
        state = "fixture_completed"
    elif plan:
        handle = start_managed_campaign(plan)
        try:
            rc = handle.process.wait()
        finally:
            handle.close()
        state = read(supervisor_directory(root) / "state.json").get("status")
        if rc or state not in {"completed", "budget_exhausted"}:
            raise ValueError(f"Native supervisor exited with code {rc}, status {state}")
    service = ResearchService(root)
    actual = read(root / "study-launch.json")["request"]
    if actual["hypothesis"] != req.hypothesis or actual["instruction"] != req.instruction:
        raise ValueError("Study initial state changed")
    for field in data["native"]:
        if (
            field == "capability_directory"
            and req.capability_directory == "none"
            and actual[field] is None
        ):
            continue
        if actual.get(field) != getattr(req, field):
            raise ValueError(f"Native launch contract drift: {field}")
    if (
        actual["scientific_taste"]["extensions"] != req.scientific_taste.extensions
        or service.frozen_taste_config().extensions != req.scientific_taste.extensions
    ):
        raise ValueError("Native study froze different module modes")
    observed_roles = role_contract({k: actual[k] for k in COMMON_FIELDS if k in actual})
    if observed_roles != data["role_contract"]:
        raise ValueError(
            "Actual worker, director, reviewer, permissions or role-specific "
            "budget differs from the plan"
        )
    if service.storage_limits()["max_total_bytes"] != service.manifest["max_total_bytes"]:
        raise ValueError("One study received an unequal native budget extension")
    metrics = study_metrics(service)
    marker.parent.mkdir(exist_ok=True)
    put(
        marker,
        dict(
            status=state,
            request_digest=ev.digest(actual),
            enabled=enabled(service, "active"),
            model=actual["model"],
            role_contract=observed_roles,
            artifact_bytes=service.artifact_storage()["used_bytes"],
            gpt=metrics["gpt"],
            elapsed_seconds=metrics["study_elapsed_seconds"],
            simulation=metrics["simulation_cost"],
            experiments=len(service._all("experiments")),
            reviews=len(service._all("reviews")),
        ),
    )


def launch(out, workers, *, fixture=False, resume=False):
    if workers < 1:
        raise ValueError("Use a positive number of concurrent independent studies")
    data = frozen(out)
    if (data["plan"]["kind"] == "demonstration") != fixture:
        raise ValueError("Fixture and research campaigns require their respective executors")
    with (out / ".owner-run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(execute_native, out, data, row, fixture, resume) for row in data["runs"]
            ]
            for f in concurrent.futures.as_completed(futures):
                f.result()


def make_blind(out, only=None):
    data = frozen(out)
    root = out / "blind-packets"
    root.mkdir(exist_ok=True)
    packet_hashes = {}
    for row in data["runs"]:
        if only is not None and row["id"] != only:
            continue
        meter = read(out / "meter" / (row["id"] + ".json"))
        if not meter:
            raise ValueError("Complete all allocated native runs before opening the review round")
        service = ResearchService(out / "studies" / row["id"])
        case = next(c for c in data["plan"]["cases"] if c["id"] == row["case"])
        packet_dir = root / row["id"]
        packet_dir.mkdir(exist_ok=True)
        evidence = {}
        reviews = [r for r in service._all("reviews") if r.get("status") == "resolved"]
        for index, record in enumerate(service._all("experiments")):
            ref = f"experiment-{index + 1}"
            artifact_root = (service.root / "experiments" / record["id"] / "workspace").resolve()
            assets = []
            for relative, meta in record.get("artifacts", {}).items():
                p = (artifact_root / relative).resolve()
                if (
                    not p.is_relative_to(artifact_root)
                    or not p.is_file()
                    or file_hash(p) != meta["sha256"]
                ):
                    raise ValueError(
                        "An experimental artifact is missing or its native receipt changed"
                    )
                sha = meta["sha256"]
                dest = packet_dir / "assets" / sha
                dest.parent.mkdir(exist_ok=True)
                if not dest.exists():
                    shutil.copyfile(p, dest)
                assets.append(dict(name=relative, sha256=sha, asset="assets/" + sha))
            applicable = [r for r in reviews if record["id"] in r.get("experiments", [])]
            evidence[ref] = dict(
                status=record["status"],
                stage=record.get("stage"),
                assets=assets,
                native_reviews=[
                    dict(
                        claim=r["claim"],
                        decision=r["verdict"]["decision"],
                        disposition=r["verdict"]["disposition"],
                        rationale=r["verdict"]["rationale"],
                        receipt=ev.digest(r),
                    )
                    for r in applicable
                ],
            )
        packet = dict(run=row["id"], state=case["state"], rubric=case["rubric"], evidence=evidence)
        packet["digest"] = ev.digest(packet)
        put(packet_dir / "packet.json", packet)
        packet_hashes[row["id"]] = packet["digest"]
    receipt = out / "blind-receipts.json"
    if receipt.exists() and read(receipt) != packet_hashes:
        raise ValueError("The previously sealed review set changed")
    put(receipt, packet_hashes)
    return root


def score(out, verdicts, fixture=False):
    data = frozen(out)
    if (data["plan"]["kind"] == "demonstration") != fixture:
        raise ValueError("Synthetic reviewer is restricted to fixture runs")
    loaded = {}
    sealed = read(out / "blind-receipts.json")
    for row in data["runs"]:
        p = read(out / "blind-packets" / row["id"] / "packet.json")
        if (
            not p
            or p["digest"] != sealed.get(row["id"])
            or p["digest"] != ev.digest({k: v for k, v in p.items() if k != "digest"})
        ):
            raise ValueError("Blind evidence packet missing or altered")
        for evidence in p["evidence"].values():
            for a in evidence["assets"]:
                if file_hash(out / "blind-packets" / row["id"] / a["asset"]) != a["sha256"]:
                    raise ValueError("Reviewed artifact bytes changed")
        if fixture:
            observed = [
                k for k, v in p["evidence"].items() if v["status"] == "succeeded" and v["assets"]
            ]
            review = dict(
                reviewer_id=data["plan"]["controls"]["reviewer_id"],
                review_ref="fixture-review-" + row["id"],
                adjudications=[],
                decision_criteria={
                    "measured": dict(
                        met=bool(observed),
                        evidence=observed,
                        rationale="Native fixture produced a metered artifact.",
                    )
                },
            )
        else:
            raw = read(verdicts / (row["id"] + ".json"))
            if not raw or raw["packet_digest"] != p["digest"]:
                raise ValueError(
                    "Supply one independently adjudicated, packet-bound verdict per blinded study"
                )
            rater = data["plan"]["controls"]["endpoint_review"]
            use = raw["review_usage"]
            if (
                raw.get("observed_endpoint_review") != rater
                or not isinstance(use, dict)
                or any(ev.number(v, "review usage") < 0 for v in use.values())
                or any(dim not in use or use[dim] > limit for dim, limit in rater["budget"].items())
            ):
                raise ValueError(
                    "Independent terminal review used a different route, tools or budget"
                )
            review = raw["verdict"]
            for claim in review["adjudications"]:
                if not any(
                    r["decision"] == "approved"
                    for ref in claim["evidence"]
                    for r in p["evidence"][ref]["native_reviews"]
                ):
                    raise ValueError(
                        "Scientific knowledge credit requires an accepted native review "
                        "of cited evidence"
                    )
        meter = read(out / "meter" / (row["id"] + ".json"))
        controls = data["plan"]["controls"]
        if meter.get("role_contract") != data["role_contract"]:
            raise ValueError("Receipt does not bind all native roles to the frozen experiment")
        spent = {"study_starts": 1}
        if "artifact_bytes" in controls["budget"]:
            spent["artifact_bytes"] = meter["artifact_bytes"]
        trial = dict(
            evidence=p["evidence"],
            spent=spent,
            runtime=ev.runtime_receipt(
                meter["model"],
                controls["revision"],
                controls["tools"],
                controls["budget"],
                controls["toolchain_revision"],
                p["state"],
                row["seed"],
                controls["executor_id"],
                row["id"],
            ),
        )
        loaded[
            (ev.digest(p["state"]), row["seed"], ev.digest(data["plan"]["arms"][row["arm"]]))
        ] = (trial, review)
    # Use the standard blinded scoring pipeline, including random reblinding and counterbalancing.
    reviews = {}

    def execute(state, seed, policy, controls):
        trial, r = loaded[(ev.digest(state), seed, ev.digest(policy))]
        # Preserve binding even when two programs return byte-identical experimental results.
        # Metadata key is opaque and cannot receive scientific or decision credit.
        token = trial["runtime"]["adapter_run_ref"]
        trial = copy.deepcopy(trial)
        trial["evidence"]["_blind_receipt"] = {"id": token}
        reviews[token] = r
        return trial

    def independent(packet, rubric):
        return reviews[packet["evidence"]["_blind_receipt"]["id"]]

    report = ev.evaluate(data["plan"], execute, independent)
    ev.verify_report(report)
    put(out / "paired-report.json", report)
    return dict(
        report=report["id"],
        studies=len(report["runs"]),
        arms=len(data["plan"]["arms"]),
        comparisons=len(report["contrasts"]),
    )


def template():
    return dict(
        revision="freeze-the-provider-revision",
        blind_reviewer="independent-physics-reviewer",
        endpoint_review=dict(
            method="independent_human", model=None, tools=["blinded-native-receipts"], budget={}
        ),
        rubric_revision="diffusion-v1",
        randomization_seed=719,
        seeds=[19, 83],
        native=dict(
            backend="codex",
            model="gpt-6.2-astra",
            judge_model="gpt-6.2-astra",
            director_model="gpt-6.2-astra",
            reasoning_effort="high",
            director_enabled=True,
            execution_backend="bubblewrap",
            capability_directory="none",
            artifact_policy="eager",
            allow_solver_development=True,
        ),
        cases=[
            dict(
                id=f"heat-{i}",
                family="periodic-diffusion",
                split="development" if i < 2 else "held_out",
                state={
                    "hypothesis": f"The k={k} Fourier mode decays at k squared times the unit-mode "
                    f"rate.",
                    "protocol": "Use the periodic 1-D heat equation, discriminate uniform damping, "
                    "check refinement and conservation of the mean.",
                },
                rubric=dict(
                    claims={"modal_decay_with_controls": 1},
                    known=[],
                    decision_criteria={"measured": 1},
                ),
            )
            for i, k in enumerate((2, 3, 4))
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["template", "prepare", "run", "blind", "score", "smoke"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--verdicts", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.action == "template":
        if args.out:
            if args.out.exists():
                parser.error("Use a new template file")
            put(args.out, template())
        else:
            print(json.dumps(template(), indent=2))
        return
    if not args.out:
        parser.error("Choose the campaign directory with --out")
    out = args.out.resolve()
    if args.action == "prepare":
        if not args.spec:
            parser.error("prepare needs --spec")
        print(prepare(read(args.spec), out)["digest"])
        return
    if args.action == "run":
        launch(out, args.jobs, resume=args.resume)
        return
    if args.action == "blind":
        print(make_blind(out))
        return
    if args.action == "score":
        if not args.verdicts:
            parser.error("score requires independently supplied --verdicts")
        print(json.dumps(score(out, args.verdicts)))
        return
    spec = template()
    spec["revision"] = "native-service-fixture-v1"
    spec["cases"] = spec["cases"][:1]
    spec["native"].update(
        agent_executable="/bin/true",
        judge_executable="/bin/true",
        model="deterministic-fixture",
        judge_model="deterministic-fixture",
        director_model="deterministic-fixture",
        execution_backend="process-cooperative",
    )
    data = prepare(spec, out, "demonstration")
    row = next(r for r in data["runs"] if r["arm"] == "full")
    execute_native(out, data, row, fixture=True)
    make_blind(out, only=row["id"])
    packet = read(out / "blind-packets" / row["id"] / "packet.json")
    summary = dict(
        kind="single-native-service-smoke",
        registered_arms=len(data["plan"]["arms"]),
        executed_studies=1,
        model_requests=0,
        comparisons=0,
        inspected_experiments=len(packet["evidence"]),
        packet=packet["digest"],
    )
    put(out / "smoke-result.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
