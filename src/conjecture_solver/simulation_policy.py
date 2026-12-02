"""Health observations and operator-authorized reviews of long numerical jobs."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SimulationPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["health_review"] = "health_review"
    review_after_seconds: Literal[3600, 7200] = 7200
    review_interval_seconds: int = Field(default=900, ge=60, le=3600)


class SimulationAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    experiment: str = Field(min_length=1)
    decision: Literal["continue", "stop"]
    health: Literal["normal", "abnormal", "unknown"]
    necessity: Literal["necessary", "unnecessary", "uncertain"]
    rationale: str = Field(min_length=16, max_length=2400)
    evidence_refs: list[str] = Field(min_length=1, max_length=16)


def policy_for(manifest):
    value = manifest.get("simulation_policy")
    return SimulationPolicy.model_validate(value).model_dump() if value is not None else None


def enable_health_review(service):
    """Install the enhanced launch default, including existing studies on resume."""
    from .research_service import put

    with service.lock():
        manifest = dict(service.manifest)
        if manifest.get("simulation_policy") is None:
            manifest["simulation_policy"] = SimulationPolicy().model_dump()
            put(service.root / "research.json", manifest)
    return policy_for(service.manifest)


def elapsed_seconds(record, now=None):
    now = time.time() if now is None else now
    heartbeat = record.get("execution_heartbeat") or {}
    if heartbeat.get("observed_at") is not None:
        return max(0, heartbeat.get("elapsed_wall_seconds", 0)) + max(
            0, now - heartbeat["observed_at"]
        )
    started = record.get("started_at")
    return max(0, now - started) if started is not None else 0


def review_state(record, manifest, now=None):
    policy = policy_for(record) or policy_for(manifest)
    if policy is None:
        return None
    now = time.time() if now is None else now
    elapsed = elapsed_seconds(record, now)
    last = record.get("simulation_assessment") or {}
    return dict(
        policy=policy,
        elapsed_seconds=elapsed,
        protected=elapsed < policy["review_after_seconds"],
        review_due=(
            record.get("status") == "running"
            and elapsed >= policy["review_after_seconds"]
            and now >= last.get("next_review_at", 0)
        ),
        last_assessment=last or None,
        health=(record.get("execution_heartbeat") or {}).get("health"),
    )


def validate_stop(record, manifest, assessment=None, *, operator=False, global_authorized=False):
    """An estimate or a director instruction alone cannot cancel a protected job."""
    if operator or global_authorized or record.get("status") not in {"queued", "running"}:
        return None
    state = review_state(record, manifest)
    if state is None:
        return None
    if state["protected"]:
        raise ValueError(
            "Healthy-review simulations are protected from automated stops for the first "
            f"{state['policy']['review_after_seconds']} seconds; "
            "inspect health and allow the calculation to progress"
        )
    if assessment is None:
        raise ValueError(
            "Stopping a simulation after its protected window requires a necessity assessment"
        )
    value = SimulationAssessment.model_validate(assessment)
    if value.experiment != record["id"] or value.decision != "stop":
        raise ValueError("The necessity assessment must explicitly stop this experiment")
    if not all(ref.strip() for ref in value.evidence_refs):
        raise ValueError("Cite observed health, progress or scientific context for the decision")
    return value


def save_assessment(service, assessment, *, director_decision):
    from .research_service import put

    value = SimulationAssessment.model_validate(assessment)
    with service.lock():
        record = service._read("experiments", value.experiment)
        state = review_state(record, service.manifest)
        if state is None:
            raise ValueError("This experiment has no health-review policy")
        if value.decision == "stop":
            validate_stop(record, service.manifest, value.model_dump())
        now = time.time()
        record["simulation_assessment"] = dict(
            **value.model_dump(),
            director_decision=director_decision,
            reviewed_at=now,
            elapsed_seconds=state["elapsed_seconds"],
            next_review_at=now + state["policy"]["review_interval_seconds"],
            authority="Operational necessity assessment; not scientific evidence",
        )
        put(service.root / "experiments" / (record["id"] + ".json"), record)
        return record["simulation_assessment"]


def process_health(pid):
    """Sample process-tree activity; silence or low CPU alone does not mean failure."""
    try:
        import psutil
    except ImportError:
        return dict(available=False, process_alive=True)
    try:
        parent = psutil.Process(pid)
        processes = [parent, *parent.children(recursive=True)]
        cpu, rss, count = 0.0, 0, 0
        for process in processes:
            try:
                times = process.cpu_times()
                cpu += times.user + times.system
                rss += process.memory_info().rss
                count += 1
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return dict(
            available=True,
            process_alive=parent.is_running(),
            process_count=count,
            cpu_seconds=cpu,
            resident_memory_bytes=rss,
        )
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return dict(available=False, process_alive=False)


def runtime_directory():
    return Path(__file__).with_name("simulation_runtime")


def guidance(manifest, *, director=False):
    policy = policy_for(manifest)
    if policy is None:
        return ""
    seconds = policy["review_after_seconds"]
    text = f"""
Simulation health-review policy (operator instruction): requested experiment timeouts are
planning estimates, not kill timers. Observe process activity, native progress, finite values,
and logs. During the first {seconds} seconds do not cancel a numerical job for cost, slow progress,
silent output, an ETA, or a strategy preference. Missing telemetry is uncertainty, not failure.
After {seconds} seconds assess scientific necessity, health, actual progress and completion cost;
explicitly choose continue or stop. Crossing this threshold requests assessment, never a kill.
A justified continuation may finish beyond this window and receives a later necessity review.
The campaign compute deadline and real memory/storage limits remain authoritative; manual
operator cancellation remains available. Numerical completion never implies scientific support.
Do not put short subprocess.run/call/check_call/check_output timeouts, shell `timeout`, alarms,
or private wall-time kill loops around solvers. Managed Python child-command timeouts defer to
the host policy. Use the registered asynchronous execution and health observations.
"""
    if director:
        text += """
For every active_experiment whose simulation_review.review_due is true, return one
simulation_assessments entry with experiment, decision (continue/stop), health, necessity,
rationale and evidence_refs. Cite observed progress/health and the scientific need for a
completed result, including uncertainty. A stop_experiments entry also requires its own
assessment with decision=stop. The host rejects ordinary automated stops during the
protected window.
This policy overrides the ordinary cost-based cancellation guidance for these simulations.
"""
    return text
