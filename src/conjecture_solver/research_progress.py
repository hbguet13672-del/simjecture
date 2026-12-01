"""Receipt-backed advisory targets and empirical cost estimates.

Metric definitions, units, baselines and targets are researcher declarations.
Artifact identity and values are checked by the host. None of this approves a
scientific claim, changes a deadline, or prescribes an experiment schedule.
"""

from __future__ import annotations

import math
import time

from pydantic import BaseModel, ConfigDict, Field


class ProgressRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    experiment: str = Field(pattern=r"^exp_[a-z0-9_-]+$")
    output: str = Field(min_length=1)
    path: str = Field(min_length=1)
    quantity: str = Field(min_length=1, max_length=160)
    unit: str = Field(min_length=1, max_length=80)
    target: float = Field(allow_inf_nan=False)
    baseline: float = Field(default=0, allow_inf_nan=False)
    estimate_rate: bool = False
    series: str = Field(default="", max_length=160)
    cost_context: dict[str, float | str | bool] = Field(default_factory=dict, max_length=32)
    scaling_argument: int | None = Field(default=None, ge=0, le=127)
    limitations: list[str] = Field(default_factory=list, max_length=16)


class ProgressService:
    def progress(self, **kwargs):
        """Record a target observation from a successful, hash-verified JSON output."""
        from .research_service import fingerprint, put

        body = ProgressRequest.model_validate(kwargs).model_dump(mode="json")
        if any(not x or len(x) > 1200 for x in body["limitations"]):
            raise ValueError("Progress limitations must be nonempty and ≤1200 characters")
        record = self._read("experiments", body["experiment"])
        cell = self.compare([body["experiment"]], {"value": [body["output"], body["path"]]})[
            "rows"
        ][0]["metrics"]["value"]
        value = cell["value"]
        if cell["status"] != "available" or type(value) not in {int, float}:
            raise ValueError("Progress requires a finite numeric value from a recorded JSON output")
        body.update(
            value=value,
            artifact_sha256=cell["sha256"],
            measured_wall_seconds=record.get("execution", {}).get("wall_seconds"),
            machine=record.get("machine", "local"),
            capability=record["binding"].get("capability"),
            authority="Verified receipt value; scientific meaning and target are unreviewed",
        )
        if any(type(v) is float and not math.isfinite(v) for v in body["cost_context"].values()):
            raise ValueError("Cost context values must be finite")
        if body["estimate_rate"] and body["target"] <= body["baseline"]:
            raise ValueError("A throughput target must be greater than its declared baseline")
        if body["scaling_argument"] is not None:
            try:
                extent = float(record["binding"]["args"][body["scaling_argument"]])
            except (IndexError, KeyError, ValueError) as error:
                raise ValueError(
                    "The scaling argument must be an actual finite numeric program argument"
                ) from error
            if not math.isfinite(extent) or not math.isclose(
                extent, value, rel_tol=1e-7, abs_tol=1e-12
            ):
                raise ValueError(
                    "The scaling argument must equal the measured physical extent, "
                    "in the registered unit"
                )
        body["cost_identity"] = dict(
            binding=record["binding"],
            machine=record.get("machine", "local"),
            resources=record.get("resources"),
        )
        identifier = "progress_" + fingerprint(body)[:24]
        with self.lock():
            directory = self.root / "progress"
            directory.mkdir(exist_ok=True)
            p = directory / (identifier + ".json")
            if not p.exists():
                put(p, dict(id=identifier, created_at=time.time(), **body))
        return self._read("progress", identifier)

    def estimate_execution_cost(self, reference, execution, context):
        """Linear work estimate, usable only for an identity-compatible execution.

        Context is an explicit investigator declaration, not certified model fidelity.
        Receipt/source/runtime and extent checks prevent silently pooling timings
        from another geometry, program, runtime, input deck or hardware allocation.
        """
        from .scientific_contracts import ExecutionPlan

        proposed = ExecutionPlan.model_validate(execution)
        r = self._read("progress", reference)
        if not r.get("estimate_rate") or not context or context != r.get("cost_context"):
            raise ValueError(
                "Empirical cost requires the same explicit numerical/physical cost_context"
            )
        actual = self._read("experiments", r["experiment"])
        identity = dict(
            binding=actual["binding"],
            machine=actual.get("machine", "local"),
            resources=actual.get("resources"),
        )
        if (
            r.get("cost_identity") != identity
            or actual.get("status") != "succeeded"
            or r.get("measured_wall_seconds") != actual.get("execution", {}).get("wall_seconds")
        ):
            raise ValueError("Empirical cost receipt identity changed or is not successful")
        cell = self.compare([r["experiment"]], {"value": [r["output"], r["path"]]})["rows"][0][
            "metrics"
        ]["value"]
        if (
            cell.get("status") != "available"
            or cell.get("sha256") != r["artifact_sha256"]
            or cell.get("value") != r["value"]
        ):
            raise ValueError("Empirical cost output identity or measured progress changed")
        binding = self._binding(
            proposed.source,
            proposed.args,
            proposed.inputs,
            proposed.capability,
            proposed.remote_inputs,
        )
        old = dict(actual["binding"])
        old_args, new_args = list(old.pop("args")), list(binding.pop("args"))
        index = r.get("scaling_argument")
        if index is not None:
            try:
                extent = float(new_args[index])
                if not math.isfinite(extent) or not math.isclose(
                    extent, r["target"], rel_tol=1e-7, abs_tol=1e-12
                ):
                    raise ValueError(
                        "Prospective scaling argument must equal the registered target"
                    )
                old_args[index] = new_args[index] = "<registered-physical-extent>"
            except (IndexError, ValueError) as error:
                raise ValueError("Invalid prospective scaling argument") from error
        if binding != old or old_args != new_args:
            raise ValueError(
                "Empirical cost requires identical program, inputs, runtime "
                "and non-scaling arguments"
            )
        resources = proposed.resources.model_dump() if proposed.resources else None
        if (proposed.machine or "local") != identity["machine"] or resources != identity[
            "resources"
        ]:
            raise ValueError("Empirical cost requires the same machine and resource allocation")
        span = r["value"] - r["baseline"]
        wall = actual.get("execution", {}).get("wall_seconds")
        if span <= 0 or type(wall) not in {int, float} or wall <= 0:
            raise ValueError("Empirical cost requires positive measured work and wall time")
        estimate = wall * (r["target"] - r["baseline"]) / span
        if not math.isfinite(estimate) or estimate <= 0:
            raise ValueError("Empirical cost estimate must be finite and positive")
        return dict(
            progress=reference,
            experiment=r["experiment"],
            estimated_total_seconds=estimate,
            measured_wall_seconds=wall,
            measured_extent=r["value"],
            target_extent=r["target"],
            unit=r["unit"],
            limitations=r["limitations"],
            authority="Linear receipt-based forecast, not a confidence bound "
            "or scientific approval; "
            "assumes unchanged throughput and excludes analysis/review",
        )

    def progress_summary(self, remaining_seconds):
        """Latest observation per explicitly named series; no cross-series pooling."""
        latest = {}
        for record in sorted(self._all("progress"), key=lambda r: (r["created_at"], r["id"])):
            key = (record["series"] or record["quantity"], record["unit"], record["target"])
            latest[key] = record
        rows = []
        for r in latest.values():
            try:
                cell = self.compare([r["experiment"]], {"value": [r["output"], r["path"]]})["rows"][
                    0
                ]["metrics"]["value"]
            except (ValueError, FileNotFoundError) as error:
                cell = {"reason": str(error)}
            valid = cell.get("sha256") == r["artifact_sha256"] and cell.get("value") == r["value"]
            wall = r.get("measured_wall_seconds")
            span = r["value"] - r["baseline"]
            gap = max(0, r["target"] - r["value"])
            estimate = None
            if (
                valid
                and r["estimate_rate"]
                and span > 0
                and type(wall) in {int, float}
                and wall > 0
            ):
                proposed = wall * gap / span
                if math.isfinite(proposed):
                    estimate = proposed
            rows.append(
                dict(
                    **r,
                    integrity="verified" if valid else "invalid",
                    integrity_error=None if valid else cell.get("reason", "Recorded value changed"),
                    target_reached=valid and r["value"] >= r["target"],
                    estimated_additional_seconds=estimate,
                    exceeds_remaining_budget=estimate is not None and estimate > remaining_seconds,
                    estimate_note="Linear extrapolation from this experiment only, "
                    "assuming similar throughput; excludes analysis/review and may fail "
                    "as physics or resolution changes.",
                )
            )
        return rows[-32:]
