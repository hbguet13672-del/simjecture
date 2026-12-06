"""Opt-in scientific decision support, using the minimal service's locks and receipts.

One immutable version is the transaction commit: a crash never exposes half of an
issue/search update. Shadow records are operator-driven offline evaluations and
are never projected into the baseline worker, director, or their state signatures.
"""

from __future__ import annotations

import copy
import json
import sqlite3
import time
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .scientific_contracts import (
    DEFAULT_TIE_TOLERANCE,
    SCORE_RUBRIC,
    Feedback,
    IssueChange,
    Mechanism,
    Mode,
    Module,
    SearchRequest,
    Selection,
    TasteModel,
    Text,
    rank_candidates,
    ready_issues,
    validate_dependencies,
)


class TasteConfig(TasteModel):
    local_advisor: Literal["off", "shadow", "active"] = "off"
    mode: Literal["off", "shadow", "active"] = "off"
    extensions: dict[Module, Mode] = Field(default_factory=dict)
    legacy_modes: dict[Literal["ledger", "search"], Mode] = Field(default_factory=dict)
    ledger: bool = True
    search: bool = True
    weights: dict[Literal["D", "I", "U", "F"], float] = Field(
        default_factory=lambda: {"D": 0.35, "I": 0.30, "U": 0.20, "F": 0.15}
    )
    tie_tolerance: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] = DEFAULT_TIE_TOLERANCE
    max_cost: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    cost_unit: Text = "USD"

    @model_validator(mode="after")
    def valid_weights(self):
        import math

        if (
            set(self.weights) != {"D", "I", "U", "F"}
            or any(not math.isfinite(v) or not 0 <= v <= 1 for v in self.weights.values())
            or abs(sum(self.weights.values()) - 1) > 1e-9
        ):
            raise ValueError("Require four finite nonnegative weights summing to one")
        if self.mode != "off" and not (self.ledger or self.search or self.legacy_modes):
            raise ValueError("Enable at least one module, or use mode=off")
        return self

    def for_lane(self, lane):
        if not self.legacy_modes:
            return self
        flags = {
            name: self.legacy_modes.get(name, self.mode if getattr(self, name) else "off") == lane
            for name in ("ledger", "search")
        }
        return self.model_copy(update=dict(mode=lane if any(flags.values()) else "off", **flags))


MODELS = {
    "issue": IssueChange,
    "mechanism": Mechanism,
    "search": SearchRequest,
    "select": Selection,
    "feedback": Feedback,
}


def taste_guidance(service, *, director=False):
    """Exactly empty when off/shadow; no extra model calls or resident agents."""
    try:
        config = service.taste_config()
    except (ValueError, OSError, TypeError) as error:
        service.taste_error("configuration", error)
        return ""
    from .scientific_state import guidance

    extra = guidance(config, director=director)
    if config.mode != "active":
        return extra
    if director:
        return extra + (
            "\nScientific decision support is advisory. Inspect scientific_taste in the brief: "
            "prioritize unresolved P0 issues with satisfied dependencies, competing predictions, "
            "candidate controls and actual costs. Stale recommendations require fresh search. "
            "Scores are GPT heuristics, not Bayesian information gain or independent acceptance. "
            "Keep your existing cadence, authority and JSON decision protocol.\n"
        )
    text = (
        "\nScientific decision support (advisory; never replaces independent review):\n"
        "Use lab.taste('schema') for exact JSON schemas and lab.taste('state') for current state. "
        "Mutations use lab.taste(operation, payload={...}, key='stable-request-name', "
        "expected_revision=state['revision']). Retry identical requests with the same key; "
        "use a fresh key for a new scientific revision. lab.taste('get', payload="
        "{'kind':'searches','id':'search_ID'}) retrieves all candidates and frozen predictions. "
    )
    if config.ledger:
        text += (
            "At the initial scientific checkpoint create concrete issues with operation='issue' "
            "and payload={'issue':{issue_id,question,claim_id,priority,status,evidence_gap,"
            "resolution_criteria,...},'reason':...}. Preserve the original scientific task; "
            "register all core requirements as P0. Update after experiments, reviews and "
            "counterexamples. Do not remove issues, lower priorities or weaken criteria. "
            "Resolved needs an applicable independent approved claim review and its evidence; "
            "otherwise use partial/provisional/blocked. Reopen conflicts, preserving history. "
        )
    if config.search:
        text += (
            "At initial core verification, competing mechanisms, anomalies, multiple routes, "
            "high cost, review gaps or replanning: register meaningful mechanisms with "
            "operation='mechanism' (coexistence and unknown explanations are allowed). "
            "Use operation='search' to preregister 2-4 substantially different controlled "
            "experiments, a prediction matrix, outcome-contingent decisions, time/resources/"
            "cost, cheaper alternatives and D/I/U/F scores with reasons and receipt references. "
            "Use an issue target when ledger is enabled; otherwise an original question note ID. "
            "One feasible experiment is allowed with single_candidate_reason. Unknown predictions "
            "or costs need explicit reasons; do not fabricate precision. Read the returned hard "
            "checks/ranking. Select with operation='select', payload={'search':ID,'reason':...}; "
            "it returns a next_test note and run_arguments. Execute through lab.run(...,plan=ID). "
            "Predictions are immutable; a revised prediction needs a new search before running. "
            "When the receipt finishes call operation='feedback' with search, experiment, "
            "metrics={name:[output,JSON_path]}, interpretation and any deviation_reason. "
            "Numeric matches are consistency, never proof; failed simulations never falsify "
            "physics. Unexecuted alternatives retain unknown outcomes. Ordinary reading/editing/"
            "debugging and unambiguous low-cost tasks need no search. "
        )
    return (
        extra
        + text
        + (
            "Use lab.taste('sync') to incorporate new receipt/review references. On a taste API "
            "error, record the reason in lab.note and continue the original lab workflow; "
            "do not weaken evidence rules or wait for another agent.\n"
        )
    )


class TasteService:
    def frozen_taste_config(self):
        return TasteConfig.model_validate(self.manifest.get("scientific_taste", {}))

    def taste_config(self):
        return self.frozen_taste_config().for_lane("active")

    def _taste_versions(self):
        return self.root / "scientific_taste" / "versions"

    def taste_error(self, component, error):
        """Best-effort diagnostics outside the scientific state; never breaks recovery."""
        from .research_service import fingerprint, put

        try:
            body = dict(component=component, reason=str(error)[:1000], fallback="original_workflow")
            directory = self.root / "taste_errors"
            directory.mkdir(exist_ok=True)
            path = directory / (fingerprint(body)[:24] + ".json")
            if not path.exists():
                put(path, body | {"observed_at": time.time()})
        except (OSError, ValueError, TypeError):
            pass

    def _taste_load(self):
        from .research_service import fingerprint

        paths = sorted(self._taste_versions().glob("*.json"))
        if not paths:
            return dict(
                revision=0,
                issues={},
                mechanisms={},
                searches={},
                feedback={},
                observed={},
                requests={},
                previous=None,
            )
        path = paths[-1]
        state = json.loads(path.read_text())
        if path.stem != f"{state['revision']:08d}_{fingerprint(state)}":
            raise ValueError("Scientific taste version integrity check failed")
        if len(paths) != state["revision"] or state["previous"] != (
            paths[-2].name if len(paths) > 1 else None
        ):
            raise ValueError("Scientific taste history is incomplete")
        return state

    def _taste_save(self, state):
        from .research_service import fingerprint, put

        directory = self._taste_versions()
        directory.mkdir(parents=True, exist_ok=True)
        paths = sorted(directory.glob("*.json"))
        state["previous"] = paths[-1].name if paths else None
        state["revision"] += 1
        put(directory / f"{state['revision']:08d}_{fingerprint(state)}.json", state)

    def _taste_external(self, *, planned=False):
        """No moving clocks; bind commands, evidence, budget, tools and task versions."""
        from .research_service import fingerprint, sha

        files = {
            str(p.relative_to(self.work)): sha(p)
            for p in sorted(self.work.rglob("*"))
            if not planned
            and p.is_file()
            and not p.is_symlink()
            and not any(
                x.startswith(".") or x == "__pycache__" for x in p.relative_to(self.work).parts
            )
            and p.name not in {"lab.py", "RESEARCH_GUIDE.md", "RESEARCH_BRIEF.md"}
        }
        if planned:
            from .scientific_state import Journal

            inputs = Journal(self, "active").snapshot("cognition")[1].get("scientific_inputs", {})
            names = {r["source"] for r in inputs.values() if r["source"] != "operator_protocol"}
            names.update(Journal(self, "active").snapshot("workflow")[1].get("input_sources", {}))
            names.discard("operator_protocol")
            files = {
                name: sha(self.work / name) if (self.work / name).is_file() else None
                for name in names
            }
        records = {
            kind: {
                r["id"]: fingerprint(
                    {
                        k: v
                        for k, v in r.items()
                        if k
                        not in {
                            "telemetry",
                            "execution_heartbeat",
                            "transport_status",
                            "pid",
                            "worker_identity",
                        }
                    }
                )
                for r in self._all(kind)
            }
            for kind in (
                "experiments",
                "reviews",
                "methods",
                "commitments",
                "notebook",
                "capability_additions",
                "storage_adjustments",
                "operator_steering/messages",
            )
        }
        return fingerprint(dict(manifest=self.manifest, records=records, files=files))

    def _taste_reference(self, kind, identifier):
        try:
            return self._read(kind, identifier)
        except FileNotFoundError as error:
            raise ValueError(f"Unknown {kind} reference: {identifier}") from error

    def _taste_claim(self, identifier):
        if identifier != "root":
            self._taste_reference("commitments", identifier)

    def _taste_target(self, state, identifier):
        if identifier in state["issues"]:
            return state["issues"][identifier]["claim_id"]
        note = self._taste_reference("notebook", identifier)
        if note["kind"] != "question":
            raise ValueError("Search-only targets must be existing question notes")
        return note["claim"]

    def _taste_evidence(self, refs, *, qualified=False, claim="root"):
        records = [self._taste_reference("experiments", identifier) for identifier in refs]
        if qualified:
            if not records:
                raise ValueError("Scientific judgment requires actual successful evidence")
            self.packet(
                dict(
                    claim=claim,
                    experiments=refs,
                    disposition="unresolved",
                    conclusion="Verify receipt identities for advisory scientific judgment.",
                ),
                include_history=False,
            )
        return records

    def _taste_reviews(self, refs):
        rows = []
        for identifier in refs:
            if identifier.startswith("method_"):
                rows.append(self._taste_reference("methods", identifier))
            else:
                rows.append(self._taste_reference("reviews", identifier))
        return rows

    def _taste_issue(self, state, payload):
        change = IssueChange.model_validate(payload)
        row = change.issue.model_dump(mode="json")
        identifier = row["issue_id"]
        before = state["issues"].get(identifier)
        self._taste_claim(row["claim_id"])
        self._taste_evidence(row["evidence_refs"])
        reviews = self._taste_reviews(row["review_refs"])
        for mechanism in row["related_hypotheses"]:
            if mechanism not in state["mechanisms"]:
                raise ValueError(f"Unknown mechanism: {mechanism}")
            if state["mechanisms"][mechanism]["target"] != identifier:
                raise ValueError("Issue mechanism belongs to a different target")
        plans = {c["candidate_id"]: c for s in state["searches"].values() for c in s["candidates"]}
        if set(row["candidate_plans"]) - plans.keys():
            raise ValueError("Unknown candidate plan")
        if any(plans[p]["target"] != identifier for p in row["candidate_plans"]):
            raise ValueError("Candidate plan belongs to another scientific issue")
        if before:
            for field in ("question", "claim_id"):
                if before[field] != row[field]:
                    raise ValueError(f"Issue {field} is immutable; add a linked new issue")
            if row["priority"] > before["priority"]:
                raise ValueError("Cannot lower an issue priority to evade requirements")
            for field in (
                "resolution_criteria",
                "dependencies",
                "evidence_refs",
                "review_refs",
                "related_hypotheses",
                "candidate_plans",
            ):
                if set(before[field]) - set(row[field]):
                    raise ValueError(
                        f"Cannot remove {field}; preserve scientific requirements/history"
                    )
        if row["status"] == "resolved":
            approved = [
                r
                for r in reviews
                if (
                    r.get("claim") == row["claim_id"]
                    and r.get("status") == "resolved"
                    and r.get("verdict", {}).get("decision") == "approved"
                    and set(row["evidence_refs"]).issubset(r.get("experiments", []))
                )
            ]
            if not approved:
                raise ValueError(
                    "Resolved issues require an applicable independent approved review"
                )
            self._taste_evidence(row["evidence_refs"], qualified=True, claim=row["claim_id"])
            newest = max(r.get("resolved_at", r.get("created_at", 0)) for r in approved)
            if any(
                r.get("claim") == row["claim_id"]
                and r.get("verdict", {}).get("decision") == "needs_revision"
                and r.get("resolved_at", r.get("created_at", 0)) > newest
                for r in self._all("reviews")
            ):
                raise ValueError("A later independent review has unresolved evidence gaps")
        history = (before or {}).get("revision_history", [])
        row["revision_history"] = [
            *history,
            dict(
                revision=state["revision"] + 1,
                at=time.time(),
                reason=change.reason,
                before={k: before[k] for k in type(change.issue).model_fields} if before else None,
            ),
        ]
        state["issues"][identifier] = row
        validate_dependencies(state["issues"])
        if row["status"] == "resolved" and any(
            state["issues"][d]["status"] != "resolved" for d in row["dependencies"]
        ):
            raise ValueError("Cannot resolve an issue with unresolved prerequisites")
        return row

    def _taste_mechanism(self, state, payload):
        row = Mechanism.model_validate(payload).model_dump(mode="json")
        identifier = row["mechanism_id"]
        before = state["mechanisms"].get(identifier)
        claim = self._taste_target(state, row["target"])
        if row["claim_id"]:
            self._taste_claim(row["claim_id"])
        reviews = self._taste_reviews(row["review_refs"])
        self._taste_evidence(
            row["evidence_refs"],
            qualified=row["status"] in {"consistent", "conflicting", "excluded"},
            claim=claim,
        )
        if row["status"] == "excluded" and not any(
            r.get("claim") == row["claim_id"]
            and row["claim_id"] is not None
            and r.get("verdict", {}).get("decision") == "approved"
            and r["verdict"].get("disposition") == "falsified"
            and set(row["evidence_refs"]).issubset(r.get("experiments", []))
            for r in reviews
        ):
            raise ValueError(
                "Mechanism exclusion requires independent falsification of its own claim"
            )
        if before and any(
            before[k] != row[k]
            for k in (
                "target",
                "claim_id",
                "explanation",
                "applicable_conditions",
                "observable_predictions",
            )
        ):
            raise ValueError("Mechanism meaning is immutable; register a new mechanism ID")
        if before and set(before["evidence_refs"]) - set(row["evidence_refs"]):
            raise ValueError("Cannot remove prior mechanism evidence")
        if before and before["status"] != "untested" and row["status"] == "untested":
            raise ValueError("A tested mechanism cannot be reset to untested")
        row["revision_history"] = [
            *(before or {}).get("revision_history", []),
            dict(
                revision=state["revision"] + 1,
                at=time.time(),
                previous_status=(before or {}).get("status"),
            ),
        ]
        state["mechanisms"][identifier] = row
        issue = state["issues"].get(row["target"])
        if issue and identifier not in issue["related_hypotheses"]:
            issue["related_hypotheses"].append(identifier)
        return row

    def _taste_checks(self, state, candidate, budget):
        reasons = []
        target = state["issues"].get(candidate["target"])
        if target and target["issue_id"] not in {
            r["issue_id"] for r in ready_issues(state["issues"])
        }:
            reasons.append("Target issue is blocked, resolved or has unresolved dependencies")
        for dependency in candidate["dependencies"]:
            if dependency in state["issues"]:
                if state["issues"][dependency]["status"] != "resolved":
                    reasons.append(f"Unresolved prerequisite issue: {dependency}")
            else:
                r = self._taste_reference("experiments", dependency)
                if r["status"] != "succeeded":
                    reasons.append(f"Unsuccessful prerequisite experiment: {dependency}")
        planned = candidate["execution"] is None
        execution = candidate["execution"] or dict(
            timeout=0, resources=None, machine=None, capability=None
        )
        binding = None
        try:
            if not planned:
                binding = self._binding(
                    execution["source"],
                    execution["args"],
                    execution["inputs"],
                    execution["capability"],
                    execution["remote_inputs"] or None,
                )
            from pathlib import Path

            from .worker_protocol import distinct_files

            outputs = execution.get("outputs", [])
            if any(Path(p).is_absolute() or ".." in Path(p).parts for p in outputs):
                raise ValueError("Outputs must remain inside the experiment workspace")
            if binding and set(outputs) & (
                set(binding["inputs"]) | set(binding.get("remote_inputs", {}))
            ):
                raise ValueError("Output cannot replace a source/input")
            if binding:
                distinct_files([*binding["inputs"], *binding.get("remote_inputs", {}), *outputs])
            if execution.get("method") is not None:
                self._taste_reference("methods", execution["method"])
            if not planned:
                self.check_method(binding, execution["method"], execution["stage"])
        except (OSError, ValueError, KeyError) as error:
            reasons.append(f"Tool/source/method check: {error}")
        for p in candidate["predictions"]:
            if p["mechanism"] not in state["mechanisms"]:
                raise ValueError(f"Unknown prediction mechanism: {p['mechanism']}")
            if state["mechanisms"][p["mechanism"]]["target"] != candidate["target"]:
                raise ValueError("Prediction mechanism addresses a different target")
        expected = {
            m["mechanism_id"]
            for m in state["mechanisms"].values()
            if m["target"] == candidate["target"] and m["status"] != "excluded"
        }
        missing = expected - {p["mechanism"] for p in candidate["predictions"]}
        if missing and not candidate["missing_predictions_reason"]:
            raise ValueError("Prediction matrix omits active mechanisms without a reason")
        for control in candidate["controls"]:
            self._taste_evidence(control["evidence_refs"])
        if not candidate["predictions"] or all(
            p["expected"] is None for p in candidate["predictions"]
        ):
            reasons.append("Predictions are unknown; first acquire a discriminating basis")
        if candidate["estimated_seconds"] is None:
            reasons.append("Unknown time cost; run a bounded timing/qualification pilot")
        elif candidate["estimated_seconds"] > budget or execution["timeout"] > budget:
            reasons.append("Time estimate or timeout exceeds available search/compute budget")
        if candidate["estimated_cost"] is None:
            reasons.append("Unknown resource cost; do not assume zero")
        config = self.taste_config()
        if candidate["cost_unit"] != config.cost_unit and not (
            planned and candidate["cost_unit"] == "wall_seconds"
        ):
            reasons.append("Cost unit differs from configured unit; no implicit conversion")
        if (
            config.max_cost is not None
            and candidate["cost_unit"] == config.cost_unit
            and (
                candidate["estimated_cost"] is None or candidate["estimated_cost"] > config.max_cost
            )
        ):
            reasons.append("Cost exceeds configured allowance or is unknown")
        storage = self.artifact_storage()
        limits = self.storage_limits()
        storage_estimate = candidate["estimated_storage_bytes"]
        if storage_estimate is None and not planned:
            reasons.append("Unknown storage requirement")
        elif storage_estimate is not None and storage_estimate > min(
            limits["max_experiment_bytes"],
            limits["max_total_bytes"] - storage["used_bytes"] - storage["reserved_bytes"],
        ):
            reasons.append("Storage exceeds current allowance")
        pool = self.execution_pool()
        resources = execution["resources"]
        machine = execution["machine"]
        if resources or machine:
            if not pool:
                reasons.append("Worker resources require an execution pool")
            else:
                choices = [machine] if machine else list(pool["workers"])
                if any(m not in pool["workers"] for m in choices):
                    reasons.append("Unknown execution worker")
                else:
                    capable = []
                    for m in choices:
                        cap = pool["workers"][m]["profile"]["config"]
                        if resources and (
                            resources["cpus"] > cap["cpus"]
                            or resources["memory_mb"] > cap["memory_mb"]
                            or resources["gpus"] > len(cap["gpu_ids"])
                        ):
                            continue
                        alias = pool["capabilities"].get(execution["capability"])
                        if alias and alias["machine"] != m:
                            continue
                        capable.append(m)
                    if not capable:
                        reasons.append("No configured worker can satisfy requested resources/tool")
        if (
            binding
            and not candidate.get("replication_reason")
            and any(
                r["binding"] == binding
                and r["outputs"] == execution["outputs"]
                and r["status"] == "succeeded"
                for r in self._all("experiments")
            )
        ):
            reasons.append("Duplicate completed experiment; justify a replication as a new plan")
        return reasons, binding

    def _taste_search(self, state, payload):
        from .research_finalization import execution_deadline

        request = SearchRequest.model_validate(payload).model_dump(mode="json")
        if request["search_id"] in state["searches"]:
            raise ValueError("Duplicate search ID; predictions cannot be overwritten")
        self._taste_target(state, request["target"])
        used = {c["candidate_id"] for s in state["searches"].values() for c in s["candidates"]}
        if used & {c["candidate_id"] for c in request["candidates"]}:
            raise ValueError("Duplicate candidate ID")
        budget = min(
            request["budget_seconds"], max(0, execution_deadline(self.manifest) - time.time())
        )
        checks, bindings = {}, {}
        for c in request["candidates"]:
            self._taste_evidence(c["score"]["evidence_refs"])
            checks[c["candidate_id"]], bindings[c["candidate_id"]] = self._taste_checks(
                state, c, budget
            )
        config = self.taste_config()
        ranking, recommended = rank_candidates(
            request["candidates"], checks, config.weights, config.tie_tolerance
        )
        row = request | dict(
            created_at=time.time(),
            registered_revision=state["revision"] + 1,
            prediction_version=1,
            external_signature=self._taste_external(),
            planned_signature=self._taste_external(planned=True),
            ranking=ranking,
            recommended=recommended,
            bindings=bindings,
            budget_seconds_available=budget,
            weights=config.weights,
            selected=None,
            selection=None,
            plan=None,
            actual_experiments=[],
            authority="GPT scientific heuristics plus host constraints; not scientific acceptance",
        )
        state["searches"][request["search_id"]] = row
        issue = state["issues"].get(request["target"])
        if issue:
            issue["candidate_plans"].extend(c["candidate_id"] for c in request["candidates"])
        return row

    def _taste_search_current(self, state, row, *, candidate_id=None):
        from .research_finalization import execution_deadline

        revision = row.get("selected_revision") or row["registered_revision"]
        candidate = next(
            (
                c
                for c in row["candidates"]
                if c["candidate_id"] == (candidate_id or row["selected"] or row["recommended"])
            ),
            None,
        )
        remaining = execution_deadline(self.manifest) - time.time()
        fits = remaining > 0 and (
            candidate is None
            or (
                candidate["estimated_seconds"] is not None
                and max(
                    candidate["estimated_seconds"], (candidate["execution"] or {}).get("timeout", 0)
                )
                <= remaining
            )
        )
        return (
            fits
            and revision == state["revision"]
            and (
                row.get("planned_signature") == self._taste_external(planned=True)
                if candidate is not None and candidate["execution"] is None
                else row["external_signature"] == self._taste_external()
            )
        )

    def _taste_select(self, state, payload, *, existing_plan=None):
        from .research_finalization import execution_deadline

        selection = Selection.model_validate(payload).model_dump(mode="json")
        row = state["searches"].get(selection["search"])
        if not row:
            raise ValueError("Unknown experiment search")
        if row["selected"] is not None:
            raise ValueError("Search already selected; request a fresh search")
        if (
            self.taste_config().mode == "active"
            and self.taste_config().extensions.get("oed") == "active"
        ):
            from .scientific_state import Journal

            _, ideas = Journal(self, "active").snapshot("ideas")
            design = ideas.get("bayesian_designs", {}).get(row["search_id"])
            if design:
                from .scientific_ideas import validate_calibration

                validate_calibration(self, design)
                row["heuristic_recommended"] = row["recommended"]
                row["recommended"] = design["recommended"]
                row["selection_criterion"] = design["criterion"]
                if selection["candidate"] and not any(
                    r["candidate"] == selection["candidate"] and r["eligible"]
                    for r in design["ranking"]
                ):
                    raise ValueError(
                        "Explicit choice violates the prospectively registered design constraints"
                    )
        chosen = selection["candidate"] or row["recommended"]
        if not self._taste_search_current(state, row, candidate_id=chosen):
            raise ValueError(
                "Stale recommendation: scientific state or budget changed; search again"
            )
        candidate = next((c for c in row["candidates"] if c["candidate_id"] == chosen), None)
        if candidate is None:
            raise ValueError(
                "No eligible candidate; repair missing information or use original workflow"
            )
        reasons, binding = self._taste_checks(
            state,
            candidate,
            min(row["budget_seconds"], max(0, execution_deadline(self.manifest) - time.time())),
        )
        if reasons:
            raise ValueError("Candidate is ineligible: " + "; ".join(reasons))
        if binding != row["bindings"][chosen]:
            raise ValueError("Stale prediction input binding; register a new search")
        # Reuse the notebook's exact model, identity and append operation under our lock.
        from .research_notebook import ResearchNote

        alternatives = {
            p["mechanism"]: (p["expected"] or ("Unknown: " + p["unknown_reason"]))[:1200]
            for p in candidate["predictions"][:8]
        }
        body = ResearchNote(
            statement=candidate["operation"],
            kind="next_test",
            alternatives=alternatives,
            estimated_seconds=candidate["estimated_seconds"],
            claim=self._taste_target(state, row["target"]),
            sources=[f"Scientific taste search {row['search_id']} prediction version 1"],
        ).model_dump(mode="json")
        body["evidence_bindings"] = {}
        if self.taste_config().mode == "shadow":
            # Never insert a shadow next_test into baseline notebook context.
            plan = dict(id=None, authority="isolated_shadow_plan", **body)
        else:
            used = {r.get("plan") for r in self._all("experiments")}
            used.update(s.get("plan") for s in state["searches"].values())
            candidates = [
                plan_id
                for plan_id, node in self.direction_plans().items()
                if plan_id not in used
                and node["claim_id"] == body["claim"]
                and node.get("issue_id") in (None, row["target"])
                and node["test"].strip() == candidate["operation"].strip()
            ]
            if existing_plan is not None:
                plan = self._read("notebook", existing_plan)
                if (
                    plan["kind"] != "next_test"
                    or plan["claim"] != body["claim"]
                    or plan["statement"].strip() != candidate["operation"].strip()
                ):
                    raise ValueError(
                        "Existing plan must specify this prospective candidate and claim"
                    )
                if existing_plan in used:
                    raise ValueError("Existing plan already has a search or experiment")
            else:
                plan = (
                    self._read("notebook", candidates[0])
                    if len(candidates) == 1
                    else self._save_note(body)
                )
        row["selection_outcomes"] = {
            r["candidate"]: dict(
                selected=r["candidate"] == chosen,
                reason=selection["reason"]
                if r["candidate"] == chosen
                else "Worker selected another candidate: " + selection["reason"]
                if r["candidate"] == row["recommended"]
                else r["selection_reason"],
            )
            for r in row["ranking"]
        }
        row.update(
            selected=chosen,
            selection=selection,
            plan=plan["id"],
            selected_revision=state["revision"] + 1,
            external_signature=self._taste_external(),
            planned_signature=self._taste_external(planned=True),
        )
        arguments = {
            k: v
            for k, v in (candidate["execution"] or {}).items()
            if v is not None and k != "remote_inputs"
        }
        if (candidate["execution"] or {}).get("remote_inputs"):
            arguments["remote_inputs"] = candidate["execution"]["remote_inputs"]
        arguments["plan"] = plan["id"]
        return dict(
            search=row["search_id"],
            candidate=chosen,
            plan=plan,
            run_arguments=arguments,
            implementation_required=candidate["execution"] is None,
            recommended=row["recommended"],
            adopted_recommendation=chosen == row["recommended"],
            mode=self.taste_config().mode,
        )

    def _taste_feedback(self, state, payload):
        from .research_service import fingerprint

        feedback = Feedback.model_validate(payload).model_dump(mode="json")
        row = state["searches"].get(feedback["search"])
        if not row or not row["selected"]:
            raise ValueError("Feedback requires a selected search")
        experiment = self._taste_reference("experiments", feedback["experiment"])
        if experiment["status"] in {"queued", "running"}:
            raise ValueError("Actual outcomes are unknown until the experiment finishes")
        selected = next(c for c in row["candidates"] if c["candidate_id"] == row["selected"])
        shadow = self.taste_config().mode == "shadow"
        matches = (
            (shadow or (row["plan"] is not None and experiment.get("plan") == row["plan"]))
            and experiment["binding"] == row["bindings"][row["selected"]]
            and experiment["created_at"] >= row["created_at"]
            and experiment.get("stage", "evidence")
            == (selected["execution"] or row.get("admitted_execution", {})).get("stage", "evidence")
            and experiment.get("method")
            == (selected["execution"] or row.get("admitted_execution", {})).get("method")
        )
        if not matches and not feedback["deviation_reason"]:
            raise ValueError("Execution deviates from the selected plan; explain deviation_reason")
        values = (
            self.compare([experiment["id"]], feedback["metrics"])["rows"][0]
            if feedback["metrics"]
            else None
        )
        eligible = False
        limitation = (
            "Execution failure, changed plan or exploratory result is not scientific falsification"
        )
        if (
            matches
            and experiment["status"] == "succeeded"
            and experiment.get("stage", "evidence") == "evidence"
        ):
            try:
                self._taste_evidence(
                    [experiment["id"]],
                    qualified=True,
                    claim=self._taste_target(state, row["target"]),
                )
                eligible = True
                limitation = "Range checks are unreviewed interpretation; consistency is not proof"
            except (OSError, ValueError, KeyError) as error:
                limitation = str(error)
        outcomes = []
        for p in selected["predictions"]:
            cell = (values or {}).get("metrics", {}).get(p["metric"], {})
            value = cell.get("value")
            outcome = "unknown"
            if (
                eligible
                and cell.get("status") == "available"
                and type(value) in {int, float}
                and (p["lower"] is not None or p["upper"] is not None)
            ):
                outcome = (
                    "consistent"
                    if (
                        (p["lower"] is None or value >= p["lower"])
                        and (p["upper"] is None or value <= p["upper"])
                    )
                    else "conflicting"
                )
                mechanism = state["mechanisms"][p["mechanism"]]
                # Preserve conflicts across measurements; a later matching point cannot erase them.
                previous = mechanism["status"]
                mechanism["status"] = (
                    "conflicting"
                    if outcome == "conflicting" or previous in {"conflicting", "excluded"}
                    else outcome
                )
                if experiment["id"] not in mechanism["evidence_refs"]:
                    mechanism["evidence_refs"].append(experiment["id"])
                mechanism["revision_history"].append(
                    dict(
                        revision=state["revision"] + 1,
                        at=time.time(),
                        previous_status=previous,
                        reason="Prospective bound comparison (not independent acceptance)",
                    )
                )
            outcomes.append(
                dict(
                    mechanism=p["mechanism"],
                    observable=p["observable"],
                    outcome=outcome,
                    metric=cell,
                    prediction=p,
                )
            )
        result = feedback | dict(
            id="feedback_" + fingerprint(feedback)[:24],
            created_at=time.time(),
            matched_plan=matches,
            observational_shadow_match=matches if shadow else None,
            scientific_evidence_eligible=eligible,
            recommended=row["recommended"],
            selected=row["selected"],
            adopted=None
            if shadow
            else matches
            and row["selected"] == row["recommended"]
            and experiment.get("scientific_taste", {}).get("current_at_admission", False),
            actual_cost=dict(
                wall_seconds=(experiment.get("execution") or {}).get("wall_seconds"),
                resources=experiment.get("resources"),
                monetary_cost=None,
                resource_note="Receipt reservation is not measured CPU/GPU usage",
            ),
            outcomes=outcomes,
            limitation=limitation,
            receipt_sha256=fingerprint(experiment),
            unexecuted_outcomes="unknown; no counterfactual ranking inferred",
        )
        if any(
            f["search"] == row["search_id"] and f["experiment"] == experiment["id"]
            for f in state["feedback"].values()
        ):
            raise ValueError("Outcome already recorded; predictions and feedback are append-only")
        state["feedback"][result["id"]] = result
        if experiment["id"] not in row["actual_experiments"]:
            row["actual_experiments"].append(experiment["id"])
        issue = state["issues"].get(row["target"])
        if issue and eligible:
            if experiment["id"] not in issue["evidence_refs"]:
                issue["evidence_refs"].append(experiment["id"])
            # A rival's failed prediction may distinguish mechanisms; it is not
            # automatically a contradiction of the issue's accepted conclusion.
            conflict = feedback["issue_conflict"] is not None
            old = issue["status"]
            if conflict and old == "resolved":
                issue["status"] = "open"
            elif old == "open":
                issue["status"] = "partial"
            issue["revision_history"].append(
                dict(
                    revision=state["revision"] + 1,
                    at=time.time(),
                    previous_status=old,
                    reason="Actual evidence received; conflict reopens a resolved issue"
                    if conflict
                    else "Actual evidence received; independent resolution still required",
                )
            )
        return result

    def _taste_sync(self, state):
        """Project terminal receipts; never close science from an execution status."""
        from .research_service import fingerprint

        changes = []
        if self.taste_config().extensions.get("progress") == "active":
            from .scientific_memory import sync_scoped_issues

            changes.extend(sync_scoped_issues(self, state))
        plans = self.direction_plans()
        for kind in ("experiments", "methods", "reviews"):
            for row in self._all(kind):
                # Skip operational heartbeats; only terminal facts/review returns matter here.
                if row.get("status") in {"queued", "running"}:
                    continue
                digest = fingerprint(row)
                key = kind + "/" + row["id"]
                if state["observed"].get(key) == digest:
                    continue
                state["observed"][key] = digest
                changes.append(key)
                if kind == "experiments":
                    for search in state["searches"].values():
                        if search["plan"] is not None and search["plan"] == row.get("plan"):
                            if row["id"] not in search["actual_experiments"]:
                                search["actual_experiments"].append(row["id"])
                            search.setdefault("execution_receipts", {})[row["id"]] = dict(
                                execution=row["status"],
                                receipt_sha256=digest,
                                wall_seconds=(row.get("execution") or {}).get("wall_seconds"),
                                feedback="pending; do not infer scientific outcomes",
                            )
                for issue in state["issues"].values():
                    searches = [
                        s for s in state["searches"].values() if s["target"] == issue["issue_id"]
                    ]
                    node = plans.get(row.get("plan"), {})
                    linked = kind == "experiments" and (
                        node.get("issue_id") == issue["issue_id"]
                        or any(
                            s["plan"] is not None and s["plan"] == row.get("plan") for s in searches
                        )
                    )
                    review = kind == "reviews" and row.get("claim") == issue["claim_id"]
                    method = kind == "methods" and any(
                        (c["execution"] or {}).get("method") == row["id"]
                        for s in searches
                        for c in s["candidates"]
                    )
                    if not (linked or review or method):
                        continue
                    if (
                        linked
                        and row["id"] not in issue["evidence_refs"]
                        and row["status"] == "succeeded"
                        and row.get("stage", "evidence") == "evidence"
                    ):
                        try:
                            self._taste_evidence([row["id"]], qualified=True, claim="root")
                        except (OSError, ValueError, KeyError):
                            pass
                        else:
                            issue["evidence_refs"].append(row["id"])
                    if (review or method) and row["id"] not in issue["review_refs"]:
                        issue["review_refs"].append(row["id"])
                    before = issue["status"]
                    if (review and row.get("verdict", {}).get("decision") == "needs_revision") or (
                        method and row.get("verdict", {}).get("decision") == "revise"
                    ):
                        if before in {"resolved", "provisional"}:
                            issue["status"] = "open"
                        gaps = row.get("verdict", {}).get(
                            "evidence_gaps" if review else "prerequisites", []
                        )
                        if gaps:
                            issue["evidence_gap"] = "; ".join(gaps)[:2400]
                    issue["revision_history"].append(
                        dict(
                            revision=state["revision"] + 1,
                            at=time.time(),
                            previous_status=before,
                            reason=f"New {kind} receipt: {row['id']}; inspect before judgment",
                        )
                    )
        return dict(changes=changes)

    def taste(self, operation="state", payload=None, *, key=None, expected_revision=None):
        """Reject a malformed decision locally, preserving the original working lab API."""
        try:
            return self._taste_operation(
                operation, payload, key=key, expected_revision=expected_revision
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.taste_error(str(operation)[:80], error)
            raise

    def _taste_operation(
        self, operation="state", payload=None, *, key=None, expected_revision=None
    ):
        """Validate and atomically commit one scientific decision."""
        from .research_service import fingerprint

        config = self.taste_config()
        payload = {} if payload is None else payload
        if not isinstance(payload, dict):
            raise ValueError("Taste payload must be an object")
        if operation == "extension_status":
            from .scientific_state import module_status

            if payload:
                raise ValueError("extension_status takes an empty payload")
            return module_status(self)
        if operation in {"science", "science_schema"}:
            from .scientific_contracts import command, enabled, schema

            if config.mode != "active" and not enabled(self, "active"):
                raise ValueError("Scientific records require an active Harness module")
            return schema() if operation == "science_schema" else command(self, "active", payload)
        if operation in {"extension", "extension_schema", "extension_record"}:
            from .scientific_state import catalog, command, exchange_record

            if operation == "extension_schema":
                if set(payload) - {"module"}:
                    raise ValueError("Use module to request its schema")
                return catalog(self, "active", payload.get("module"))
            if operation == "extension_record":
                return exchange_record(self, "active", payload)
            return command(self, "active", payload, key=key, expected_revision=expected_revision)
        if config.mode == "off":
            return dict(mode="off", revision=0, enabled=False)
        if operation == "schema":
            return dict(
                operations={k: v.model_json_schema() for k, v in MODELS.items()},
                config=TasteConfig.model_json_schema(),
                rubric=SCORE_RUBRIC,
                weights_origin="Project initial configuration, not a fixed algorithm in the papers",
                read_operations=["state", "get", "sync"],
            )
        if expected_revision is not None and (
            type(expected_revision) is not int or expected_revision < 0
        ):
            raise ValueError("expected_revision must be a nonnegative integer")
        if key is not None and (not isinstance(key, str) or not key.strip() or len(key) > 160):
            raise ValueError("Use a nonempty request key of at most 160 characters")
        with self.lock():
            state = self._taste_load()
            if operation == "state":
                return self._taste_view(state, payload)
            if operation == "get":
                if set(payload) != {"kind", "id"} or payload["kind"] not in {
                    "issues",
                    "mechanisms",
                    "searches",
                    "feedback",
                }:
                    raise ValueError("Get needs kind and id")
                try:
                    row = copy.deepcopy(state[payload["kind"]][payload["id"]])
                except KeyError as error:
                    raise ValueError("Unknown taste record") from error
                if payload["kind"] == "searches":
                    row["current"] = self._taste_search_current(state, row)
                return row
            if operation not in {*MODELS, "sync"}:
                raise ValueError("Unknown taste operation")
            if operation == "issue" and not config.ledger:
                raise ValueError("Scientific Issue Ledger is disabled")
            if operation in {"mechanism", "search", "select", "feedback"} and not config.search:
                raise ValueError("Discriminative Experiment Search is disabled")
            signature = fingerprint(dict(operation=operation, payload=payload))
            request_key = key or signature
            if operation != "sync" and request_key in state["requests"]:
                prior = state["requests"][request_key]
                if signature != prior["signature"]:
                    raise ValueError("Request key reused for different content")
                return prior["result"]
            if expected_revision is not None and expected_revision != state["revision"]:
                raise ValueError("Concurrent scientific state change; reread and retry")
            function = getattr(self, "_taste_" + operation)
            result = function(state) if operation == "sync" else function(state, payload)
            if operation == "sync" and not result["changes"]:
                return result | dict(revision=state["revision"])
            result = copy.deepcopy(result) | dict(revision=state["revision"] + 1)
            if operation != "sync":
                state["requests"][request_key] = dict(signature=signature, result=result)
            # If a resolved prerequisite is reopened, dependent conclusions
            # become provisional in the same transaction, including transitively.
            changed = True
            while changed:
                changed = False
                for issue in state["issues"].values():
                    if issue["status"] == "resolved" and any(
                        state["issues"][d]["status"] != "resolved" for d in issue["dependencies"]
                    ):
                        issue["status"] = "provisional"
                        issue["revision_history"].append(
                            dict(
                                revision=state["revision"] + 1,
                                at=time.time(),
                                previous_status="resolved",
                                reason="A prerequisite was reopened",
                            )
                        )
                        changed = True
            self._taste_save(state)
            return result

    def _taste_view(self, state, payload):
        limit, offset = payload.get("limit", 20), payload.get("offset", 0)
        if (
            set(payload) - {"limit", "offset"}
            or type(limit) is not int
            or not 1 <= limit <= 100
            or (type(offset) is not int or offset < 0)
        ):
            raise ValueError("State uses limit 1..100 and nonnegative offset")
        issues = sorted(
            state["issues"].values(),
            key=lambda r: (r["status"] == "resolved", r["priority"], r["issue_id"]),
        )
        searches = sorted(state["searches"].values(), key=lambda r: r["created_at"], reverse=True)
        return dict(
            mode=self.taste_config().mode,
            revision=state["revision"],
            ready=[r["issue_id"] for r in ready_issues(state["issues"])][:limit],
            issues=copy.deepcopy(issues[offset : offset + limit]),
            mechanisms=copy.deepcopy(list(state["mechanisms"].values())[offset : offset + limit]),
            searches=[
                dict(
                    search_id=r["search_id"],
                    target=r["target"],
                    recommended=r["recommended"],
                    selected=r["selected"],
                    plan=r["plan"],
                    current=self._taste_search_current(state, r),
                    ranking=r["ranking"],
                )
                for r in searches[offset : offset + limit]
            ],
            counts={k: len(state[k]) for k in ("issues", "mechanisms", "searches", "feedback")},
            rubric=SCORE_RUBRIC,
        )

    def taste_context(self, *, max_bytes=2400):
        """Small active-only view; a failure is recorded and falls back to baseline."""
        try:
            if self.taste_config().mode != "active":
                return None
            with self.lock():
                state = self._taste_load()
                rows = sorted(
                    state["issues"].values(),
                    key=lambda r: (r["status"] == "resolved", r["priority"], r["issue_id"]),
                )
                body = dict(
                    revision=state["revision"],
                    authority="Decision support, not scientific acceptance",
                    retrieval="lab.taste('state'); lab.taste('get', payload={'kind':...,'id':...})",
                    issues=[
                        {
                            k: r[k]
                            for k in (
                                "issue_id",
                                "priority",
                                "status",
                                "question",
                                "evidence_gap",
                                "dependencies",
                            )
                        }
                        for r in rows[:6]
                    ],
                    ready=[r["issue_id"] for r in ready_issues(state["issues"])][:6],
                    searches=[
                        dict(
                            search_id=r["search_id"],
                            target=r["target"],
                            recommended=r["recommended"],
                            selected=r["selected"],
                            current=self._taste_search_current(state, r),
                            ranking=r["ranking"],
                            budget_seconds_available=r["budget_seconds_available"],
                        )
                        for r in sorted(
                            state["searches"].values(), key=lambda r: r["created_at"], reverse=True
                        )[:2]
                    ],
                    omitted_issues=max(0, len(rows) - 6),
                    omitted_searches=max(0, len(state["searches"]) - 2),
                )
                for row in body["issues"]:
                    for field in ("question", "evidence_gap"):
                        row[field] = row[field][: 120 if max_bytes < 1000 else 300]
                    row["dependencies"] = row["dependencies"][:4]
                # Keep the highest-priority issue before optional candidate history.
                while len(json.dumps(body, ensure_ascii=False).encode()) > max_bytes:
                    if body["searches"]:
                        body["searches"].pop()
                        body["omitted_searches"] += 1
                    elif body["issues"]:
                        body["issues"].pop()
                        body["omitted_issues"] += 1
                    elif body["ready"]:
                        body["ready"].pop()
                    else:
                        break
                return body
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.taste_error("context", error)
            return None

    def taste_signature(self):
        try:
            if self.taste_config().mode == "active":
                from .research_service import fingerprint

                return fingerprint(self._taste_load())
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.taste_error("signature", error)
        return None

    def taste_execution_context(self, record):
        """Called under the run admission lock; metadata never blocks baseline execution."""
        try:
            if self.taste_config().mode != "active":
                return None
            state = self._taste_load()
            selected = sorted(
                (r for r in state["searches"].values() if r["selected"]),
                key=lambda r: r["created_at"],
                reverse=True,
            )
            linked = next((r for r in selected if r["plan"] == record.get("plan")), None)
            if linked is None:
                return None
            current = self._taste_search_current(state, linked)
            candidate = next(
                c for c in linked["candidates"] if c["candidate_id"] == linked["selected"]
            )
            if candidate["execution"] is None and linked["bindings"][linked["selected"]] is None:
                linked["bindings"][linked["selected"]] = record["binding"]
                linked["admitted_execution"] = dict(
                    stage=record.get("stage", "evidence"), method=record.get("method")
                )
                self._taste_save(state)
            matched = record["binding"] == linked["bindings"][linked["selected"]]
            return dict(
                search=linked["search_id"],
                recommended=linked["recommended"],
                selected=linked["selected"],
                current_at_admission=current,
                matches_selected_command=matched,
                adopted=current and matched and linked["selected"] == linked["recommended"],
                deviation_reason=None
                if current and matched
                else "Stale recommendation or changed command; worker explanation pending",
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.taste_error("run_context", error)
            return None

    def taste_checkpoint(self):
        """Host hook; no extra Worker/Director launch and no shadow side effects."""
        try:
            config = self.taste_config()
            legacy = self.taste("sync") if config.mode == "active" else None
            if "active" in config.extensions.values():
                from .scientific_state import checkpoint

                checkpoint(self)
            return legacy
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
            self.taste_error("checkpoint", error)
        return None
