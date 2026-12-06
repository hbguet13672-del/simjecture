"""Evidence-based scientific progress, strategy and incremental research context."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
import time
from collections import Counter, defaultdict
from typing import Annotated, Literal

from pydantic import Field, create_model, model_validator

from .scientific_allocation import CycleBudget, allocation_projection, planning_targets
from .scientific_contracts import Identifier, TasteModel, Text

# Progress


def key(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


class Empty(TasteModel):
    pass


Duration = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
RouteKind = Literal["deepen", "change_method", "reframe", "explore"]


class Scenario(TasteModel):
    outcome: Text
    probability: Unit
    resolves: list[Identifier] = Field(max_length=32)
    probability_lower: Unit | None = None
    probability_upper: Unit | None = None
    progress: dict[Identifier, Unit] = Field(
        default_factory=dict,
        max_length=32,
        description="Conditional fraction of remaining decision loss removed for exact local "
        "planning issue IDs. A forecast utility, never a posterior or scientific acceptance.",
    )

    @model_validator(mode="after")
    def unique_issues(self):
        if len(set(self.resolves)) != len(self.resolves):
            raise ValueError("Duplicate resolved issue in one outcome")
        lo = self.probability if self.probability_lower is None else self.probability_lower
        hi = self.probability if self.probability_upper is None else self.probability_upper
        if not lo <= self.probability <= hi:
            raise ValueError("Forecast probability must lie within its uncertainty interval")
        return self


class Route(TasteModel):
    strategy: RouteKind
    operation: Text
    rationale: Text
    seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    switch_seconds: Duration
    scenarios: list[Scenario] = Field(min_length=1, max_length=16)
    direction: Identifier | None = None
    cycle_budget: CycleBudget | None = None
    no_gain_reason: Text | None = None

    @model_validator(mode="after")
    def distribution(self):
        if abs(sum(s.probability for s in self.scenarios) - 1) > 1e-9:
            raise ValueError("Outcome probabilities must sum to one")
        if len({s.outcome.casefold() for s in self.scenarios}) != len(self.scenarios):
            raise ValueError("Duplicated outcome in route distribution")
        if (
            sum(
                s.probability if s.probability_lower is None else s.probability_lower
                for s in self.scenarios
            )
            > 1 + 1e-9
            or sum(
                s.probability if s.probability_upper is None else s.probability_upper
                for s in self.scenarios
            )
            < 1 - 1e-9
        ):
            raise ValueError("Probability intervals must contain a normalized distribution")
        return self


class Comparison(TasteModel):
    routes: list[Route] = Field(min_length=4, max_length=4)
    risk_aversion: Unit = 0.25

    @model_validator(mode="after")
    def four_distinct(self):
        if len({r.strategy for r in self.routes}) != 4:
            raise ValueError("Compare deepen, change_method, reframe and explore together")
        if len({" ".join(r.operation.casefold().split()) for r in self.routes}) != 4:
            raise ValueError("Provide four distinct operations")
        return self


def _taste(service):
    # Legacy shadow logs must never enter active decision or worker context.
    if hasattr(service, "lane") or service.taste_config().mode == "active":
        return service._taste_load()
    return {}


def _index(service, kind):
    return {r["id"]: r for r in service._all(kind)}


def _reviewed(service, reviews, receipts):
    approved = {}
    latest = {}
    errors = {}
    held = set(service.global_evidence_holds())
    for review in sorted(reviews.values(), key=lambda r: (r.get("resolved_at", 0), r["id"])):
        if review.get("status") != "resolved":
            continue
        claim = review["claim"]
        latest[claim] = review
        verdict = review.get("verdict", {})
        refs = review.get("experiments", [])
        if (
            verdict.get("decision") != "approved"
            or review.get("superseded_by")
            or held.intersection(refs)
            or verdict.get("disposition") not in {"supported", "falsified"}
            or verdict.get("claim_id") != claim
            or not refs
            or not review.get("packet_sha256")
        ):
            continue
        try:
            if any(e not in receipts for e in refs):
                raise ValueError("Missing experiment receipt")
            from .research_service import fingerprint

            packet = service.packet(service.review_body(review))
            if fingerprint(packet) != review["packet_sha256"]:
                raise ValueError(
                    "Current evidence packet differs from the independently reviewed packet"
                )
        except (OSError, ValueError, KeyError) as error:
            errors[review["id"]] = str(error)
            continue
        approved[review["id"]] = review
    # A later independent revision suspends the currently verified fact until superseded.
    current = {
        i: r
        for i, r in approved.items()
        if latest[r["claim"]]["id"] in approved
        and latest[r["claim"]]["verdict"]["disposition"] == r["verdict"]["disposition"]
    }
    return current, latest, errors


def _frontier(taste, approvals):
    facts = {}
    for review in approvals.values():
        claim, disposition = review["claim"], review["verdict"]["disposition"]
        fact_id = f"claim/{claim}/{disposition}"
        row = facts.setdefault(
            fact_id,
            dict(
                kind="counterexample" if disposition == "falsified" else "supported_claim",
                claim=claim,
                reviews=[],
                experiments=[],
                first_at=review["resolved_at"],
            ),
        )
        row["reviews"].append(review["id"])
        row["experiments"] = sorted(set(row["experiments"]) | set(review["experiments"]))
        row["first_at"] = min(row["first_at"], review["resolved_at"])
    for table, prefix in (("issues", "resolved_issue"), ("mechanisms", "excluded_mechanism")):
        for name, row in taste.get(table, {}).items():
            if row["status"] != ("resolved" if table == "issues" else "excluded"):
                continue
            refs = row.get("evidence_refs", [])
            good = [
                approvals[r]
                for r in row["review_refs"]
                if r in approvals
                and approvals[r]["claim"] == row["claim_id"]
                and set(refs) <= set(approvals[r]["experiments"])
                and (table == "issues" or approvals[r]["verdict"]["disposition"] == "falsified")
            ]
            if good and refs:
                facts[f"{prefix}/{name}"] = dict(
                    kind=prefix,
                    claim=row["claim_id"],
                    reviews=sorted(r["id"] for r in good),
                    experiments=sorted(refs),
                    first_at=min(r["resolved_at"] for r in good),
                )
    return facts


def _project_cells(observations, splits, receipt, target, cells, predictions, *, qualified):
    eid = receipt["id"]
    stage = receipt.get("stage", "evidence")
    then = receipt.get("finished_at") or receipt["created_at"]
    for metric, cell in cells.items():
        if cell["status"] != "available":
            continue
        obs_id = key([eid, cell["output"], cell["path"]])
        observations.setdefault(
            obs_id,
            dict(
                experiment=eid,
                metric=metric,
                value=cell["value"],
                artifact=cell["sha256"],
                output=cell["output"],
                path=cell["path"],
                stage=stage,
                first_at=then,
                qualification="evidence" if qualified else "diagnostic",
            ),
        )
    if not qualified:
        return
    groups = defaultdict(dict)
    for pred in predictions:
        metric, lower, upper = pred["metric"], pred["lower"], pred["upper"]
        cell = cells.get(metric, {})
        value = cell.get("value")
        if (
            cell.get("status") != "available"
            or not _number(value)
            or lower is None
            and upper is None
        ):
            continue
        fits = (lower is None or lower <= value) and (upper is None or value <= upper)
        groups[metric, pred["observable"], pred["conditions"]][pred["mechanism"]] = fits
    for (metric, observable, condition), rivals in groups.items():
        for a, b in itertools.combinations(sorted(rivals.items()), 2):
            if a[1] == b[1]:
                continue
            identity = key([target, a, b, metric, observable, condition])
            row = splits.setdefault(
                identity,
                dict(
                    target=target,
                    rivals=[a[0], b[0]],
                    matches=a[0] if a[1] else b[0],
                    metric=metric,
                    observable=observable,
                    condition=condition,
                    experiments=[],
                    first_at=then,
                ),
            )
            if eid not in row["experiments"]:
                row["experiments"].append(eid)
            row["first_at"] = min(row["first_at"], then)


def _predictions(service, taste, receipts):
    """Project the same bound measurements used by the exploration tree and reports."""
    from .research_service import fingerprint

    observations, splits, errors = {}, {}, {}
    validated = set()
    plans = (
        service.direction_plans() if service.manifest.get("completion_policy") == "explore" else {}
    )
    for fid, feedback in taste.get("feedback", {}).items():
        eid = feedback["experiment"]
        if not feedback.get("scientific_evidence_eligible") or not feedback.get("matched_plan"):
            continue
        search = taste.get("searches", {}).get(feedback["search"])
        if not search or eid not in receipts or not feedback.get("metrics"):
            continue
        if feedback["receipt_sha256"] != fingerprint(receipts[eid]):
            errors[fid] = "Receipt changed since feedback binding"
            continue
        try:
            if eid not in validated:
                service._taste_evidence([eid], qualified=True, claim="root")
                validated.add(eid)
            cells = service.compare([eid], feedback["metrics"])["rows"][0]["metrics"]
            node = plans.get(receipts[eid].get("plan"))
            preds = [item["prediction"] for item in feedback["outcomes"]]
            if node:
                preregistered = service.experiment_measurements(receipts[eid], node, {})
                preds = [
                    p
                    for p in preds
                    if p["metric"] in preregistered
                    and preregistered[p["metric"]] == feedback["metrics"].get(p["metric"])
                ]
            _project_cells(
                observations, splits, receipts[eid], search["target"], cells, preds, qualified=True
            )
        except (OSError, ValueError, KeyError) as error:
            errors[fid] = str(error)

    searches = {s["plan"]: s for s in taste.get("searches", {}).values() if s.get("plan")}
    if not plans and not searches:
        return observations, splits, errors
    annotations = service.measurement_annotations()
    for eid, receipt in receipts.items():
        node = plans.get(receipt.get("plan"))
        search = searches.get(receipt.get("plan"))
        if not (node or search) or receipt["status"] != "succeeded" or not receipt.get("artifacts"):
            continue
        if node and receipt["created_at"] < node["selected_at"]:
            continue
        diagnostic = receipt.get("stage") == "exploration"
        if node and not diagnostic and (receipt.get("commitment") or "root") != node["claim_id"]:
            continue
        try:
            if not diagnostic and eid not in validated:
                service._taste_evidence([eid], qualified=True, claim="root")
            metrics = service.experiment_measurements(receipt, node, annotations.get(eid, {}))
            cells = service.measurement_cells(eid, metrics)
            target = search["target"] if search else node.get("issue_id") or node["id"]
            predictions = (node or {}).get("predictions", [])
            # For a shared taste plan, check the original command and stage before using
            # its prospective predictions. Diagnostics and implementation deviations
            # cannot split it.
            if search:
                candidate = next(
                    c for c in search["candidates"] if c["candidate_id"] == search["selected"]
                )
                if (
                    receipt["binding"] == search["bindings"][search["selected"]]
                    and receipt.get("stage", "evidence")
                    == (candidate["execution"] or search.get("admitted_execution", {})).get(
                        "stage", "evidence"
                    )
                    and receipt.get("method")
                    == (candidate["execution"] or search.get("admitted_execution", {})).get(
                        "method"
                    )
                ):
                    predictions = candidate["predictions"]
                else:
                    predictions = []
            # A field first chosen by inspecting the finished output is recoverable as
            # an observation, but cannot retrospectively bind a forecast to this value.
            preregistered = service.experiment_measurements(receipt, node, {})
            predictions = [p for p in predictions if p["metric"] in preregistered]
            _project_cells(
                observations, splits, receipt, target, cells, predictions, qualified=not diagnostic
            )
            if not metrics and not diagnostic and node and not node.get("metrics"):
                # Historical observations may predate metric registration. Preserve the
                # authenticated files without inferring a number, prediction or claim.
                observations[key([eid, "recorded_artifacts"])] = dict(
                    kind="recorded_artifacts",
                    experiment=eid,
                    direction=node["id"],
                    qualification="evidence",
                    stage=receipt.get("stage", "evidence"),
                    artifacts={name: meta["sha256"] for name, meta in receipt["artifacts"].items()},
                    first_at=receipt.get("finished_at") or receipt["created_at"],
                )
        except (OSError, ValueError, KeyError) as error:
            errors[eid] = str(error)
    return observations, splits, errors


def _union_seconds(intervals):
    end, total = -math.inf, 0.0
    for left, right in sorted(intervals):
        total += max(0, right - max(left, end))
        end = max(right, end)
    return total


def _worker_intervals(service, origin):
    """Completed, host-recorded work only. Unmatched starts and retries carry no duration."""
    from pathlib import Path

    intervals = []
    for task in service._all("helper_tasks"):
        start, finish = task.get("started_at"), task.get("finished_at")
        if _number(start) and _number(finish) and finish > max(start, origin):
            intervals.append((max(start, origin), finish))
    if not getattr(service, "root", None):
        return intervals
    root = Path(service.root)
    directory = root / "supervisor"
    launch = root / "study-launch.json"
    if launch.is_file() and not launch.is_symlink():
        info = json.loads(launch.read_text(encoding="utf-8"))
        directory = Path(info.get("state_dir") or directory)
    # An imported study can name another machine's control directory.
    # Never use foreign supervisor events when comparing local resource usage.
    events = directory / "events.jsonl"
    if (
        not events.resolve().is_relative_to(root.resolve())
        or not events.is_file()
        or events.is_symlink()
    ):
        return intervals
    start = None
    with events.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            stamp = event.get("time")
            if not _number(stamp):
                continue
            if event.get("kind") == "worker_started":
                start = stamp if Path(event.get("directory", "")).name.startswith("turn-") else None
            elif event.get("kind") == "worker_exit_checkpoint":
                if (
                    start is not None
                    and event.get("returncode") in (0, 124)
                    and stamp > max(start, origin)
                ):
                    intervals.append((max(start, origin), stamp))
                start = None
    return intervals


def _epoch(service, taste, frontier, splits, reviews, receipts, previous, signature):
    from .research_finalization import execution_deadline

    manifest = service.manifest
    cutoff = execution_deadline(manifest)
    start = manifest["created_at"]
    origin = max([start] + [r["first_at"] for r in (*frontier.values(), *splits.values())])
    # Late supersession/withdrawal also starts a new epoch; retries must not move it again.
    if previous and (
        set(previous["verified"]) - set(frontier) or set(previous["splits"]) - set(splits)
    ):
        origin = max(origin, time.time())
    elif previous:
        origin = max(origin, previous["epoch_start"])
    intervals = []
    terminal = Counter()
    censored = []
    submitted = {
        e for r in reviews.values() if r.get("status") == "queued" for e in r.get("experiments", [])
    }
    reviewed = {
        e
        for r in reviews.values()
        if r.get("status") == "resolved"
        for e in r.get("experiments", [])
    }
    for eid, receipt in receipts.items():
        state = receipt["status"]
        if state in {"queued", "running"}:
            continue
        terminal[state] += 1
        started = receipt.get("started_at")
        seconds = (receipt.get("execution") or {}).get("wall_seconds")
        finished = receipt.get("finished_at")
        if not _number(finished) and _number(started) and _number(seconds):
            finished = started + seconds
        if not _number(started) and _number(finished) and _number(seconds):
            started = finished - seconds
        if not _number(started) or not _number(finished):
            censored.append(eid)
            continue
        if eid not in submitted - reviewed and finished > max(start, started):
            intervals.append((max(started, start), finished))
    workers = _worker_intervals(service, start)
    measured = [*intervals, *workers]
    prior_exposure = _union_seconds([(a, min(b, origin)) for a, b in measured if a < origin])

    def after_epoch(rows):
        return [(max(a, origin), b) for a, b in rows if b > origin]

    time_used = _union_seconds(after_epoch(measured))
    # Compare with one affordable distinct unselected route, or 15% of the contracted window.
    whole_window = max(1.0, cutoff - start)
    prices = [
        c["estimated_seconds"]
        for s in taste.get("searches", {}).values()
        for c in s["candidates"]
        if c["candidate_id"] != s.get("selected")
        and _number(c.get("estimated_seconds"))
        and c["estimated_seconds"] > 0
        and any(
            r.get("candidate") == c["candidate_id"] and r.get("eligible") is True
            for r in s.get("ranking", [])
        )
    ]
    opportunity = min([whole_window * 0.15] + prices)
    open_issues = {
        i: r["priority"]
        for i, r in taste.get("issues", {}).items()
        if "resolved_issue/" + i not in frontier
    }
    if not open_issues and not any(f.startswith("claim/root/") for f in frontier):
        open_issues["root"] = "P0"
    # Discount older evidence to at most four equivalent change epochs as scientific
    # regimes can shift. An epoch that adds several facts from one review counts once.
    epochs = {
        r["first_at"] for r in (*frontier.values(), *splits.values()) if r["first_at"] <= origin
    }
    discount = min(1.0, 4.0 / max(1, len(epochs)))
    shape = 1.0 + discount * len(epochs)
    rate = opportunity + discount * prior_exposure + time_used
    probability = -math.expm1(-shape * math.log1p(opportunity / rate))
    is_plateau = bool(open_issues and time_used >= opportunity and probability <= 0.5)
    return dict(
        terminal_receipts=dict(terminal),
        terminal_experiment_seconds=_union_seconds(after_epoch(intervals)),
        completed_worker_seconds=_union_seconds(after_epoch(workers)),
        gain_probability_next_opportunity=probability,
        recent_change_epochs=len(epochs),
        missing_timing=censored,
        open_issues=open_issues,
        epoch_start=origin,
        execution_seconds_without_new_frontier=time_used,
        alternative_seconds=opportunity,
        queued_review_experiments=sorted(submitted - reviewed),
        director_review_key=key([signature, origin]) if is_plateau else None,
    )


def _planning_context(service):
    if not getattr(service, "root", None) or not service.manifest.get("free_exploration"):
        return {}, {}
    from .scientific_state import Journal

    lane = getattr(service, "lane", "active")
    agenda = Journal(service, lane).snapshot("autonomous_exploration")[1]
    if not agenda:
        return {}, {}
    if lane == "active":
        from .scientific_exploration import _refresh

        # Revalidate receipts before using a past planning exit; do not persist or
        # rewrite historical studies merely by reading their planning projection.
        _refresh(service, agenda)
    allocation = allocation_projection(service, agenda)
    latest = {}
    for result in allocation.values():
        direction = agenda["directions"][result["direction"]]
        if not result["action"] and not direction.get("allocation_reactivation"):
            continue
        family = result["family"]
        if family not in latest or result["at"] > latest[family]["at"]:
            latest[family] = result
    catalog = planning_targets(agenda)
    for issue in catalog.values():
        result = latest.get(issue.get("allocation_family"), {})
        issue["remaining_loss_fraction"] = (
            0.0 if result.get("action") in {"complete", "deprioritize"} else 1.0
        )
        issue["allocation_exit"] = result.get("action")
    return catalog, allocation


def _knowledge_state(service, store):
    taste = _taste(service)
    reviews, receipts = _index(service, "reviews"), _index(service, "experiments")
    approvals, latest, errors = _reviewed(service, reviews, receipts)
    verified = _frontier(taste, approvals)
    observations, splits, problems = _predictions(service, taste, receipts)
    errors.update(problems)
    from .scientific_contracts import contribution_projection

    scoped, provisional, invalid = contribution_projection(service, store)
    errors.update(invalid)
    # Scoped inferences keep their own authority; they do not approve the root.
    identities = sorted({r["semantic_identity"] for r in scoped.values()})
    signature = (
        key([sorted(verified), sorted(splits), identities])
        if identities
        else key([sorted(verified), sorted(splits)])
    )
    planning, allocation = _planning_context(service)
    if planning or allocation:
        signature = key([signature, planning, allocation])
    previous = store.get("cognitive_state")
    first_seen = (
        store.setdefault("scoped_first_seen", {}) if scoped else store.get("scoped_first_seen", {})
    )
    scoped_frontier = {}
    for result in scoped.values():
        semantic = result["semantic_identity"]
        first_seen[semantic] = min(
            first_seen.get(semantic, float("inf")), result["authority"]["at"]
        )
        scoped_frontier["knowledge/" + semantic] = dict(result, first_at=first_seen[semantic])
    if previous and set(previous.get("scoped_knowledge", {})) - set(scoped):
        previous = dict(previous, epoch_start=max(previous["epoch_start"], time.time()))
    epoch = _epoch(
        service,
        taste,
        {**verified, **scoped_frontier},
        splits,
        reviews,
        receipts,
        previous,
        signature,
    )
    previous_facts = set(previous["verified"]) if previous else set()
    previous_splits = set(previous["splits"]) if previous else set()
    delta = dict(
        added=sorted(set(verified) - previous_facts),
        withdrawn=sorted(previous_facts - set(verified)),
        new_prediction_splits=sorted(set(splits) - previous_splits),
        withdrawn_splits=sorted(previous_splits - set(splits)),
    )
    if any(delta.values()):
        store.setdefault("cognitive_history", []).append(dict(signature=signature, **delta))
    conflicts = any(
        r.get("verdict", {}).get("decision") == "needs_revision" for r in latest.values()
    )
    if epoch["director_review_key"]:
        phase = "stagnation"
    elif conflicts or any(r["kind"] == "counterexample" for r in verified.values()):
        phase = "counterexample_repair"
    elif observations or any(r["status"] == "queued" for r in reviews.values()):
        phase = "hypothesis_validation"
    else:
        phase = "mechanism_exploration"
    state = dict(
        verified=verified,
        scoped_knowledge=scoped,
        provisional_knowledge=provisional,
        splits=splits,
        observations=observations,
        review_errors=errors,
        signature=signature,
        stage=phase,
        planning_issue_catalog=planning,
        allocation=allocation,
        **epoch,
    )
    store["cognitive_state"] = state
    return state


def strategy_issue_ids(state):
    known = (
        set(state["open_issues"])
        | set(state.get("planning_issue_catalog", {}))
        | {
            k.removeprefix("resolved_issue/")
            for k in state["verified"]
            if k.startswith("resolved_issue/")
        }
    )
    if any(k.startswith("claim/root/") for k in state["verified"]):
        known.add("root")
    return known


def comparison_model(state):
    """Expose exact issue identities to the model and reject bad references before caching."""
    issues = sorted(strategy_issue_ids(state))
    issue = Literal[tuple(issues)] if issues else Identifier
    scenario = create_model(
        "RegisteredScenario",
        __base__=Scenario,
        resolves=(list[issue], Field(max_length=32 if issues else 0)),
        progress=(dict[issue, Unit], Field(default_factory=dict, max_length=32)),
    )
    route = create_model(
        "RegisteredRoute",
        __base__=Route,
        scenarios=(list[scenario], Field(min_length=1, max_length=16)),
        **({"cycle_budget": (CycleBudget, ...)} if state.get("planning_issue_catalog") else {}),
    )
    return create_model(
        "RegisteredComparison",
        __base__=Comparison,
        routes=(list[route], Field(min_length=4, max_length=4)),
    )


def _scenario_gain(state, unresolved, scenario):
    """Expected decision-loss reduction with no duplicate credit for parent/child goals."""
    fractions = dict(scenario.progress)
    for issue in scenario.resolves:
        fractions[issue] = 1.0
    catalog = state.get("planning_issue_catalog", {})
    root_fraction = max((fractions.get(k, 0) for k in ("root", "scientific_goal")), default=0)
    root_value = max((unresolved.get(k, 0) for k in ("root", "scientific_goal")), default=0)
    local_value = root_value or sum(unresolved.values()) or (4.0 if catalog else 0.0)
    local = 0.0
    by_source = {row["source_id"]: row for row in catalog.values()}
    for leaf in catalog.values():
        if not leaf["leaf"]:
            continue
        fraction = fractions.get(leaf["id"], 0)
        parent = leaf["parent"]
        while parent in by_source:
            row = by_source[parent]
            fraction = max(fraction, fractions.get(row["id"], 0))
            parent = row["parent"]
        local += leaf["weight"] * leaf.get("remaining_loss_fraction", 1.0) * fraction * local_value
    whole = root_value * root_fraction
    other = sum(
        value * fractions.get(issue, 0)
        for issue, value in unresolved.items()
        if issue not in {"root", "scientific_goal"}
    )
    return max(whole, min(root_value, local + other)) if root_value else local + other


def _compare(service, state, spec):
    from .research_finalization import execution_deadline

    remaining = max(0, execution_deadline(service.manifest) - time.time())
    known = strategy_issue_ids(state)
    pairs = defaultdict(set)
    for split in state["splits"].values():
        pairs[split["target"]].add(tuple(sorted(split["rivals"])))
    taste = _taste(service)
    unresolved = {}
    for issue, priority in state["open_issues"].items():
        count = sum(m["target"] == issue for m in taste.get("mechanisms", {}).values())
        possible_pairs = count * (count - 1) // 2
        # A provisional split can at most halve an issue's remaining priority before adjudication.
        fraction = min(1, len(pairs[issue]) / possible_pairs) if possible_pairs else 0
        unresolved[issue] = {"P0": 4.0, "P1": 2.0, "P2": 1.0}[priority] * (1 - 0.5 * fraction)
    # Root value / wall time assumes the entire goal is attainable before the
    # deadline. Price time against actual feasible alternatives in the same units.
    root_budget_price = sum(unresolved.values()) / max(1, remaining)
    price = 0.0
    rows = []
    for route in spec.routes:
        t = max(route.seconds, route.cycle_budget.total if route.cycle_budget else 0)
        t += route.switch_seconds
        mapped = any(s.resolves or s.progress for s in route.scenarios)
        gain_known = mapped or route.no_gain_reason is not None
        distribution = []
        for scenario in route.scenarios:
            if (set(scenario.resolves) | scenario.progress.keys()) - known:
                raise ValueError("Strategy outcome references an unknown issue")
            u = _scenario_gain(state, unresolved, scenario)
            distribution.append((scenario.probability, u))
        mean = sum(p * u for p, u in distribution)
        bounds = [
            (
                s.probability if s.probability_lower is None else s.probability_lower,
                s.probability if s.probability_upper is None else s.probability_upper,
            )
            for s in route.scenarios
        ]

        def extreme(reverse=False, bounds=bounds, distribution=distribution):
            # Exact linear-program optimum over the bounded probability simplex.
            probabilities = [lo for lo, hi in bounds]
            left = max(0.0, 1.0 - sum(probabilities))
            for i in sorted(
                range(len(distribution)), key=lambda i: distribution[i][1], reverse=reverse
            ):
                extra = min(left, bounds[i][1] - probabilities[i])
                probabilities[i] += extra
                left -= extra
            return sum(p * distribution[i][1] for i, p in enumerate(probabilities))

        lower_mean, upper_mean = extreme(), extreme(True)
        downside = sum(p * max(mean - u, 0) for p, u in distribution)
        net = mean - price * t
        adjusted = net - spec.risk_aversion * downside
        if all(lo == hi for lo, hi in bounds):
            utility_bounds = [adjusted, adjusted]
        else:
            low, high = min(u for _, u in distribution), max(u for _, u in distribution)
            # The chord bound for E[(E[U]-U)+] is (mu-low)*(high-mu)/(high-low).
            # Maximize this over the feasible mean interval; a point forecast's
            # downside is not a bound for all other allowed probabilities.
            middle = min(upper_mean, max(lower_mean, (low + high) / 2))
            downside_bound = (middle - low) * (high - middle) / (high - low) if high > low else 0
            utility_bounds = [
                lower_mean - price * t - spec.risk_aversion * downside_bound,
                upper_mean - price * t,
            ]
        allocation = state.get("allocation", {}).get(route.direction, {})
        stopped = allocation.get("action") in {"complete", "deprioritize", "pursue", "inconclusive"}
        rows.append(
            dict(
                strategy=route.strategy,
                operation=route.operation,
                direction=route.direction,
                eligible=t <= remaining and not stopped,
                seconds=t,
                expected_gain=mean if gain_known else None,
                expected_gain_range=[lower_mean, upper_mean]
                if gain_known
                else [0.0, sum(unresolved.values())],
                gain_status="conditional_decision_utility" if gain_known else "unknown",
                reason="scoped_cycle_exit"
                if stopped
                else "complete_cycle_exceeds_budget"
                if t > remaining
                else "needs_local_forecasts_or_explicit_no_gain_reason"
                if not gain_known
                else None,
                cost_status="complete_cycle" if route.cycle_budget else "legacy_total_forecast",
                cycle_budget=route.cycle_budget.model_dump() if route.cycle_budget else None,
                downside=downside,
                risk_adjusted_gain=adjusted if gain_known else None,
                gain_rate=adjusted / t if gain_known else None,
                gain_rate_range=[v / t for v in utility_bounds]
                if gain_known else [0.0, sum(unresolved.values()) / t],
                net=net if gain_known else None,
                risk_adjusted=adjusted if gain_known else None,
                utility_range=utility_bounds
                if gain_known
                else [-price * t, sum(unresolved.values()) - price * t],
                probability_authority=(
                    "Elicited forecast intervals; not calibrated posterior probabilities"
                ),
                basis=route.rationale,
            )
        )
    ranked = sorted(
        (r for r in rows if r["eligible"] and r["expected_gain"] is not None),
        key=lambda r: (-r["gain_rate"], -r["risk_adjusted_gain"], r["seconds"]),
    )
    price = max(0.0, ranked[1]["gain_rate"]) if len(ranked) > 1 else 0.0
    for row in rows:
        cost = price * row["seconds"]
        row["opportunity_cost"] = cost
        if row["expected_gain"] is not None:
            row["net"] -= cost
            row["risk_adjusted"] -= cost
        row["utility_range"] = [value - cost for value in row["utility_range"]]
    preferred = ranked[0] if ranked else None
    robust = bool(
        preferred
        and preferred["gain_rate_range"][0] > 0
        and all(
            preferred["gain_rate_range"][0] > r["gain_rate_range"][1]
            for r in rows
            if r["eligible"] and r is not preferred
        )
    )
    needs_refinement = any(r["expected_gain"] is None for r in rows)
    return dict(
        status="needs_local_value_forecasts" if needs_refinement else "compared",
        routes=rows,
        preferred=preferred["strategy"]
        if preferred and preferred["risk_adjusted_gain"] > 0 else None,
        robust_preference=robust,
        remaining_seconds=remaining,
        opportunity_price=price,
        opportunity_price_basis="runner_up_feasible_forecast_gain_per_second",
        root_budget_price=root_budget_price,
        preference_basis="positive_risk_adjusted_gain_per_complete_cycle_second",
        residual_issue_values=unresolved,
        planning_issue_catalog=state.get("planning_issue_catalog", {}),
        allocation=state.get("allocation", {}),
        frontier_signature=state["signature"],
        authority="conditional advisory forecast for Director; never execution or acceptance",
    )


def _recent_observations(state):
    """Bound the Director/Worker context while retaining the identity of the actual measurement."""
    latest = sorted(
        state["observations"].values(),
        key=lambda row: (
            row.get("first_at", 0),
            row["experiment"],
            row.get("metric", ""),
        ),
        reverse=True,
    )
    fields = ("experiment", "metric", "value", "qualification", "direction", "kind")
    return [{key: row[key] for key in fields if key in row} for row in latest[:8]]


def cognition_checkpoint(service, store, modules):
    state = _knowledge_state(service, store)
    packet = {
        "stage": state["stage"],
        "director_review_key": None,
        "planning_issue_catalog": state.get("planning_issue_catalog", {}),
        "allocation": state.get("allocation", {}),
    }
    if "progress" in modules:
        packet["progress"] = dict(
            verified=state["verified"],
            provisional_splits=state["splits"],
            observations=_recent_observations(state),
            observation_count=len(state["observations"]),
            scoped_knowledge=state["scoped_knowledge"],
            provisional_knowledge=state["provisional_knowledge"],
            engineering_receipts=state["terminal_receipts"],
            errors=state["review_errors"],
        )
    if "stagnation" in modules:
        packet.update(
            {
                k: state[k]
                for k in (
                    "director_review_key",
                    "open_issues",
                    "execution_seconds_without_new_frontier",
                    "alternative_seconds",
                    "gain_probability_next_opportunity",
                    "queued_review_experiments",
                    "missing_timing",
                )
            }
        )
        packet["plateau_basis"] = (
            "Evidence frontier and opportunity exposure; the gain probability is an "
            "uncalibrated model-based heuristic"
        )
    if "strategy" in modules and "strategy_forecast" in store:
        packet["strategy"] = _compare(
            service, state, Comparison.model_validate(store["strategy_forecast"])
        )
    return packet


def helper_context(service, store, modules):

    return isolated_context(service, store)


def context_projection(service, store, modules, *, audience="worker", max_bytes=12000):

    if not {"context", "visibility", "isolation"}.intersection(modules):
        return {}
    return project(service, store, modules, audience=audience, max_bytes=max_bytes)


def director_frontier(service, store, modules):
    """Read a compact advisory packet from the committed state without a new checkpoint."""
    state = store.get("cognitive_state")
    if not state or not {"progress", "strategy", "stagnation"}.intersection(modules):
        return {}
    summary = {
        "stage": state["stage"],
        "frontier_signature": state["signature"],
        "planning_issue_catalog": state.get("planning_issue_catalog", {}),
        "allocation": state.get("allocation", {}),
    }
    if "progress" in modules:
        summary.update(
            verified_count=len(state["verified"]),
            scoped_knowledge_count=len(state.get("scoped_knowledge", {})),
            provisional_knowledge_count=len(state.get("provisional_knowledge", {})),
            verified_ids=sorted(state["verified"])[:8],
            prediction_splits=len(state["splits"]),
            observation_count=len(state["observations"]),
            observations=_recent_observations(state),
            receipt_totals=state["terminal_receipts"],
            revalidation_errors=len(state["review_errors"]),
        )
    if {"stagnation", "strategy"}.intersection(modules):
        summary["open_issues"] = sorted(state["open_issues"].items(), key=lambda i: (i[1], i[0]))[
            :10
        ]
    if "stagnation" in modules:
        summary.update(
            director_review_key=state["director_review_key"],
            observed_plateau_seconds=state["execution_seconds_without_new_frontier"],
            completed_worker_seconds=state["completed_worker_seconds"],
            terminal_experiment_seconds=state["terminal_experiment_seconds"],
            alternative_seconds=state["alternative_seconds"],
            gain_probability_next_opportunity=state["gain_probability_next_opportunity"],
            awaiting_review=len(state["queued_review_experiments"]),
        )
    if "strategy" in modules and "strategy_forecast" in store:
        compared = _compare(service, state, Comparison.model_validate(store["strategy_forecast"]))
        summary["strategy"] = {
            "status": compared["status"],
            "preferred": compared["preferred"],
            "robust_preference": compared["robust_preference"],
            "opportunity_price": compared["opportunity_price"],
            "opportunity_price_basis": compared["opportunity_price_basis"],
            "preference_basis": compared["preference_basis"],
            "routes": [
                {
                    k: row[k]
                    for k in ("strategy", "eligible", "expected_gain", "utility_range", "seconds",
                              "risk_adjusted_gain", "gain_rate", "opportunity_cost")
                }
                for row in compared["routes"]
            ],
        }
    return summary


def cognition_schema(module):

    models = CONTEXT_MODELS.get(module, {"status": Empty})
    if module == "strategy":
        models = dict(compare=Comparison, status=Empty)
    return {action: model.model_json_schema() for action, model in models.items()}


def cognition_command(module, action, payload, store, *, service=None):

    if module in CONTEXT_MODELS:
        return context_command(module, action, payload, store, service)
    if module not in {"progress", "stagnation", "strategy"} or action not in cognition_schema(
        module
    ):
        raise ValueError("Unknown scientific cognition command")
    if service is None:
        raise ValueError("Verified study service required")
    state = _knowledge_state(service, store)
    if action == "compare":
        spec = Comparison.model_validate(payload)
        result = _compare(service, state, spec)
        store["strategy_forecast"] = spec.model_dump(mode="json")
        return result
    Empty.model_validate(payload)
    if module == "progress":
        return dict(
            verified=state["verified"],
            history=store.get("cognitive_history", []),
            provisional_splits=state["splits"],
            engineering=state["terminal_receipts"],
            review_errors=state["review_errors"],
        )
    if module == "strategy":
        if "strategy_forecast" not in store:
            return {
                "status": "awaiting_four_conditional_forecasts",
                "open_issues": state["open_issues"],
            }
        return _compare(service, state, Comparison.model_validate(store["strategy_forecast"]))
    return {
        k: state[k]
        for k in (
            "stage",
            "director_review_key",
            "epoch_start",
            "execution_seconds_without_new_frontier",
            "alternative_seconds",
            "open_issues",
            "gain_probability_next_opportunity",
            "queued_review_experiments",
            "missing_timing",
        )
    }


# Context


class Trace(TasteModel):
    task: Text
    action: Text
    observed_result: Text
    sources: list[str] = Field(min_length=1, max_length=32)
    helpful: list[str] = Field(default_factory=list, max_length=32)
    harmful: list[str] = Field(default_factory=list, max_length=32)

    @model_validator(mode="after")
    def distinct(self):
        if set(self.helpful) & set(self.harmful) or len(set(self.helpful + self.harmful)) != len(
            self.helpful + self.harmful
        ):
            raise ValueError("Each cited context item receives one feedback tag")
        return self


class Reflection(TasteModel):
    trace: str
    prior_reflection: str | None = None
    diagnosis: Text
    lesson: Text
    boundary: Text
    counterevidence: list[str] = Field(default_factory=list, max_length=32)


class Embedding(TasteModel):
    encoder: Text
    values: list[Annotated[float, Field(allow_inf_nan=False)]] = Field(
        min_length=2, max_length=4096
    )

    @model_validator(mode="after")
    def nonzero(self):
        if not (0 < math.hypot(*self.values) < math.inf):
            raise ValueError("Finite nonzero embedding norm required")
        return self


class Edit(TasteModel):
    operation: Literal["add", "revise", "merge", "retire"]
    item: Identifier
    expected_revision: int = Field(ge=0)
    kind: Literal["tentative_explanation", "open_question", "decision_experience"]
    text: Text
    scope: Text
    stance: Literal["supports", "opposes", "conditional", "neutral"]
    embedding: Embedding | None = None
    merge_into: Identifier | None = None
    target_revision: int | None = Field(default=None, ge=1)
    equivalence_reason: Text | None = None

    @model_validator(mode="after")
    def consistent(self):
        if self.operation == "merge":
            if not self.merge_into or not self.target_revision or not self.equivalence_reason:
                raise ValueError(
                    "Merge requires target, target revision and equivalence adjudication"
                )
            if self.merge_into == self.item:
                raise ValueError("Cannot merge an item into itself")
        elif any(
            v is not None for v in (self.merge_into, self.target_revision, self.equivalence_reason)
        ):
            raise ValueError("Merge fields only apply to merge")
        return self


class Curation(TasteModel):
    reflection: str
    edits: list[Edit] = Field(min_length=1, max_length=16)


class Projection(TasteModel):
    audience: Literal["worker", "helper", "director", "review", "isolated"] = "worker"
    max_bytes: int = Field(default=12000, ge=1024, le=80000)
    query: Embedding | None = None


class Measurement(TasteModel):
    experiment: Identifier
    claim: Identifier = "root"
    metrics: dict[str, list[str]] = Field(min_length=1)


CONTEXT_MODELS = {
    "context": dict(
        trace=Trace, reflect=Reflection, curate=Curation, project=Projection, status=Empty
    ),
    "isolation": dict(project=Empty, observe=Measurement, status=Empty),
    "visibility": dict(project=Projection, status=Empty),
}


def _cosine(a, b):
    if not a or not b or a["encoder"] != b["encoder"] or len(a["values"]) != len(b["values"]):
        return None
    av, bv = a["values"], b["values"]
    an, bn = math.hypot(*av), math.hypot(*bv)
    return sum((x / an) * (y / bn) for x, y in zip(av, bv, strict=True))


def _normalized(text):
    return " ".join(text.casefold().split())


def _refs(service, refs, state):
    source_sets = {}
    for ref in refs:
        collection, sep, identifier = ref.partition("/")
        if collection == "fact" and identifier in state.get("verified", {}):
            continue
        if (
            collection
            not in {"experiments", "reviews", "methods", "notebook", "director", "commitments"}
            or not sep
        ):
            raise ValueError("Expected a host record source or verified fact ID")
        if collection not in source_sets:
            source_sets[collection] = {r["id"] for r in service._all(collection)}
        if identifier not in source_sets[collection]:
            raise ValueError("Unknown host record: " + ref)


def _apply(playbook, package):
    """Local snapshot with compare-and-swap revisions; publish entire batch at the end."""
    from copy import deepcopy

    rid = package["reflection"]
    if rid not in playbook["reflections"]:
        raise ValueError("Unknown Reflector result")
    delta_id = key(package)
    if delta_id in playbook["deltas"]:
        return playbook["deltas"][delta_id]
    items = deepcopy(playbook["items"])
    aliases = dict(playbook["aliases"])
    similar = {}
    changed = []
    for edit in package["edits"]:
        iid, operation = edit["item"], edit["operation"]
        if iid in aliases:
            raise ValueError("Superseded ID; use canonical item " + aliases[iid])
        old = items.get(iid)
        if (old or {}).get("revision", 0) != edit["expected_revision"]:
            raise ValueError("Stale context item revision")
        if (operation == "add") != (old is None):
            raise ValueError("Add requires new ID; revise/retire/merge require an existing ID")
        if old and (old["kind"] != edit["kind"] or not old["active"]):
            raise ValueError("Cannot reclassify or overwrite retired items")
        group = (edit["kind"], _normalized(edit["scope"]), edit["stance"])
        peers = {
            i: r
            for i, r in items.items()
            if i != iid
            and r["active"]
            and (r["kind"], _normalized(r["scope"]), r["stance"]) == group
        }
        equivalent = next(
            (i for i, r in peers.items() if _normalized(r["text"]) == _normalized(edit["text"])),
            None,
        )

        def merge_history(target, source):
            target["reflections"] = sorted(
                set(target["reflections"]) | set(source.get("reflections", [])) | {rid}
            )
            # One trace tagging two aliases contributes at most once per sign.
            for tag in ("helpful", "harmful"):
                target[tag] = sorted(set(target[tag]) | set(source.get(tag, [])))
            target["revision"] += 1

        if operation == "add" and equivalent:
            aliases[iid] = equivalent
            merge_history(items[equivalent], {})
            changed.append(equivalent)
            continue
        if operation == "merge":
            target = peers.get(edit["merge_into"])
            if not target or target["revision"] != edit["target_revision"]:
                raise ValueError("Merge target must be current, same type, stance and scope")
            if (old["stance"], _normalized(old["scope"])) != (
                edit["stance"],
                _normalized(edit["scope"]),
            ):
                raise ValueError("Cannot merge across boundaries or polarity")
            aliases[iid] = edit["merge_into"]
            merge_history(target, old)
            changed.append(edit["merge_into"])
        if operation in {"add", "revise"}:
            # Similarity proposes neighbors. The curator explicitly checks equivalence.
            for other, row in peers.items():
                sim = _cosine(edit.get("embedding"), row.get("embedding"))
                if sim is not None and sim >= 0.88:
                    similar.setdefault(iid, []).append(dict(item=other, cosine=sim))
        row = {k: edit[k] for k in ("kind", "text", "scope", "stance", "embedding")}
        if operation in {"retire", "merge"}:
            row = {k: old[k] for k in row}
        row.update(
            active=operation not in {"retire", "merge"},
            revision=edit["expected_revision"] + 1,
            helpful=(old or {}).get("helpful", []),
            harmful=(old or {}).get("harmful", []),
            reflections=sorted(set((old or {}).get("reflections", [])) | {rid}),
        )
        items[iid] = row
        changed.append(iid)
    # Keep delta contents; disjoint edits commute and overlapping revisions conflict.
    result = dict(id=delta_id, changed=changed, semantic_neighbors=similar, package=package)
    playbook.update(items=items, aliases=aliases)
    playbook["deltas"][delta_id] = result
    return result


def _read_measurement(service, registration):
    refs = [registration["experiment"]]
    service._taste_evidence(refs, qualified=True, claim=registration["claim"])
    cells = service.compare(refs, registration["metrics"])["rows"][0]["metrics"]
    result = []
    for metric, cell in cells.items():
        value = cell.get("value")
        if cell.get("status") not in {"available", "null"}:
            raise ValueError("Independent observation requires readable recorded data")
        result.append(dict(metric=metric, value=value, experiment=refs[0], artifact=cell["sha256"],
                           status=cell["status"], value_reference=cell.get("value_reference")))
    return result


def isolated_context(service, store):
    """Positive selection only; never return free-form notebook, filenames or reviewer text."""
    state = store.get("cognitive_state", {})
    observations = {}
    for record in state.get("observations", {}).values():
        if record.get("kind") == "recorded_artifacts":
            continue
        # A helper may be dispatched long after the checkpoint. Revalidate the exact
        # recorded cell before sharing it; a modified artifact invalidates the sample.
        try:
            current = service.compare(
                [record["experiment"]], {record["metric"]: [record["output"], record["path"]]}
            )["rows"][0]["metrics"][record["metric"]]
        except (OSError, ValueError, KeyError):
            continue
        if (
            current.get("status") != "available"
            or current.get("sha256") != record["artifact"]
            or current.get("value") != record["value"]
        ):
            continue
        obs = {k: record[k] for k in ("experiment", "metric", "value", "artifact")}
        try:
            receipt = service._read("experiments", record["experiment"])
            node = service.direction_plans().get(receipt.get("plan"), {})
            definition = node.get("measurement_definitions", {}).get(record["metric"], {})
        except (AttributeError, OSError, ValueError, KeyError):
            definition = {}
        obs.update(
            unit=definition.get("unit", "not_reported"),
            definition=definition.get("definition", record["metric"]),
            uncertainty=definition.get("uncertainty"),
            conditions=definition.get("conditions", {}),
        )
        observations[key(obs)] = obs
    for registration in store.get("measurement_registrations", {}).values():
        try:
            for obs in _read_measurement(service, registration):
                observations[key(obs)] = obs
        except (OSError, KeyError, ValueError):
            continue
    from .scientific_contracts import raw_inputs

    source_observations, source_constraints = raw_inputs(service, store)
    for row in [*source_observations, *source_constraints]:
        # Independent ideation receives source-attributed observations and semantic
        # uncertainty, without adjacent authors' explanations from the full-context view.
        row.pop("source_excerpt", None)
        row.pop("source_excerpt_offset", None)
    constraints = []
    # Operator-specified atomic physical constraints are safe to project. The full arbitrary
    # protocol can contain preferred mechanisms, prior work or implementation instructions.
    protocol = service.manifest.get("operator_protocol") or ""
    for line in protocol.splitlines():
        match = re.match(
            r"^\s*(?:[-*]\s*)?(?:physical constraint|\u7269\u7406\u7ea6\u675f)"
            r"\s*[:\uff1a]\s*(\S.*)$",
            line,
            re.I,
        )
        if match:
            constraints.append(match.group(1))
    return dict(
        goal=service.manifest["hypothesis"],
        constraints=[*constraints, *source_constraints],
        observations=[*source_observations, *observations.values()],
    )


SCHEDULE = {
    "mechanism_exploration": ("verified_fact", "open_question", "tentative_explanation"),
    "hypothesis_validation": (
        "verified_fact",
        "tentative_explanation",
        "open_question",
        "decision_experience",
    ),
    "counterexample_repair": (
        "verified_fact",
        "open_question",
        "decision_experience",
        "tentative_explanation",
    ),
    "stagnation": ("open_question", "verified_fact", "decision_experience"),
}
FULL = ("verified_fact", "open_question", "tentative_explanation", "decision_experience")


def project(service, store, modules, *, audience="worker", max_bytes=12000, query=None):
    if audience == "isolated":
        return isolated_context(service, store)
    if audience not in {"worker", "helper", "director", "review"}:
        raise ValueError("Unknown context audience")
    state = store.get("cognitive_state", {})
    phase = state.get("stage", "mechanism_exploration")
    order = (
        FULL
        if audience in {"director", "review"} or "visibility" not in modules
        else SCHEDULE[phase]
    )
    taste = _taste(service)
    entries = []

    def append(i, category, body, affinity=0.0, priority=0):
        if category in order:
            entries.append(
                (
                    (order.index(category), -priority, -affinity, i),
                    {**body, "id": i, "kind": category},
                )
            )

    for i, fact in state.get("verified", {}).items():
        append("fact/" + i, "verified_fact", fact | {"evidence_kind": fact["kind"]})
    for i, result in state.get("scoped_knowledge", {}).items():
        append(
            "knowledge/" + i, "verified_fact", result | {"evidence_kind": "supported_within_scope"}
        )
    for i, result in state.get("provisional_knowledge", {}).items():
        append(
            "provisional/" + i,
            "tentative_explanation",
            result | {"authority": "unreviewed_inference"},
        )
    for i, issue in taste.get("issues", {}).items():
        if "resolved_issue/" + i not in state.get("verified", {}):
            append(
                "issue/" + i,
                "open_question",
                dict(text=issue["question"], gap=issue["evidence_gap"]),
                priority={"P0": 3, "P1": 2, "P2": 1}[issue["priority"]],
            )
    for i, m in taste.get("mechanisms", {}).items():
        append(
            "mechanism/" + i,
            "tentative_explanation",
            dict(text=m["explanation"], scope=m["applicable_conditions"]),
        )
    for i, item in store.get("playbook", {}).get("items", {}).items():
        if item["active"]:
            score = (len(item["helpful"]) - len(item["harmful"])) / (
                2 + len(item["helpful"]) + len(item["harmful"])
            )
            score += _cosine(query, item["embedding"]) or 0.0
            append(
                i,
                item["kind"],
                {k: item[k] for k in ("text", "scope", "stance", "revision", "reflections")},
                score,
            )
    base = isolated_context(service, store)
    numeric = base.pop("observations")
    packet = dict(**base, stage=phase, audience=audience, entries=[], observations=[], omitted={})
    omitted = Counter()

    def fits(group, obj):
        packet[group].append(obj)
        if len(json.dumps(packet, ensure_ascii=False).encode()) + 160 > max_bytes:
            packet[group].pop()
            return False
        return True

    for measurement in numeric:
        if not fits("observations", measurement):
            omitted["observations"] += 1
    for _, obj in sorted(entries, key=lambda e: e[0]):
        if not fits("entries", obj):
            omitted[obj["kind"]] += 1
    packet["omitted"] = dict(omitted)
    return packet


def context_command(module, action, payload, store, service):
    model = CONTEXT_MODELS[module].get(action)
    if model is None or service is None:
        raise ValueError("Unknown context action or missing study service")
    data = model.model_validate(payload).model_dump(mode="json")
    playbook = store.setdefault(
        "playbook", dict(traces={}, reflections={}, deltas={}, items={}, aliases={})
    )
    state = store.get("cognitive_state", {})
    if action == "status":
        return dict(stage=state.get("stage", "mechanism_exploration"), **playbook)
    if action == "project":
        if module == "isolation":
            return isolated_context(service, store)
        return project(service, store, {module}, **data)
    if action == "observe":
        result = _read_measurement(service, data)
        store.setdefault("measurement_registrations", {})[key(data)] = data
        return {"observations": result}
    if action == "trace":
        _refs(service, data["sources"], state)
        trace_id = key(data)
        if trace_id not in playbook["traces"]:
            for tag in ("helpful", "harmful"):
                for iid in data[tag]:
                    if iid not in playbook["items"] or not playbook["items"][iid]["active"]:
                        raise ValueError("Trace tag requires an active context item")
            playbook["traces"][trace_id] = data
            for tag in ("helpful", "harmful"):
                for iid in data[tag]:
                    playbook["items"][iid][tag].append(trace_id)
        return {"trace": trace_id}
    if action == "reflect":
        if data["trace"] not in playbook["traces"]:
            raise ValueError("Reflection requires a stored generator trajectory")
        if (
            data["prior_reflection"] is not None
            and playbook["reflections"].get(data["prior_reflection"], {}).get("trace")
            != data["trace"]
        ):
            raise ValueError("Unknown prior reflection on the same trace")
        _refs(service, data["counterevidence"], state)
        rid = key(data)
        playbook["reflections"][rid] = data
        return {"reflection": rid}
    return _apply(playbook, data)
