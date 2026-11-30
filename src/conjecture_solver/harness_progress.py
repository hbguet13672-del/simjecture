"""Host-grounded epistemic progress, plateau detection and conditional strategy comparison."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import time
from collections import Counter, defaultdict
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .research_issues import Identifier, TasteModel, Text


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

    @model_validator(mode="after")
    def distribution(self):
        if abs(sum(s.probability for s in self.scenarios) - 1) > 1e-9:
            raise ValueError("Outcome probabilities must sum to one")
        if len({s.outcome.casefold() for s in self.scenarios}) != len(self.scenarios):
            raise ValueError("Duplicated outcome in route distribution")
        if (sum(s.probability if s.probability_lower is None else s.probability_lower for s in self.scenarios) > 1 + 1e-9
                or sum(s.probability if s.probability_upper is None else s.probability_upper for s in self.scenarios) < 1 - 1e-9):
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
    for review in sorted(reviews.values(), key=lambda r: (r.get("resolved_at", 0), r["id"])):
        if review.get("status") != "resolved":
            continue
        claim = review["claim"]
        latest[claim] = review
        verdict = review.get("verdict", {})
        refs = review.get("experiments", [])
        if (
            verdict.get("decision") != "approved"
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
        observations.setdefault(obs_id, dict(
            experiment=eid, metric=metric, value=cell["value"], artifact=cell["sha256"],
            output=cell["output"], path=cell["path"], stage=stage, first_at=then,
            qualification="evidence" if qualified else "diagnostic",
        ))
    if not qualified:
        return
    groups = defaultdict(dict)
    for pred in predictions:
        metric, lower, upper = pred["metric"], pred["lower"], pred["upper"]
        cell = cells.get(metric, {})
        value = cell.get("value")
        if (cell.get("status") != "available" or not _number(value)
                or lower is None and upper is None):
            continue
        fits = (lower is None or lower <= value) and (upper is None or value <= upper)
        groups[metric, pred["observable"], pred["conditions"]][pred["mechanism"]] = fits
    for (metric, observable, condition), rivals in groups.items():
        for a, b in itertools.combinations(sorted(rivals.items()), 2):
            if a[1] == b[1]:
                continue
            identity = key([target, a, b, metric, observable, condition])
            row = splits.setdefault(identity, dict(
                target=target, rivals=[a[0], b[0]], matches=a[0] if a[1] else b[0],
                metric=metric, observable=observable, condition=condition, experiments=[], first_at=then,
            ))
            if eid not in row["experiments"]:
                row["experiments"].append(eid)
            row["first_at"] = min(row["first_at"], then)


def _predictions(service, taste, receipts):
    """Project the same bound measurements used by the exploration tree and reports."""
    from .research_service import fingerprint

    observations, splits, errors = {}, {}, {}
    validated = set()
    plans = (service.direction_plans() if service.manifest.get("completion_policy") == "explore"
             else {})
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
                preds = [p for p in preds if p["metric"] in preregistered and
                         preregistered[p["metric"]] == feedback["metrics"].get(p["metric"])]
            _project_cells(observations, splits, receipts[eid], search["target"], cells,
                           preds, qualified=True)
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
            # its prospective predictions. Diagnostics and implementation deviations cannot split it.
            if search:
                candidate = next(c for c in search["candidates"] if c["candidate_id"] == search["selected"])
                if (receipt["binding"] == search["bindings"][search["selected"]]
                        and receipt.get("stage", "evidence") == (candidate["execution"] or search.get("admitted_execution", {})).get("stage", "evidence")
                        and receipt.get("method") == (candidate["execution"] or search.get("admitted_execution", {})).get("method")):
                    predictions = candidate["predictions"]
                else:
                    predictions = []
            # A field first chosen by inspecting the finished output is recoverable as
            # an observation, but cannot retrospectively bind a forecast to this value.
            preregistered = service.experiment_measurements(receipt, node, {})
            predictions = [p for p in predictions if p["metric"] in preregistered]
            _project_cells(observations, splits, receipt, target, cells, predictions,
                           qualified=not diagnostic)
            if not metrics and not diagnostic and node and not node.get("metrics"):
                # Historical observations may predate metric registration. Preserve the
                # authenticated files without inferring a number, prediction or claim.
                observations[key([eid, "recorded_artifacts"])] = dict(
                    kind="recorded_artifacts", experiment=eid, direction=node["id"],
                    qualification="evidence", stage=receipt.get("stage", "evidence"),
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


def _knowledge_state(service, store):
    taste = _taste(service)
    reviews, receipts = _index(service, "reviews"), _index(service, "experiments")
    approvals, latest, errors = _reviewed(service, reviews, receipts)
    verified = _frontier(taste, approvals)
    observations, splits, problems = _predictions(service, taste, receipts)
    errors.update(problems)
    from .harness_science import contribution_projection

    scoped, provisional, invalid = contribution_projection(service, store)
    errors.update(invalid)
    # Scoped inferences keep their own authority; they do not approve the root.
    identities = sorted({r["semantic_identity"] for r in scoped.values()})
    signature = key([sorted(verified), sorted(splits), identities]) if identities else key([sorted(verified), sorted(splits)])
    previous = store.get("cognitive_state")
    first_seen = store.setdefault("scoped_first_seen", {}) if scoped else store.get("scoped_first_seen", {})
    scoped_frontier = {}
    for result in scoped.values():
        semantic = result["semantic_identity"]
        first_seen[semantic] = min(first_seen.get(semantic, float("inf")), result["authority"]["at"])
        scoped_frontier["knowledge/" + semantic] = dict(result, first_at=first_seen[semantic])
    if previous and set(previous.get("scoped_knowledge", {})) - set(scoped):
        previous = dict(previous, epoch_start=max(previous["epoch_start"], time.time()))
    epoch = _epoch(service, taste, {**verified, **scoped_frontier}, splits, reviews, receipts, previous, signature)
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
        **epoch,
    )
    store["cognitive_state"] = state
    return state


def _compare(service, state, spec):
    from .research_finalization import execution_deadline

    remaining = max(0, execution_deadline(service.manifest) - time.time())
    known = set(state["open_issues"]) | {
        k.removeprefix("resolved_issue/")
        for k in state["verified"]
        if k.startswith("resolved_issue/")
    }
    if any(k.startswith("claim/root/") for k in state["verified"]):
        known.add("root")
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
    price = sum(unresolved.values()) / max(1, remaining)
    rows = []
    for route in spec.routes:
        t = route.seconds + route.switch_seconds
        distribution = []
        for scenario in route.scenarios:
            if set(scenario.resolves) - known:
                raise ValueError("Strategy outcome references an unknown issue")
            u = sum(unresolved.get(i, 0) for i in scenario.resolves)
            distribution.append((scenario.probability, u))
        mean = sum(p * u for p, u in distribution)
        bounds = [(s.probability if s.probability_lower is None else s.probability_lower,
                   s.probability if s.probability_upper is None else s.probability_upper)
                  for s in route.scenarios]

        def extreme(reverse=False, bounds=bounds, distribution=distribution):
            # Exact linear-program optimum over the bounded probability simplex.
            probabilities = [lo for lo, hi in bounds]
            left = max(0.0, 1.0 - sum(probabilities))
            for i in sorted(range(len(distribution)), key=lambda i: distribution[i][1], reverse=reverse):
                extra = min(left, bounds[i][1] - probabilities[i])
                probabilities[i] += extra
                left -= extra
            return sum(p * distribution[i][1] for i, p in enumerate(probabilities))

        lower_mean, upper_mean = extreme(), extreme(True)
        downside = sum(p * max(mean - u, 0) for p, u in distribution)
        net = mean - price * t
        rows.append(
            dict(
                strategy=route.strategy,
                operation=route.operation,
                eligible=t <= remaining,
                seconds=t,
                expected_gain=mean,
                expected_gain_range=[lower_mean, upper_mean],
                downside=downside,
                net=net,
                risk_adjusted=net - spec.risk_aversion * downside,
                utility_range=[lower_mean - price * t - downside, upper_mean - price * t],
                probability_authority="Elicited forecast intervals; not calibrated posterior probabilities",
                basis=route.rationale,
            )
        )
    ranked = sorted((r for r in rows if r["eligible"]), key=lambda r: -r["risk_adjusted"])
    preferred = ranked[0] if ranked else None
    robust = bool(
        preferred
        and preferred["utility_range"][0] > 0
        and all(preferred["utility_range"][0] > r["utility_range"][1] for r in ranked[1:])
    )
    return dict(
        routes=rows,
        preferred=preferred["strategy"] if preferred and preferred["risk_adjusted"] > 0 else None,
        robust_preference=robust,
        remaining_seconds=remaining,
        opportunity_price=price,
        residual_issue_values=unresolved,
        frontier_signature=state["signature"],
        authority="conditional advisory forecast for Director; never execution or acceptance",
    )


def _recent_observations(state):
    """Bound the Director/Worker context while retaining the identity of the actual measurement."""
    latest = sorted(state["observations"].values(), key=lambda row: (
        row.get("first_at", 0), row["experiment"], row.get("metric", ""),
    ), reverse=True)
    fields = ("experiment", "metric", "value", "qualification", "direction", "kind")
    return [{key: row[key] for key in fields if key in row} for row in latest[:8]]


def cognition_checkpoint(service, store, modules):
    state = _knowledge_state(service, store)
    packet = {"stage": state["stage"], "director_review_key": None}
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
        packet["plateau_basis"] = "Evidence frontier and opportunity exposure; the gain probability is an uncalibrated model-based heuristic"
    if "strategy" in modules and "strategy_forecast" in store:
        packet["strategy"] = _compare(
            service, state, Comparison.model_validate(store["strategy_forecast"])
        )
    return packet


def helper_context(service, store, modules):
    from .harness_context import isolated_context

    return isolated_context(service, store)


def context_projection(service, store, modules, *, audience="worker", max_bytes=12000):
    from .harness_context import project

    if not {"context", "visibility", "isolation"}.intersection(modules):
        return {}
    return project(service, store, modules, audience=audience, max_bytes=max_bytes)


def director_frontier(service, store, modules):
    """Read a compact advisory packet from the committed state without a new checkpoint."""
    state = store.get("cognitive_state")
    if not state or not {"progress", "strategy", "stagnation"}.intersection(modules):
        return {}
    summary = {"stage": state["stage"], "frontier_signature": state["signature"]}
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
            "preferred": compared["preferred"],
            "robust_preference": compared["robust_preference"],
            "routes": [
                {
                    k: row[k]
                    for k in ("strategy", "eligible", "expected_gain", "utility_range", "seconds")
                }
                for row in compared["routes"]
            ],
        }
    return summary


def cognition_schema(module):
    from .harness_context import CONTEXT_MODELS

    models = CONTEXT_MODELS.get(module, {"status": Empty})
    if module == "strategy":
        models = dict(compare=Comparison, status=Empty)
    return {action: model.model_json_schema() for action, model in models.items()}


def cognition_command(module, action, payload, store, *, service=None):
    from .harness_context import CONTEXT_MODELS, context_command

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
