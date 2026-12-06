"""Transactional scientific state and attributed engineering maintenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from .research_taste import MODELS, TasteService
from .scientific_contracts import (
    COGNITION,
    ExtensionCommand,
    RecordRequest,
    catalog,
    enabled,
    implementation,
)

# Harness


def encode(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


class Journal:
    def __init__(self, service, lane):
        if lane not in {"active", "shadow"}:
            raise ValueError("Use an active or shadow journal")
        self.path = service.root / "scientific_harness" / f"{lane}.sqlite"
        self.service = service
        self.lane = lane

    def snapshot(self, family):
        row = None
        if self.path.is_file():
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as db:
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='stores'").fetchone():
                    row = db.execute(
                        "SELECT revision, body, hash FROM stores WHERE family=?", (family,)
                    ).fetchone()
        if row is None:
            if (
                family == "memory"
                and self.lane == "active"
                and self.service.manifest.get("continuation")
            ):
                raw = (self.service.root / "continuation_input/summary.json").read_bytes()
                if (
                    hashlib.sha256(raw).hexdigest()
                    != self.service.manifest["continuation"]["snapshot_sha256"]
                ):
                    raise ValueError("Inherited memory snapshot identity changed")
                history = json.loads(raw)
                return 0, history.get("decision_memory", {})
            return 0, {}
        revision, raw, expected = row
        if hashlib.sha256(raw.encode()).hexdigest() != expected:
            raise ValueError("Harness journal content hash mismatch")
        return revision, json.loads(raw)

    def cached(self, key, signature):
        if key is None or not self.path.is_file():
            return None
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='requests'").fetchone():
                return None
            row = db.execute(
                "SELECT signature, result FROM requests WHERE key=?", (key,)
            ).fetchone()
        if row is None:
            return None
        if signature != row[0]:
            raise ValueError("Request key already binds different inputs")
        return json.loads(row[1])

    def save(self, family, revision, store, event, result, *, key=None, signature=None):
        # The caller holds the existing per-study service lock. SQLite also makes
        # the state, audit trail and idempotency response one crash-safe commit.
        self.path.parent.mkdir(exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "CREATE TABLE IF NOT EXISTS stores (family TEXT PRIMARY KEY, revision INTEGER, "
                "body TEXT, hash TEXT)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS events (family TEXT, revision INTEGER, event TEXT, "
                "PRIMARY KEY(family, revision))"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS requests (key TEXT PRIMARY KEY, signature TEXT, "
                "result TEXT)"
            )
            db.execute(
                "INSERT OR REPLACE INTO stores VALUES (?,?,?,?)",
                (family, revision, encode(store), digest(store)),
            )
            db.execute("INSERT INTO events VALUES (?,?,?)", (family, revision, encode(event)))
            if key is not None:
                db.execute("INSERT INTO requests VALUES (?,?,?)", (key, signature, encode(result)))


class ShadowLedger(TasteService):
    """Use the original algorithms with a distinct immutable version chain."""

    def __init__(self, service):
        self.service = service

    def __getattr__(self, name):
        return getattr(self.service, name)

    def taste_config(self):
        return self.service.frozen_taste_config().for_lane("shadow")

    def _taste_versions(self):
        return self.root / "scientific_taste" / "shadow" / "versions"


def legacy_lane(service, lane):
    if lane == "shadow" and service.frozen_taste_config().legacy_modes:
        shadow = ShadowLedger(service)
        if shadow.taste_config().mode == "shadow":
            return shadow
    return service


class SourceView:
    """Read the original receipt system while respecting legacy shadow isolation."""

    def __init__(self, service, lane):
        self._service = service
        self.lane = lane

    def _taste_load(self):
        service = legacy_lane(self._service, self.lane)
        mode = service.taste_config().mode
        if mode == "off" or (self.lane == "active" and mode == "shadow"):
            return dict(
                revision=0,
                issues={},
                mechanisms={},
                searches={},
                feedback={},
                observed={},
                requests={},
            )
        return service._taste_load()

    def __getattr__(self, name):
        return getattr(self._service, name)


def transact(service, lane, family, operation, inputs, callback, key=None, expected_revision=None):
    journal = Journal(service, lane)
    if key is not None and (not isinstance(key, str) or not key.strip() or len(key) > 160):
        raise ValueError("A request key must be a nonempty string of at most 160 characters")
    if expected_revision is not None and (
        type(expected_revision) is not int or expected_revision < 0
    ):
        raise ValueError("expected_revision must be a nonnegative integer")
    signature = digest([operation, inputs])
    with service.lock():
        cached = journal.cached(key, signature)
        if cached is not None:
            return cached
        revision, store = journal.snapshot(family)
        if expected_revision is not None and expected_revision != revision:
            raise ValueError("Family revision changed; reread and retry")
    before = digest(store)
    data = callback(store)
    after = digest(store)
    with service.lock():
        cached = journal.cached(key, signature)
        if cached is not None:
            return cached
        if journal.snapshot(family)[0] != revision:
            raise ValueError("Concurrent family update; reread and retry")
        if operation == "experience.precommit" and before != after:
            frozen = data["checkpoint"]
            for kind in ("experiments", "reviews"):
                if frozen["prior_" + kind] != sorted(row["id"] for row in service._all(kind)):
                    raise ValueError(
                        "Study receipts changed before the prospective choice was frozen"
                    )
        if operation == "value_feedback.use" and before != after:
            use = store["memory_uses"][inputs["decision"]]
            if any(r.get("plan") == use["plan"] for r in service._all("experiments")):
                raise ValueError("Experiment started before memory adoption was durably registered")
        if (operation in {"oed.rank", "oed.calibrate"}
                and data.get("status") != "needs_predictive_model"):
            source = SourceView(service, lane)
            legacy = source._taste_load()
            row = legacy["searches"][inputs["search"]]
            if row["selected"] or not service._taste_search_current(
                legacy, row, candidate_id=data.get("recommended")
            ):
                raise ValueError(
                    "Experiment search changed before the predictive design was frozen"
                )
            if operation == "oed.calibrate":
                from .scientific_ideas import validate_calibration

                validate_calibration(source, store["bayesian_designs"][inputs["search"]])
        commit = before != after or key is not None
        result = dict(
            version=1, mode=lane, family=family, revision=revision + int(commit), data=data
        )
        if commit:
            event = dict(operation=operation, inputs=inputs, data=data, before=before, after=after)
            journal.save(family, revision + 1, store, event, result, key=key, signature=signature)
        return result


def command(service, lane, payload, **kwargs):
    request = ExtensionCommand.model_validate(payload)
    if request.module not in enabled(service, lane):
        raise ValueError(f"{request.module} unavailable in {lane}")
    family, handler, _ = implementation(request.module)
    return transact(
        service,
        lane,
        family,
        request.module + "." + request.action,
        request.inputs,
        lambda store: handler(
            request.module, request.action, request.inputs, store, service=SourceView(service, lane)
        ),
        **kwargs,
    )


def exchange_record(service, lane, payload):
    """Project original evidence and advisory objects into the same versioned envelope."""
    request = RecordRequest.model_validate(payload)
    modules = enabled(service, lane)
    if not modules:
        raise ValueError("Enable a module before reading Harness records")
    source = SourceView(service, lane)
    identity, kind = request.id, request.kind
    if bool(request.search_id) != (kind == "candidate"):
        raise ValueError("Specify search_id exactly when requesting a candidate")
    with service.lock():
        if kind in {"problem", "hypothesis", "candidate"}:
            state = source._taste_load()
            if kind == "candidate":
                rows = state["searches"].get(request.search_id, {}).get("candidates", [])
                row = next((r for r in rows if r["candidate_id"] == identity), None)
            else:
                row = state["issues" if kind == "problem" else "mechanisms"].get(identity)
            revision = state["revision"]
        elif kind == "receipt":
            from .research_receipts import receipt_projection

            raw = service._taste_reference("experiments", identity)
            row = receipt_projection(service, raw)
            revision = row["receipt_reference"]["sha256"]
        elif kind == "progress" and "progress" in modules:
            revision, store = Journal(service, lane).snapshot("cognition")
            row = store.get("cognitive_state", {}).get("verified", {}).get(identity)
        elif kind == "experience" and "experience" in modules:
            revision, store = Journal(service, lane).snapshot("memory")
            row = store.get("experiences", {}).get(identity)
            if row is None:
                row = next(
                    (
                        bank["experiences"][identity]
                        for bank in store.get("prior_banks", {}).values()
                        if identity in bank["experiences"]
                    ),
                    None,
                )
        elif kind in {"observation", "knowledge", "decision"}:
            family = "workflow" if kind == "decision" else "cognition"
            revision, store = Journal(service, lane).snapshot(family)
            field = {
                "observation": "scientific_inputs",
                "knowledge": "knowledge_contributions",
                "decision": "decisions",
            }[kind]
            row = store.get(field, {}).get(identity)
        else:
            raise ValueError(f"Record kind unavailable in {lane}: {kind}")
    if row is None:
        raise ValueError(f"Unknown {kind} record: {identity}")
    return dict(
        version=1,
        mode=lane,
        study=service.manifest["study_id"],
        kind=kind,
        id=identity,
        search_id=request.search_id,
        revision=revision,
        sha256=digest(row),
        content=row,
    )


def checkpoint(service, lane="active"):
    from .scientific_memory import memory_checkpoint

    modules = COGNITION.intersection(enabled(service, lane))
    if not modules:
        result = memory_checkpoint(service, lane)
        oed_checkpoint(service, lane)
        return result
    from .scientific_cognition import cognition_checkpoint

    source = SourceView(service, lane)

    def update(store):
        report = cognition_checkpoint(source, store, modules)
        store["host_review_key"] = report.get("director_review_key")
        return report

    result = transact(service, lane, "cognition", "host.checkpoint", {}, update)["data"]
    memory_checkpoint(service, lane)
    oed_checkpoint(service, lane)
    return result


def oed_checkpoint(service, lane="active"):
    if "oed" not in enabled(service, lane):
        return
    ideas = Journal(service, lane).snapshot("ideas")[1]
    if not ideas.get("bayesian_designs"):
        return
    source = SourceView(service, lane)
    for feedback in source._taste_load().get("feedback", {}).values():
        if (feedback["search"] in ideas.get("bayesian_designs", {})
                and feedback.get("scientific_evidence_eligible")
                and feedback["experiment"] not in ideas.get("bayesian_observations", {})):
            try:
                command(service, lane, dict(module="oed", action="observe", inputs=dict(
                    search=feedback["search"], feedback=feedback["id"])))
            except (ValueError, OSError) as error:
                service.taste_error("oed_checkpoint", error)


def module_status(service):
    """Readiness is derived from real records, separately from the frozen switch."""
    modes = service.frozen_taste_config().extensions
    journal = Journal(service, "active")
    stores = {
        family: journal.snapshot(family)[1]
        for family in ("ideas", "memory", "workflow", "cognition")
    }
    ideas, memory, workflow, cognition = (
        stores[k] for k in ("ideas", "memory", "workflow", "cognition")
    )
    rows = {m: dict(configured=mode, status=mode if mode != "active" else "awaiting_event")
            for m, mode in modes.items()}
    if modes.get("oed") == "active":
        laws = len(ideas.get("bayesian_designs", {}))
        rows["oed"].update(
            status="active" if laws else "awaiting_predictive_inputs",
            registered_designs=laws,
            posterior_updates=len(ideas.get("bayesian_observations", {})),
            pending_requests=list(workflow.get("oed_requests", {})),
            next_action="Read oed calibrate/rank schema; use qualified samples and uncertainty "
            "or supply sourced analytic laws. Scalar scores are not predictive probabilities.",
        )
    if modes.get("value_feedback") == "active":
        uses = len(memory.get("memory_uses", {}))
        updates = sum(len(v) for v in memory.get("usage_feedback", {}).values())
        rows["value_feedback"].update(
            status="active"
            if updates or memory.get("applied_reports")
            else "awaiting_independent_review"
            if uses
            else "awaiting_memory_adoption",
            adoptions=uses,
            reviewed_uses=updates,
            paired_reports=len(memory.get("applied_reports", {})),
            next_action="Cite memory_refs at selection or use_memory before execution. Existing "
            "independent reviews update observed usefulness; "
            "causal effects require paired evaluation.",
        )
    if modes.get("experience") == "active":
        rows["experience"].update(
            experiences=len(memory.get("experiences", {})),
            insights=len(memory.get("insights", {})),
            pending_settlements=len(workflow.get("pending_settlements", {})),
            blocked_settlements=workflow.get("settlement_errors", {}),
        )
    if modes.get("novelty") == "active":
        sessions = len(ideas.get("scimon_sessions", {}))
        rows["novelty"].update(status="active" if sessions else "awaiting_new_idea",
            searches=len(ideas.get("scimon_receipts", {})), sessions=sessions,
            next_action="For a new scientific idea call prepare with novelty=true; retain existing "
                        "ready experiments without repeating literature work.")
    if modes.get("context") == "active":
        rows["context"]["items"] = len(cognition.get("playbook", {}).get("items", {}))
    return rows


def brief(service, *, director=False, max_bytes=2500):
    modules = enabled(service, "active")
    if not modules:
        return {}
    body = dict(modules=modules, protocol_version=1)
    readiness = module_status(service)
    body["module_status"] = {m: row["status"] for m, row in readiness.items()
                             if m in {"oed", "value_feedback", "novelty"}}
    if COGNITION.intersection(modules):
        from .scientific_cognition import context_projection, director_frontier

        _, store = Journal(service, "active").snapshot("cognition")
        view = context_projection(
            SourceView(service, "active"),
            store,
            set(modules),
            audience="director" if director else "worker",
            max_bytes=max(512, max_bytes - 600),
        )
        if view:
            body["context"] = view
        if director:
            body["frontier"] = director_frontier(SourceView(service, "active"), store, set(modules))
        if store.get("host_review_key") and "stagnation" in modules:
            body["director_review_key"] = store["host_review_key"]
    if {"experience", "reactivation"}.intersection(modules):
        memory = Journal(service, "active").snapshot("memory")[1]
        pending = [
            r
            for r in memory.get("reactivations", {}).values()
            if r.get("status") == "eligible_for_retest"
        ]
        if pending:
            body["reactivated_ideas"] = pending[-4:]
    return body


def safe_brief(service, *, director=False, max_bytes=2500):
    try:
        body = brief(service, director=director, max_bytes=max_bytes)
        if len(encode(body).encode()) > max_bytes:
            view = body.pop("context", {})
            body["stage"] = view.get("stage")
            body["retrieve"] = "lab.taste('extension_schema')"
        return body
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        service.taste_error("scientific_cognition", error)
        return {}


def review_key(service):
    try:
        return Journal(service, "active").snapshot("cognition")[1].get("host_review_key")
    except (sqlite3.Error, OSError, ValueError) as error:
        service.taste_error("harness_director_frontier", error)
        return None


def state_index(service):
    """Stable data changes for the Director and operational activity monitor."""
    if not enabled(service, "active"):
        return {}
    journal = Journal(service, "active")
    if not journal.path.exists():
        return {}
    try:
        with closing(sqlite3.connect(journal.path.as_uri() + "?mode=ro", uri=True)) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='stores'").fetchone():
                return dict(db.execute("SELECT family, hash FROM stores"))
    except sqlite3.Error as error:
        service.taste_error("harness_state_index", error)
    return {}


def guidance(config, *, director):
    modules = [name for name, mode in config.extensions.items() if mode == "active"]
    if not modules:
        return ""
    text = (
        "\nScientific Harness modules active: " + ", ".join(modules) + ". "
        "Use lab.taste('extension_schema', payload={'module':NAME}) for actions, inputs and "
        "examples. "
        "Call lab.taste('extension', "
        "payload={'version':1,'module':NAME,'action':ACTION,'inputs':INPUTS}). "
        "Evidence and independent review retain their existing authorities. "
    )
    actions = {
        "novelty": (
            "Retrieve inspirations with sources, compare the proposal against nearest prior "
            "work and revise until the stopping rule or budget."
        ),
        "repair": (
            "Freeze the scientific proposition and its invariants before branching on execution "
            "repairs; verify surviving alternatives."
        ),
        "oed": (
            "For registered designs compare expected information and cost before selection. "
            "Use oed/calibrate with qualified samples and documented uncertainty, or "
            "oed/rank with sourced analytic predictive laws. Put calibration specifications "
            "in predictive_calibration.json for automatic registration before native selection. "
            "Inspect scientific_record('modules', {}) for missing inputs."
        ),
        "progress": (
            "Consult the separate engineering and independently supported scientific progress "
            "records."
        ),
        "stagnation": (
            "Inspect evidence changes and cost when scientific stagnation requests a Director "
            "review."
        ),
        "strategy": (
            "Compare deepening, changing method, reframing, and switching direction with "
            "conditional gains and costs before replanning."
        ),
        "context": (
            "Revise structured context incrementally after verified observations and "
            "counterexamples, retaining source identities."
        ),
        "visibility": (
            "Use the phase-specific context projection for ideation and restore full evidence "
            "for adjudication."
        ),
        "experience": (
            "Record choices and alternatives at decision time, then extract and retrieve "
            "bounded experiences from their outcomes."
        ),
        "reactivation": (
            "Recheck conditions and observable capabilities when an earlier idea becomes testable."
        ),
        "value_feedback": (
            "Cite actually adopted reviewed memories using memory_refs in select or "
            "scientific_record('use_memory', {'decision':ID,'memories':[ID],'reason':...}) before "
            "execution. Existing independent reviews update bounded observed usefulness. "
            "Paired registered comparisons separately estimate causal retrieval benefit."
        ),
        "evaluation": (
            "Use the preregistered paired evaluation protocol and inspect coverage of unseen "
            "tasks and budget parity."
        ),
    }
    text += " ".join(actions[m] for m in modules if m in actions)
    if "isolation" in modules or "visibility" in modules:
        text += (
            " For independent idea generation use lab.request_help(..., independent_ideas=True). "
            "The Director allocates ideation helpers within the authorized budget. "
            "Compare returned proposals against complete records and conflicting evidence "
            "before any scientific review."
        )
        if director and "isolation" in modules:
            text += (
                "  When granting an independent idea request assign at least two helpers "
                "together for full-context and observation-only proposals."
            )
    if director and "strategy" in modules:
        text += (
            " Include strategic_comparison in your existing verdict, with four scientifically "
            "distinct routes, outcome-contingent issue resolution, execution and switch costs. "
            "Give probability_lower/probability_upper for uncertain subjective forecasts. "
            "The host computes the comparison in this same Director cycle; it adds no reviewer."
        )
    return text + "\n"


def main():
    from .research_service import ResearchService

    parser = argparse.ArgumentParser(
        description="Inspect or invoke the per-study scientific Harness"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mode", choices=["active", "shadow"], default="shadow")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--schema", nargs="?", const="*")
    group.add_argument("--command", type=Path, help="Versioned JSON command")
    group.add_argument(
        "--legacy-command",
        type=Path,
        help="Ledger or search JSON command, with operation and payload",
    )
    group.add_argument(
        "--record",
        type=Path,
        help="JSON query for a problem, hypothesis, candidate, execution, progress or experience",
    )
    group.add_argument("--checkpoint", action="store_true")
    group.add_argument(
        "--register-evaluation", type=Path, help="Operator-attested independent evaluation report"
    )
    group.add_argument(
        "--search-literature",
        metavar="PUBLIC_QUERY",
        help=(
            "Submit this exact operator-supplied query to the configured public literature "
            "providers"
        ),
    )
    parser.add_argument("--max-results", type=int, default=12)
    parser.add_argument("--key")
    parser.add_argument("--expected-revision", type=int)
    args = parser.parse_args()
    service = ResearchService(args.root)
    if args.command:
        result = command(
            service,
            args.mode,
            json.loads(args.command.read_text(encoding="utf-8")),
            key=args.key,
            expected_revision=args.expected_revision,
        )
    elif args.legacy_command:
        spec = json.loads(args.legacy_command.read_text(encoding="utf-8"))
        target = legacy_lane(service, args.mode)
        if target.taste_config().mode != args.mode:
            raise ValueError("No ledger or experiment search configured in this mode")
        if spec["operation"] not in {*MODELS, "state", "schema", "get", "sync"}:
            raise ValueError("Unknown ledger or experiment search operation")
        result = target.taste(
            spec["operation"],
            spec.get("payload", {}),
            key=args.key,
            expected_revision=args.expected_revision,
        )
    elif args.record:
        result = exchange_record(
            service, args.mode, json.loads(args.record.read_text(encoding="utf-8"))
        )
    elif args.checkpoint:
        result = checkpoint(service, args.mode)
    elif args.register_evaluation:
        from .scientific_memory import register_evaluation

        if not {"value_feedback", "evaluation"}.intersection(enabled(service, args.mode)):
            raise ValueError("Enable evaluation or value_feedback before registering a report")
        report = json.loads(args.register_evaluation.read_text(encoding="utf-8"))
        result = transact(
            service,
            args.mode,
            "memory",
            "operator.register_evaluation",
            report,
            lambda store: register_evaluation(store, report),
            key=args.key,
            expected_revision=args.expected_revision,
        )
    elif args.search_literature is not None:
        from .scientific_ideas import operator_literature_search, register_literature_receipt

        if "novelty" not in enabled(service, args.mode):
            raise ValueError("Enable novelty in this mode before acquiring a corpus")
        receipt = operator_literature_search(service, args.search_literature, args.max_results)
        result = transact(
            service,
            args.mode,
            "ideas",
            "operator.register_literature",
            receipt,
            lambda store: register_literature_receipt(store, receipt),
            expected_revision=args.expected_revision,
        )
    else:
        result = catalog(service, args.mode, None if args.schema == "*" else args.schema)
    print(json.dumps(result, ensure_ascii=False, indent=2))


# Maintenance


def notices(root):
    rows = []
    for path in (Path(root) / "engineering_maintenance/messages").glob("*.json"):
        try:
            row = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(row, dict):
            rows.append(row)
    return sorted(rows, key=lambda row: (row.get("created_at", 0), row.get("id", "")))


def migrated_steering_ids(root):
    return {row["original_steering_id"] for row in notices(root) if row.get("original_steering_id")}


def migrate_steering(root, identifiers):
    """Reclassify specified engineering messages; preserve original bytes and provenance."""
    from .research_service import ResearchService, put

    service = ResearchService(root)
    migrated = []
    with service.lock():
        directory = service.root / "engineering_maintenance"
        (directory / "messages").mkdir(parents=True, exist_ok=True)
        (directory / "original_steering").mkdir(exist_ok=True)
        for identifier in identifiers:
            if not identifier.startswith("steer_") or Path(identifier).name != identifier:
                raise ValueError("Choose an existing steering identifier")
            source = service.root / "operator_steering/messages" / (identifier + ".json")
            destination = directory / "original_steering" / source.name
            if not source.exists():
                if destination.exists():
                    continue
                raise ValueError("Unknown steering message")
            original = json.loads(source.read_text())
            put(
                directory / "messages" / source.name,
                dict(
                    id="maintenance_" + identifier.removeprefix("steer_"),
                    original_steering_id=identifier,
                    created_at=original["created_at"],
                    reclassified_at=time.time(),
                    author="codex_engineering",
                    kind="engineering_maintenance",
                    message=original["message"],
                    scope=(
                        "Engineering/configuration information only; not a human scientific "
                        "intervention, evidence, or authority to change scientific criteria."
                    ),
                    original_record="engineering_maintenance/original_steering/" + source.name,
                ),
            )
            source.replace(destination)
            migrated.append(identifier)
    return migrated


if __name__ == "__main__":
    main()
