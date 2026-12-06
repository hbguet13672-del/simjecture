"""Optional evidence-linked memory and bounded recovery context for minimal studies.

Worker notes are not adjudications. Host receipts and immutable claim requirements
remain authoritative; the notebook records interpretation without promoting it to fact.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .evidence_paths import evidence_path_parts
from .scientific_data import data_page, recorded_data_bindings, selection_preview


def validate_measurements(metrics, outputs):
    """Validate output references before admitting a measurement-bearing program."""
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError("Declare named measurements")
    for name, spec in metrics.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("A measurement needs a descriptive name and unit if applicable")
        if not isinstance(spec, (tuple, list)) or len(spec) != 2:
            raise ValueError("Declare each measurement as [output filename, field selector]")
        output, path = spec
        if (
            not isinstance(output, str) or output not in outputs
            or not isinstance(path, str)
        ):
            raise ValueError("Measurements must reference declared outputs and field selectors")
        evidence_path_parts(path)


class ResearchNote(BaseModel):
    model_config = ConfigDict(extra="forbid")
    statement: str = Field(min_length=1, max_length=2400)
    kind: Literal["observation", "interpretation", "question", "next_test", "implementation"]
    experiments: list[str] = Field(default_factory=list, max_length=32)
    sources: list[str] = Field(default_factory=list, max_length=8)
    claim: str = "root"
    supersedes: str | None = None
    alternatives: dict[str, str] = Field(default_factory=dict, max_length=8)
    estimated_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)


def shorten(value, length=400):
    if value is None:
        return None
    text = str(value)
    return text if len(text) <= length else text[:length] + "… [abridged]"


class NotebookService:
    def exploration_map(self, nodes=None, **kwargs):
        from .research_diagrams import exploration_map

        return exploration_map(self, nodes, **kwargs)

    def note(self, statement, *, kind="observation", **kwargs):
        """Append a research note; corrections supersede rather than erase history."""
        from .research_service import fingerprint

        body = ResearchNote(statement=statement, kind=kind, **kwargs).model_dump(mode="json")
        if not statement.strip():
            raise ValueError("Note statement cannot be blank")
        if any(len(x) > 2000 for x in body["sources"]):
            raise ValueError("Source references must be compact citations or URLs")
        if any(
            not k.strip() or not v.strip() or len(k) > 200 or len(v) > 1200
            for k, v in body["alternatives"].items()
        ):
            raise ValueError("Alternatives require compact labels and predicted outcomes")
        if body["alternatives"] and kind != "next_test":
            raise ValueError("Discriminating predictions belong to a next_test note")
        if body["claim"] != "root":
            self._read("commitments", body["claim"])
        # Bind references to actual receipt identities, not invented experiment names.
        body["evidence_bindings"] = {}
        for identifier in dict.fromkeys(body["experiments"]):
            experiment = self._read("experiments", identifier)
            body["evidence_bindings"][identifier] = fingerprint(experiment["binding"])
        if body["supersedes"]:
            prior = self._read("notebook", body["supersedes"])
            if prior["claim"] != body["claim"]:
                raise ValueError("A correction cannot silently change its target claim")
        with self.lock():
            return self._save_note(body)

    def _save_note(self, body):
        """Append an already validated note while the caller holds the service lock."""
        from .research_service import fingerprint, put

        identifier = "note_" + fingerprint(body)[:24]
        directory = self.root / "notebook"
        directory.mkdir(exist_ok=True)
        path = directory / (identifier + ".json")
        if not path.exists():
            put(path, dict(id=identifier, created_at=time.time(), authority="worker_note", **body))
        return self._read("notebook", identifier)

    def notes(self, *, limit=20, offset=0, kind=None):
        if (
            not isinstance(limit, int)
            or not 1 <= limit <= 100
            or not isinstance(offset, int)
            or offset < 0
        ):
            raise ValueError("Use limit 1..100 and a nonnegative offset")
        all_notes = sorted(
            self._all("notebook"), key=lambda n: (n["created_at"], n["id"]), reverse=True
        )
        replaced = {n["supersedes"] for n in all_notes if n.get("supersedes")}
        selected = [n for n in all_notes if kind is None or n["kind"] == kind]
        return dict(
            total=len(selected),
            offset=offset,
            notes=[
                dict(n, superseded=n["id"] in replaced) for n in selected[offset : offset + limit]
            ],
        )

    def validate_experiment_context(self, parent_experiment, purpose, plan):
        if purpose not in {
            None,
            "baseline",
            "diagnostic",
            "debug",
            "comparison",
            "validation",
            "timing",
            "parity",
        }:
            raise ValueError("Unknown experiment purpose")
        if parent_experiment:
            self._read("experiments", parent_experiment)
        if plan and self._read("notebook", plan)["kind"] != "next_test":
            raise ValueError("Experiment plan must name a prior next_test note")

    def compare(self, experiments, metrics):
        """Read selected data from verified recorded outputs; never rank scientific truth."""
        from .research_service import sha

        if not experiments or len(set(experiments)) != len(experiments):
            raise ValueError("Compare distinct experiments")
        if not isinstance(metrics, dict) or not metrics:
            raise ValueError("Provide metric names mapped to [output, field selector]")
        for name, spec in metrics.items():
            if not isinstance(name, str) or not isinstance(spec, (list, tuple)) or len(spec) != 2:
                raise ValueError("Each metric must name [output, JSON path]")
            if not all(isinstance(x, str) for x in spec):
                raise ValueError("Output and JSON path must be strings")
        rows = []
        for identifier in experiments:
            r = self._read("experiments", identifier)
            w = self.root / "experiments" / identifier / "workspace"
            values = {}
            for name, (output, path) in metrics.items():
                cell = dict(value=None, status="unavailable", output=output, path=path)
                if r["status"] != "succeeded":
                    cell["reason"] = f"Experiment execution is {r['status']}"
                elif output not in r["outputs"] or output not in r.get("artifacts", {}):
                    cell["reason"] = "Not a recorded declared output"
                else:
                    artifact = w / output
                    meta = r["artifacts"][output]
                    if (
                        not artifact.is_file()
                        or artifact.is_symlink()
                        or artifact.resolve() != w.resolve() / output
                        or sha(artifact) != meta["sha256"]
                    ):
                        raise ValueError("Recorded artifact changed; comparison rejected")
                    cell["sha256"] = meta["sha256"]
                    try:
                        value, info, deferred_size = selection_preview(
                            artifact, path, dependency_bindings=recorded_data_bindings(w, r)
                        )
                        cell.update(value=value, decoding=info,
                                    status="null" if value is None else "available")
                        if value is None and deferred_size is None:
                            cell["reason"] = "Recorded null; do not treat as zero or falsification"
                        if deferred_size is not None:
                            cell.update(value=None, status="available", value_reference=dict(
                                experiment=identifier, output=output, selector=path,
                                reader="lab.read_data", at_least_bytes=deferred_size,
                            ), reason="Selected data available through paged read_data")
                    except (ValueError, KeyError, IndexError, TypeError, UnicodeError,
                            ImportError, OSError) as error:
                        cell["reason"] = str(error)
                values[name] = cell
            rows.append(
                dict(
                    id=identifier,
                    execution=r["status"],
                    stage=r.get("stage", "evidence"),
                    parent_experiment=r.get("parent_experiment"),
                    purpose=r.get("purpose"),
                    source_hash=r["binding"]["inputs"][r["binding"]["source"]],
                    runtime_hash=r["binding"].get("runtime_sha256"),
                    metrics=values,
                )
            )
        return dict(rows=rows, authority="Recorded values; not a scientific adjudication")

    def read_data(self, experiment, output, selector="", *, offset=0, max_bytes=16384,
                  format=None, encoding=None, dtype=None, shape=None, member=None):
        """Read verified data on demand, including arrays and explicit raw representations."""
        from .research_service import sha

        receipt = self._read("experiments", experiment)
        workspace = self.root / "experiments" / experiment / "workspace"
        if output not in receipt["outputs"] or output not in receipt.get("artifacts", {}):
            raise ValueError("Not a recorded declared output")
        path = workspace / output
        digest = receipt["artifacts"][output]["sha256"]
        if (path.is_symlink() or not path.is_file()
                or not path.resolve().is_relative_to(workspace.resolve()) or sha(path) != digest):
            raise ValueError("Recorded artifact changed; reading rejected")
        return dict(data_page(path, selector, offset=offset, max_bytes=max_bytes,
                              format=format, encoding=encoding, dtype=dtype, shape=shape,
                               member=member,
                               dependency_bindings=recorded_data_bindings(workspace, receipt)),
                    experiment=experiment, output=output, sha256=digest)

    def direction_plans(self):
        """Read immutable selected directions without triggering a checkpoint or a new plan."""
        if self.manifest.get("completion_policy") != "explore":
            return {}
        from .scientific_exploration import FAMILY
        from .scientific_state import Journal

        _, state = Journal(self, "active").snapshot(FAMILY)
        return {n["plan"]: n for n in state.get("directions", {}).values() if n.get("plan")}

    def measurement_annotations(self, *, with_provenance=False):
        """Reuse inspected selectors for identical program/input/plan identities, never values."""
        result, origins = {}, {}
        receipts = {r["id"]: r for r in self._all("experiments")}
        for note in self._all("notebook"):
            if note.get("measured_fields"):
                eid = note["experiments"][0]
                result.setdefault(eid, {}).update(note["measured_fields"])
                origins.setdefault(eid, {}).update({k: eid for k in note["measured_fields"]})

        def identity(receipt):
            binding = receipt.get("binding", {})
            if not receipt.get("plan") or not binding.get("inputs"):
                return None
            return json.dumps([
                receipt["plan"], receipt.get("stage"), receipt.get("method"),
                receipt.get("commitment"), binding.get("source"), binding["inputs"],
                binding.get("capability"), binding.get("runtime_sha256"),
            ], sort_keys=True)

        contracts = {}
        for eid, fields in result.items():
            receipt = receipts.get(eid, {})
            key = identity(receipt)
            if key is None or receipt.get("status") != "succeeded":
                continue
            for name, selector in fields.items():
                contracts.setdefault(key, {}).setdefault(name, {}).setdefault(tuple(selector), eid)
        for eid, receipt in receipts.items():
            if receipt["status"] != "succeeded":
                continue
            for name, choices in contracts.get(identity(receipt), {}).items():
                if name in result.get(eid, {}) or len(choices) != 1:
                    continue  # Ambiguous selectors need an explicit measurement for this run.
                selector, source = next(iter(choices.items()))
                if selector[0] in receipt.get("outputs", []):
                    result.setdefault(eid, {})[name] = list(selector)
                    origins.setdefault(eid, {})[name] = source
        return (result, origins) if with_provenance else result

    @staticmethod
    def experiment_measurements(receipt, direction, annotations):
        """Merge prospective and subsequently inspected paths without rewriting old receipts."""
        # A direction can span several programs with different output files.
        metrics = {name: spec for name, spec in (direction or {}).get("metrics", {}).items()
                   if spec[0] in receipt["outputs"]}
        for mapping in (receipt.get("measurements", {}), annotations):
            for name, path in mapping.items():
                if name in metrics and list(metrics[name]) != list(path):
                    raise ValueError("Measurement conflicts with a previously declared field")
                metrics[name] = path
        return metrics

    def measure(self, experiment, metrics):
        """Retain successfully inspected scalar paths as post-execution observations."""
        result = self.compare([experiment], metrics)
        fields = {
            name: list(metrics[name]) for name, cell in result["rows"][0]["metrics"].items()
            if cell["status"] == "available"
        }
        if not fields:
            return result
        with self.lock():
            receipt = self._read("experiments", experiment)
            node = self.direction_plans().get(receipt.get("plan"))
            previous = self.experiment_measurements(
                receipt, node, self.measurement_annotations().get(experiment, {})
            )
            validate_measurements(fields, receipt["outputs"])
            additional = {}
            for name, path in fields.items():
                if name in previous and previous[name] != path:
                    raise ValueError("Measurement conflicts with a previously declared field")
                if name not in previous:
                    additional[name] = path
            if additional:
                from .research_service import fingerprint

                note = ResearchNote(
                    kind="observation", statement="Inspected fields from a recorded output.",
                    experiments=[experiment], claim=receipt.get("commitment") or "root",
                ).model_dump(mode="json")
                self._save_note(dict(
                    note, measured_fields=additional,
                    evidence_bindings={experiment: fingerprint(receipt["binding"])},
                ))
        return result

    def measurement_cells(self, experiment, fields):
        return self.compare([experiment], fields)["rows"][0]["metrics"] if fields else {}

    def recorded_measurements(self, *, limit=None, numeric_only=False):
        """Re-read hashed output fields with their operational definitions and provenance."""
        plans = self.direction_plans()
        annotations, origins = self.measurement_annotations(with_provenance=True)
        receipts = sorted(self._all("experiments"), key=lambda r: (r["created_at"], r["id"]),
                          reverse=True)
        rows = []
        for receipt in receipts:
            if receipt["status"] != "succeeded":
                continue
            node = plans.get(receipt.get("plan"))
            late = annotations.get(receipt["id"], {})
            try:
                fields = self.experiment_measurements(receipt, node, late)
                if not fields:
                    continue
                # compare() bounds the size of an individual read, even when more fields
                # have been explicitly inspected across several calls.
                row = dict(
                    id=receipt["id"], execution=receipt["status"],
                    stage=receipt.get("stage", "evidence"),
                    parent_experiment=receipt.get("parent_experiment"),
                    purpose=receipt.get("purpose"),
                    source_hash=receipt["binding"]["inputs"][receipt["binding"]["source"]],
                    runtime_hash=receipt["binding"].get("runtime_sha256"),
                    metrics=self.measurement_cells(receipt["id"], fields),
                )
                row.update(plan=receipt.get("plan"), direction=(node or {}).get("id"))
                for name, cell in row["metrics"].items():
                    origin = origins.get(receipt["id"], {}).get(name)
                    cell["registration"] = (
                        "shared_post_execution" if origin and origin != receipt["id"]
                        else "post_execution" if name in late else "prospective"
                    )
                    if origin:
                        cell["selector_source_experiment"] = origin
                    definition = (node or {}).get("measurement_definitions", {}).get(name)
                    if definition:
                        cell["definition"] = definition
            except (ValueError, OSError) as exc:
                row = dict(id=receipt["id"], status="unavailable", reason=str(exc))
            if numeric_only and not any(
                cell.get("status") == "available" and type(cell.get("value")) in {int, float}
                for cell in row.get("metrics", {}).values()
            ):
                continue
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
        return rows

    def measurement_context(self):
        """Compact numeric context; the report packet retains each field and artifact hash."""
        rows = []
        for row in self.recorded_measurements(limit=4, numeric_only=True):
            values = {
                name: cell["value"] for name, cell in row.get("metrics", {}).items()
                if cell["status"] == "available" and type(cell["value"]) in {int, float}
            }
            if values:
                rows.append(dict(experiment=row["id"], stage=row["stage"], values=values))
        return rows

    def brief(self, *, max_bytes=16000):
        """Bounded recovery context without code/log duplication or invented summaries."""
        if not isinstance(max_bytes, int) or not 2048 <= max_bytes <= 64000:
            raise ValueError("Brief budget must be 2048..64000 bytes")
        from .research_journal import journal_entries

        snapshot = self.status(compact=True)
        journal = journal_entries(self)
        summaries = sorted(
            (json.loads(p.read_text()) for p in (self.root / "journal/summaries").glob("*.json")),
            key=lambda s: s["created_at"],
            reverse=True,
        )
        experiments = sorted(snapshot["experiments"], key=lambda e: e["created_at"], reverse=True)
        notebook = sorted(
            self._all("notebook"), key=lambda n: (n["created_at"], n["id"]), reverse=True
        )
        replaced = {n["supersedes"] for n in notebook if n.get("supersedes")}
        active = [n for n in notebook if n["id"] not in replaced]
        tested_plans = {e.get("plan") for e in experiments}
        # Preserve unanswered questions and unattempted plans even in a long notebook.
        notes = sorted(
            active,
            key=lambda n: (
                0
                if n["kind"] == "next_test" and n["id"] not in tested_plans
                else 1
                if n["kind"] == "question"
                else 2
            ),
        )
        reviews = sorted(snapshot["reviews"], key=lambda r: r.get("created_at", 0), reverse=True)
        methods = sorted(snapshot["methods"], key=lambda m: m.get("created_at", 0), reverse=True)
        completed = [e for e in experiments if e["status"] not in {"queued", "running"}]

        def anchor(rows):
            if not rows:
                return None
            row = rows[0]
            return {k: row[k] for k in ("id", "status") if k in row}

        brief = dict(
            hypothesis=shorten(self.manifest["hypothesis"], min(900, max_bytes // 16)),
            authority="Worker notes are unreviewed; only independent verdicts accept claims.",
            remaining_seconds=snapshot["remaining_seconds"],
            completed=snapshot["completed"],
            original_disposition=snapshot["original_disposition"],
            scientific_completed=snapshot["scientific_completed"],
            counts=dict(
                experiments=len(experiments),
                notes=len(notebook),
                execution=dict(Counter(e["status"] for e in experiments)),
            ),
            retrieval=dict(
                guide="RESEARCH_GUIDE.md",
                full_ledger="../research_report.json",
                receipts="../experiments/ID.json",
                notebook="lab.notes(limit=20, offset=0)",
            ),
            budget_warning=snapshot["audit"].get("budget_warning"),
            progress=[
                {
                    k: r.get(k)
                    for k in (
                        "id",
                        "experiment",
                        "quantity",
                        "unit",
                        "value",
                        "baseline",
                        "target",
                        "series",
                        "integrity",
                        "target_reached",
                        "estimated_additional_seconds",
                        "exceeds_remaining_budget",
                        "authority",
                        "estimate_note",
                    )
                }
                for r in snapshot.get("progress", [])[-6:]
            ],
            # These small receipt references are never evicted by prose notes.
            current_evidence=dict(
                latest_completed=anchor(completed),
                latest_method=anchor(methods),
                latest_review=anchor(reviews),
            ),
            automatic_journal=[
                {
                    k: e.get(k)
                    for k in (
                        "id",
                        "execution",
                        "source",
                        "args",
                        "implementation",
                        "preceding_attempt_same_entrypoint",
                        "implementation_changed",
                        "explicit_parent",
                        "results",
                        "error",
                        "execution_details",
                        "measured_wall_seconds",
                        "input_mutations",
                    )
                }
                for e in journal[:8]
            ],
            execution_costs=[
                {
                    k: e.get(k)
                    for k in (
                        "id",
                        "source",
                        "runtime_sha256",
                        "args",
                        "stage",
                        "purpose",
                        "measured_wall_seconds",
                    )
                }
                for e in journal
                if e.get("measured_wall_seconds") is not None
            ][:6],
            controller_summaries=[
                dict(authority=s["authority"], notes=s["notes"], packet_sha256=s["packet_sha256"])
                for s in summaries[:2]
            ],
            accepted_claims=[
                dict(id=r["id"], claim=r["claim"], disposition=r["verdict"]["disposition"])
                for r in snapshot["reviews"]
                if (r.get("verdict") or {}).get("decision") == "approved"
            ][:12],
            recent_reviews=[
                dict(
                    id=r["id"],
                    claim=r["claim"],
                    status=r["status"],
                    next_test=shorten((r.get("verdict") or {}).get("next_test"), 500),
                )
                for r in reviews[:8]
            ],
            methods=[{k: m.get(k) for k in ("id", "status", "verdict")} for m in methods[:6]],
            missing_cases=[
                dict(commitment=c["commitment"], missing=c["missing"], planned=c["planned"])
                for c in snapshot["audit"]["coverage"][-12:]
            ],
            notes=[
                {
                    k: n.get(k)
                    for k in (
                        "id",
                        "kind",
                        "statement",
                        "claim",
                        "sources",
                        "experiments",
                        "alternatives",
                        "estimated_seconds",
                    )
                }
                for n in notes[:12]
            ],
            active_experiments=[
                {k: e.get(k) for k in ("id", "status", "stage", "purpose", "parent_experiment")}
                for e in experiments
                if e["status"] in {"queued", "running"}
            ][:12],
            recent_experiments=[
                {
                    k: e.get(k)
                    for k in (
                        "id",
                        "status",
                        "stage",
                        "purpose",
                        "parent_experiment",
                        "plan",
                        "scientific_status",
                        "output_findings",
                    )
                }
                for e in experiments[:12]
            ],
            omitted={},
        )
        for note in brief["notes"]:
            note["statement"] = shorten(note["statement"], 500)
            note["alternatives"] = {
                shorten(k, 100): shorten(v, 180)
                for k, v in list((note.get("alternatives") or {}).items())[:3]
            }
            note["sources"] = [shorten(s, 160) for s in (note.get("sources") or [])[:3]]
            if note["kind"] == "next_test":
                note["attempted_by"] = [
                    e["id"] for e in experiments if e.get("plan") == note["id"]
                ][:8]
                estimate = note.get("estimated_seconds")
                note["estimated_to_fit"] = (
                    estimate + snapshot["audit"]["recommended_review_reserve_seconds"]
                    <= snapshot["remaining_seconds"]
                    if estimate is not None
                    else None
                )
        for key in ("methods",):
            for row in brief[key]:
                if row.get("verdict"):
                    row["verdict"] = {
                        k: shorten(v, 350)
                        for k, v in row["verdict"].items()
                        if k in {"decision", "next_action", "rationale"}
                    }
        taste = self.taste_context(max_bytes=min(2400, max_bytes // 3))
        if taste is not None:
            brief["scientific_taste"] = taste
        from .scientific_state import safe_brief

        harness = safe_brief(self, max_bytes=min(3000, max_bytes // 3))
        if harness:
            brief["scientific_harness"] = harness
        # Drop whole entries, never silently truncate a JSON document or overwrite records.
        priority = (
            "notes",
            "controller_summaries",
            "recent_experiments",
            "automatic_journal",
            "methods",
            "recent_reviews",
            "missing_cases",
            "progress",
            "execution_costs",
            "accepted_claims",
            "active_experiments",
        )

        def removable_section():
            # Remove excess history first, preserving one recent item per evidence
            # category while any less essential history can still be removed.
            for key in priority:
                reserve = 0 if key in {"notes", "controller_summaries"} else 1
                if len(brief[key]) > reserve:
                    return key
            return next((key for key in priority if brief[key]), None)

        totals = dict(
            automatic_journal=len(journal),
            controller_summaries=len(summaries),
            recent_experiments=len(experiments),
            methods=len(snapshot["methods"]),
            recent_reviews=len(snapshot["reviews"]),
            notes=len(notebook),
            missing_cases=len(snapshot["audit"]["coverage"]),
            progress=len(snapshot.get("progress", [])),
            execution_costs=sum(e.get("measured_wall_seconds") is not None for e in journal),
            accepted_claims=sum(
                (r.get("verdict") or {}).get("decision") == "approved" for r in snapshot["reviews"]
            ),
            active_experiments=sum(e["status"] in {"queued", "running"} for e in experiments),
        )
        brief["omitted"] = {
            key: totals.get(key, len(brief[key])) - len(brief[key]) for key in priority
        }
        # Reserve space for omission counts too.
        while len(json.dumps(brief, ensure_ascii=False).encode()) > max_bytes:
            key = removable_section()
            if key is None:
                if "scientific_harness" in brief:
                    brief.pop("scientific_harness")
                    continue
                if "scientific_taste" in brief:
                    brief.pop("scientific_taste")
                    continue
                raise ValueError("Brief header exceeds requested budget")
            brief[key].pop()
            brief["omitted"][key] += 1
        return brief

    def recovery_brief(self, *, max_bytes=16000):
        """Keep context-formatting defects out of the scientific execution loop."""
        if not isinstance(max_bytes, int) or not 2048 <= max_bytes <= 64000:
            raise ValueError("Brief budget must be 2048..64000 bytes")
        try:
            return self.brief(max_bytes=max_bytes)
        except (OSError, ValueError, KeyError, TypeError) as error:
            # Reading primary scientific state must still succeed. Do not replace
            # corrupted receipts or review state with an invented empty campaign.
            snapshot = self.status(compact=True)
            experiments = snapshot["experiments"]
            terminal = sorted(
                (e for e in experiments if e["status"] not in {"queued", "running"}),
                key=lambda e: e["created_at"],
                reverse=True,
            )
            body = dict(
                hypothesis=shorten(self.manifest["hypothesis"], 250),
                authority="Degraded recovery context; only independent verdicts accept claims.",
                remaining_seconds=snapshot["remaining_seconds"],
                completed=snapshot["completed"],
                original_disposition=snapshot["original_disposition"],
                scientific_completed=snapshot["scientific_completed"],
                counts=dict(
                    experiments=len(experiments),
                    execution=dict(Counter(e["status"] for e in experiments)),
                ),
                current_evidence=dict(
                    latest_completed={k: terminal[0][k] for k in ("id", "status")}
                    if terminal
                    else None,
                ),
                active_experiments=[
                    {k: e[k] for k in ("id", "status")}
                    for e in experiments
                    if e["status"] in {"queued", "running"}
                ][:8],
                retrieval=dict(
                    receipts="../experiments/ID.json",
                    full_ledger="../research_report.json",
                    notebook="lab.notes(limit=20, offset=0)",
                    status="lab.status()",
                ),
                context_warning=dict(
                    component="brief",
                    error=shorten(f"{type(error).__name__}: {error}", 240),
                    fallback=True,
                ),
            )
            while len(json.dumps(body, ensure_ascii=False).encode()) > max_bytes:
                if not body["active_experiments"]:
                    raise ValueError("Recovery context exceeds requested budget") from error
                body["active_experiments"].pop()
            return body

    def write_brief(self):
        from .research_service import put

        body = self.brief()
        put(self.root / "research_brief.json", body)
        temp = self.work / ".RESEARCH_BRIEF.tmp"
        temp.write_text(
            "# Current research brief\n\n"
            "Host-generated from receipts and unreviewed worker notes.\n\n```json\n"
            + json.dumps(body, ensure_ascii=False)
            + "\n```\n"
        )
        temp.replace(self.work / "RESEARCH_BRIEF.md")
        return body
