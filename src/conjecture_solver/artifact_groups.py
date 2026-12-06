"""Read-only artifact ownership from recorded directions and subproblem links."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace


def _objects(directory):
    rows = {}
    for path in directory.glob("*.json"):
        if path.is_symlink():
            continue
        try:
            row = json.loads(path.read_text())
            if row.get("id") == path.stem:
                rows[row["id"]] = row
        except (OSError, ValueError, AttributeError):
            continue
    return rows


class ArtifactGroups:
    def __init__(self, root):
        self.root = Path(root)
        self.experiments = _objects(self.root / "experiments")
        self.claims = _objects(self.root / "commitments")
        self.directions, self.problems, self.assignments = {}, {}, {}
        if (self.root / "scientific_harness/active.sqlite").is_file():
            from .scientific_state import Journal

            try:
                _, state = Journal(SimpleNamespace(root=self.root, manifest={}), "active").snapshot(
                    "autonomous_exploration"
                )
                self.directions = state.get("directions", {})
                search = state.get("goal_search", {})
                self.assignments = search.get("assignments", {})
                for revision in search.get("decompositions", []):
                    self.problems.update({p["id"]: p for p in revision.get("subproblems", [])})
            except (OSError, ValueError, sqlite3.Error, KeyError):
                pass
        self.plans = {n["plan"]: key for key, n in self.directions.items() if n.get("plan")}

    @staticmethod
    def special(kind):
        return dict(id=kind, kind=kind, label="", path=[])

    def _problem_path(self, identifier):
        result, seen = [], set()
        while identifier and identifier != "root" and identifier not in seen:
            seen.add(identifier)
            problem = self.problems.get(identifier, {})
            result.append(
                dict(id=identifier, label=str(problem.get("question") or identifier)[:240])
            )
            identifier = problem.get("parent")
        return list(reversed(result))

    def experiment(self, identifier, seen=None):
        seen = set() if seen is None else seen
        if identifier in seen:
            return self.special("unassigned")
        seen.add(identifier)
        record = self.experiments.get(identifier, {})
        claim = self.claims.get(record.get("commitment"), {})
        direction = (
            record.get("research_direction")
            or (claim.get("direction") if claim.get("kind") == "direction" else None)
            or self.plans.get(record.get("plan"))
        )
        if direction:
            node = self.directions.get(direction, {})
            label = str(node.get("question") or node.get("title") or direction)[:240]
            problem = self.assignments.get(direction) or node.get("subproblem")
            path = self._problem_path(problem)
            path.append(dict(id=direction, label=label))
            return dict(
                id="direction:" + direction,
                kind="direction",
                label=label,
                direction=direction,
                subproblem=problem,
                path=path,
            )
        if claim:
            label = str(claim.get("statement") or claim["id"])[:240]
            return dict(
                id="claim:" + claim["id"],
                kind="claim",
                label=label,
                path=[dict(id=claim["id"], label=label)],
            )
        if record.get("parent_experiment"):
            return self.experiment(record["parent_experiment"], seen)
        return self.special("unassigned")

    def artifact(self, path):
        parts = Path(path).parts
        if len(parts) >= 2 and parts[0] in {"experiments", "visualizations"}:
            identifier = parts[1].removesuffix(".json")
            if identifier in self.experiments:
                return self.experiment(identifier), identifier
        return self.special("study"), None
