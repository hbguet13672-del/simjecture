"""Engineering notices, separate from human scientific steering and evidence."""

from __future__ import annotations

import json
import time
from pathlib import Path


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
            put(directory / "messages" / source.name, dict(
                id="maintenance_" + identifier.removeprefix("steer_"),
                original_steering_id=identifier,
                created_at=original["created_at"], reclassified_at=time.time(),
                author="codex_engineering", kind="engineering_maintenance",
                message=original["message"],
                scope=(
                    "Engineering/configuration information only; not a human scientific "
                    "intervention, evidence, or authority to change scientific criteria."
                ),
                original_record="engineering_maintenance/original_steering/" + source.name,
            ))
            source.replace(destination)
            migrated.append(identifier)
    return migrated
