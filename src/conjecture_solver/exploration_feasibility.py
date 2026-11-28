"""Study inputs and limits available to an independent early-handoff decision."""

import os
from pathlib import Path

from .research_finalization import execution_deadline
from .research_limits import operating_limits
from .research_service import sha

_GENERATED = {"lab.py", "RESEARCH_BRIEF.md", "RESEARCH_GUIDE.md", "RESULTS.md", "DECISION.json"}
_SKIP_DIRS = {"__pycache__", "tool_logs", "node_modules", ".git", ".venv"}


def feasibility_inputs(service, *, referenced_files=()):
    """Fingerprint working materials, including specifically named inputs outside the preview.

    A bounded automatic preview keeps large solver workspaces cheap. A partial list
    cannot establish that an input is absent. Named paths are examined separately.
    """
    root = service.work.resolve()
    inputs, missing, partial = {}, [], False
    named = set()
    for value in referenced_files:
        path = Path(value)
        if (
            not path.parts
            or path.is_absolute()
            or ".." in path.parts
            or any(p.startswith(".") or p in _SKIP_DIRS for p in path.parts)
            or path.name in _GENERATED
        ):
            raise ValueError("Name a study-relative scientific input")
        relative = path.as_posix()
        named.add(relative)
        target = root / path
        if any(
            p.is_symlink() for p in (target, *target.parents) if p != root and root in p.parents
        ):
            raise ValueError(
                "A named feasibility input must stay inside the study without symlinks"
            )
        if target.is_file():
            inputs[relative] = sha(service._source(relative))
        elif not target.exists():
            missing.append(relative)
        else:
            raise ValueError("Name a regular input file")

    examined = 0
    total_bytes = 0
    automatic = []

    def unreadable(_error):
        nonlocal partial
        partial = True

    for directory, folders, filenames in os.walk(root, onerror=unreadable):
        folders[:] = sorted(f for f in folders if not f.startswith(".") and f not in _SKIP_DIRS)
        for filename in sorted(filenames):
            if filename.startswith(".") or filename in _GENERATED or filename.endswith(".pyc"):
                continue
            path = Path(directory) / filename
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                continue
            examined += 1
            if examined > 256:
                partial = True
                break
            try:
                if not path.is_file():
                    continue
                size = path.stat().st_size
                if size > 4 * 1024**2 or total_bytes + size > 16 * 1024**2:
                    partial = True
                    continue
                if relative not in inputs:
                    inputs[relative] = sha(service._source(relative))
                automatic.append(relative)
                total_bytes += size
            except FileNotFoundError:
                partial = True
        if examined > 256:
            break
    manifest = service.manifest
    return dict(
        inputs=inputs,
        automatic_inputs=sorted(automatic),
        missing_referenced_files=sorted(missing),
        preview_incomplete=partial,
        resources=dict(
            capabilities=service.capability_hashes(),
            execution_backend=manifest.get("execution_backend"),
            compute_deadline=execution_deadline(manifest),
            wall_deadline=manifest["deadline"],
            storage_limits=service.storage_limits(),
            storage_policy=service.resource_policy(),
            operating_limits=operating_limits(service.root),
        ),
    )
