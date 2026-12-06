"""Cache complete monitor projections; invalidate them when their sources change."""

from __future__ import annotations

import copy
import json
import os
import threading
import time
from pathlib import Path

from ..mvp_monitor import MVPRunMonitor, RunPhase

_PRIVATE = frozenset({".git", ".venv", "__pycache__", "node_modules"})
_BULK = frozenset({
    "research", "workspace", "experiments", "supervisor", "report_reviews",
    "helper_results", "helper_workspaces", "capabilities", "visualizations",
    "helpers", "review_objects", "proof_track",
})
_TERMINAL = frozenset({
    RunPhase.COMPLETED, RunPhase.CANCELLED, RunPhase.PROVIDER_FAILED,
    RunPhase.BUDGET_EXHAUSTED,
})


def _stamp(path):
    try:
        stat = path.stat(follow_symlinks=False)
        return (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    except OSError:
        return None


def source_version(root: Path, *, details=False):
    """Watch metadata and displayed files without reading datasets or private builds.

    Directory entries detect additions/removals; file identities also detect in-place
    updates and atomic replacements. No scientific record is written by this cache.
    """
    rows = []

    def scan(path, *, recursive=False, files_only=False):
        rows.append((str(path), _stamp(path)))
        directories = []
        try:
            with os.scandir(path) as entries:
                children = sorted(entries, key=lambda item: item.name)
        except OSError:
            return directories
        for entry in children:
            if entry.name in _PRIVATE or entry.name.endswith((".lock", "-shm")):
                continue
            try:
                directory = entry.is_dir(follow_symlinks=False)
                if directory:
                    directories.append(Path(entry.path))
                if files_only and directory:
                    continue
                rows.append((entry.path, _stamp(entry)))
                if recursive and directory:
                    scan(Path(entry.path), recursive=True)
            except OSError:
                continue
        return directories

    directories = scan(root)
    for directory in sorted(directories):
        if details and directory.name in {
            "research", "workspace", "experiments", "report_reviews",
            "helper_results", "visualizations",
        }:
            scan(directory, recursive=True)
        elif directory.name not in _BULK or directory.name == "experiments":
            nested_directories = scan(directory, files_only=directory.name == "experiments")
            # Review decisions have one extra metadata level. Private helper builds
            # and provider response trees are deliberately outside this inventory.
            if directory.name not in {"experiments", "operator_input"}:
                for nested in nested_directories:
                    if nested.name in {"decisions", "plans", "requests"}:
                        scan(nested)
        elif directory.name == "proof_track" and not directory.is_symlink():
            rows.extend(source_version(directory, details=False))
    # Native supervisors can publish state outside the campaign directory.
    launch = root / "study-launch.json"
    try:
        record = json.loads(launch.read_text())
        state_dir = Path((record.get("state_dir") if isinstance(record, dict) else None)
                         or root / "supervisor")
    except (OSError, ValueError, TypeError):
        state_dir = root / "supervisor"
    state = state_dir / "state.json"
    rows.append((str(state), _stamp(state)))
    if not details:
        # A reviewed report can live in a content-addressed subdirectory.
        try:
            final = json.loads((root / "finalization.json").read_text())
            if not isinstance(final, dict):
                final = {}
            for key in ("report", "source_report", "packet"):
                if isinstance(final.get(key), str):
                    report = root / final[key]
                    if report.resolve().is_relative_to(root):
                        rows.append((str(report), _stamp(report)))
        except (OSError, KeyError, TypeError, ValueError):
            pass
        for report in (root / "research/RESULTS.md", root / "research/research/RESULTS.md"):
            rows.append((str(report), _stamp(report)))
    return tuple(rows)


class CachedRunMonitor(MVPRunMonitor):
    """One lock per run keeps unrelated study requests independent."""

    def __init__(self, root):
        super().__init__(root)
        self.lock = threading.RLock()
        self._projections = {}

    def project(self, key, version, build, *, max_age):
        with self.lock:
            cached = self._projections.get(key)
            if cached and cached[0] == version and time.monotonic() < cached[1]:
                return copy.deepcopy(cached[2])
            value = build()
            self._projections[key] = (version, time.monotonic() + max_age(value), value)
            return copy.deepcopy(value)

    def snapshot(self, *, now=None):
        with self.lock:
            # The legacy transcript cursor already supports incremental reads.
            if now is not None or not (self.root / "research.json").is_file():
                return super().snapshot(now=now)
            return self.project(
                "snapshot", source_version(self.root),
                lambda: super(CachedRunMonitor, self).snapshot(),
                max_age=lambda value: 30 if value.phase in _TERMINAL else 1,
            )
