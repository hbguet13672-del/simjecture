"""Launch the pinned upstream research engine alongside the enhanced workspace."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ORIGINAL_REVISION = "891d5875303ed22fd7496cf41c922bf60e9cc3ba"
ARCHIVE = Path(__file__).with_name("original_workflow") / "v0.8.0.zip"
ARCHIVE_SHA256 = "632dbcfa518c8209ae6d3f214ea3ac1c5437cdcbbfb12c88cb7ecbcfbadccbd8"


def original_source():
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    parent = cache / "simjecture" / "workflows"
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / (ORIGINAL_REVISION + "-" + ARCHIVE_SHA256[:12])
    with (parent / (ORIGINAL_REVISION + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (destination / ".source-sha256").is_file():
            if (destination / ".source-sha256").read_text() == ARCHIVE_SHA256:
                return destination
            raise ValueError("Original workflow cache differs from its pinned source")
        if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Original workflow source archive is damaged")
        with tempfile.TemporaryDirectory(dir=parent) as temporary:
            staging = Path(temporary) / "source"
            staging.mkdir()
            with zipfile.ZipFile(ARCHIVE) as bundle:
                bundle.extractall(staging)
                for member in bundle.infolist():
                    (staging / member.filename).chmod((member.external_attr >> 16) & 0o777)
            (staging / ".source-sha256").write_text(ARCHIVE_SHA256)
            staging.rename(destination)
    return destination


def materialize_original(request, *, resume=False):
    from .mvp_launch import MVPLaunchPlan
    from .study_launch import NativeStudyRequest
    from .study_status import read

    if request.completion_policy == "explore":
        raise ValueError("Original v0.8.0 supports answer or repair completion")
    if request.scientific_taste is not None:
        raise ValueError("Harness and local advisor require the enhanced workflow")
    if request.free_exploration is not None:
        raise ValueError("Goal-constrained free exploration requires the enhanced workflow")
    root = Path(request.output_directory).expanduser().resolve()
    saved = read(root / "study-launch.json")
    if saved and saved.get("workflow_version", "enhanced") != "original":
        raise ValueError("A study's research version is immutable on resume")
    if saved and saved.get("workflow_revision") != ORIGINAL_REVISION:
        raise ValueError("Original workflow revision differs from the saved launch contract")
    original_source()
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "materialize"],
        input=json.dumps(
            dict(
                request=request.model_dump(
                    mode="json",
                    exclude={"workflow_version", "scientific_taste", "free_exploration",
                             "global_goal_review", "workflow_policy", "exploration_structure"},
                ),
                resume=resume,
            )
        ),
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or "Original workflow could not be prepared")
    plan = json.loads(result.stdout)
    frozen_request = NativeStudyRequest.model_validate(
        plan["request"] | {"workflow_version": "original"}
    )
    record_path = root / "study-launch.json"
    record = read(record_path)
    # The upstream request stays in its original schema, so its resume validation
    # and supervisor continue to consume the exact upstream launch contract.
    record.update(workflow_version="original", workflow_revision=ORIGINAL_REVISION)
    plan["argv"] = [sys.executable, str(Path(__file__).resolve()), "run", *plan["argv"][1:]]
    record["argv"] = plan["argv"]
    from .research_service import put

    put(record_path, record)
    return MVPLaunchPlan.model_validate(plan | {"request": frozen_request})


def run_saved_original(campaign, argv):
    """Keep direct CLI operations on an original study in its original engine."""
    record = Path(campaign).expanduser() / "study-launch.json"
    if not record.is_file() or json.loads(record.read_text()).get("workflow_version") != "original":
        return None
    return subprocess.call(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "run",
            "-m",
            "conjecture_solver.study",
            *argv,
        ]
    )


def _main():
    source = original_source()
    os.environ["PYTHONPATH"] = str(source / "src")
    sys.path.insert(0, str(source / "src"))
    if sys.argv[1] == "run":
        os.execv(sys.executable, [sys.executable, "-P", *sys.argv[2:]])
    if sys.argv[1] != "materialize":
        raise ValueError("Unknown original workflow operation")
    from conjecture_solver.study_launch import NativeStudyRequest, materialize_native

    payload = json.load(sys.stdin)
    request = NativeStudyRequest.model_validate(payload["request"])
    plan = materialize_native(request, resume=payload["resume"])
    print(plan.model_dump_json())


if __name__ == "__main__":
    _main()
