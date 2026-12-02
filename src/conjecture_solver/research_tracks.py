"""A parallel proof study; no edits to the original falsification controller or ledger.

The child reuses the native research executor, hypothesis review and reporting stack.
It has its own workspace and receipts, uses the original deadline, and exchanges
source-bound evidence only. A supportive intention never earns scientific credit.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path


class TrackService:
    def proof_root(self):
        return self.root / "proof_track"

    def ensure_proof_track(self):
        from .mvp_launch import (
            ProcessIdentity,
            load_supervisor_record,
            process_identity_matches,
            read_process_identity,
        )
        from .research_service import ResearchService, put
        from .scientific_contracts import FreeExplorationConfig
        from .study_launch import NativeStudyRequest, materialize_native, resume_native

        raw = self.manifest.get("free_exploration")
        config = FreeExplorationConfig.model_validate(raw) if raw else None
        if (
            not config
            or config.research_drive != "falsification"
            or not config.parallel_proof.enabled
        ):
            return None
        root = self.proof_root()
        from .global_goal_review import active_plan, reopen_completed_track

        if (root / "research.json").is_file():
            child = ResearchService(root)
            if active_plan(child).get("status") == "retired":
                return dict(status="retired", authority="Global goal review")
            reopen_completed_track(child)
        launch_path = self.root / "study-launch.json"
        if not launch_path.is_file():
            return dict(
                status="unavailable", reason="Native launch contract required for proof track"
            )
        # Short locks protect dispatch idempotency without holding the main study
        # lock during materialization or model calls. No model call occurs here.
        import fcntl

        dispatch = self.root / "proof-track.lock"
        with dispatch.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            identity = load_supervisor_record(root) if root.exists() else None
            if identity and process_identity_matches(identity):
                return dict(status="running", pid=identity.pid)
            dispatch_record = self.root / "proof-track.json"
            if dispatch_record.is_file():
                previous = json.loads(dispatch_record.read_text()).get("process_identity")
                if previous and process_identity_matches(ProcessIdentity.model_validate(previous)):
                    return dict(status="starting", pid=previous["pid"])
            saved_state = root / "supervisor/state.json"
            if saved_state.exists():
                status = json.loads(saved_state.read_text()).get("status")
                if status in {"completed", "budget_exhausted", "cancelled"}:
                    return dict(status=status)
            cutoff = self.manifest.get("finalization_policy", {}).get(
                "compute_deadline", self.manifest["deadline"]
            )
            if cutoff - time.time() < 30:
                return dict(status="no_time", reason="Shared compute deadline reached")
            if (root / "research.json").exists():
                plan = resume_native(root)
            else:
                request = json.loads(launch_path.read_text())["request"]
                proof_config = config.model_dump(mode="json")
                proof_config.update(research_drive="proof", parallel_proof={"enabled": False})
                request.update(
                    global_goal_review={"enabled": False, "interval_seconds": 3600},
                    campaign_id=request["campaign_id"] + "-proof",
                    output_directory=str(root),
                    max_wall_seconds=cutoff - time.time(),
                    free_exploration=proof_config,
                    max_experiment_bytes=config.parallel_proof.max_experiment_bytes,
                    max_total_bytes=config.parallel_proof.max_total_bytes,
                    report_reserve_seconds=min(900, max(30, (cutoff - time.time()) / 5)),
                )
                plan = materialize_native(NativeStudyRequest.model_validate(request))
                child = ResearchService(root)
                files = config.parallel_proof.input_files or [
                    p.name
                    for p in self.work.iterdir()
                    if p.is_file()
                    and not p.is_symlink()
                    and p.suffix.lower()
                    in {".pdf", ".csv", ".npy", ".npz", ".h5", ".hdf5", ".png", ".jpg"}
                ]
                # Text counterparts of supplied literature stay available.
                files += [
                    str(Path(name).with_suffix(".txt"))
                    for name in list(files)
                    if Path(name).suffix.lower() == ".pdf"
                    and (self.work / Path(name).with_suffix(".txt")).is_file()
                ]
                inputs = {}
                for name in dict.fromkeys(files):
                    source = self._source(name)
                    target = child.work / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
                    inputs[name] = hashlib.sha256(target.read_bytes()).hexdigest()
                child_manifest = dict(child.manifest)
                child_manifest["deadline"] = cutoff
                reserve = child_manifest["finalization_policy"]["reserve_seconds"]
                child_manifest["finalization_policy"].update(
                    deadline=cutoff, compute_deadline=cutoff - reserve
                )
                from .scientific_state import Journal

                agenda = Journal(self, "active").snapshot("autonomous_exploration")[1]
                revisions = agenda.get("goal_search", {}).get("decompositions", [])
                main = revisions[0].get("main_proposition") if revisions else None
                child_manifest["proof_parent"] = dict(
                    root=str(self.root),
                    main_proposition=main,
                    hypothesis_sha256=hashlib.sha256(
                        self.manifest["hypothesis"].encode()
                    ).hexdigest(),
                    deadline=self.manifest["deadline"],
                    inputs=inputs,
                )
                put(root / "research.json", child_manifest)
            process = self._spawn_proof(plan)
            owned = read_process_identity(process.pid, plan.argv, run_directory=root)
            put(
                self.root / "proof-track.json",
                dict(
                    root=str(root),
                    pid=process.pid,
                    launched_at=time.time(),
                    process_identity=owned.model_dump(mode="json") if owned else None,
                    deadline=cutoff,
                    drive="proof",
                    original_falsification_changed=False,
                ),
            )
        return self.parallel_proof_status()

    def _spawn_proof(self, plan):
        # Same committed/frozen module path as the original controller.
        env = {k: v for k, v in os.environ.items() if not k.startswith("TASTELEAP_")}
        env.update(PYTHONPATH=str(Path(__file__).resolve().parents[1]), PYTHONDONTWRITEBYTECODE="1")
        with Path(plan.controller_log).open("ab") as log:
            return subprocess.Popen(
                plan.argv,
                cwd=self.root.parent,
                env=env,
                stdout=log,
                stderr=log,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )

    def parallel_proof_status(self):
        from .research_finalization import report_status
        from .research_service import sha

        root = self.proof_root()
        if not (root / "research.json").is_file():
            return None
        manifest = json.loads((root / "research.json").read_text())
        state_path = root / "supervisor/state.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        from .global_goal_review import read

        global_plan = read(root / "global-goal-review" / "active-plan.json", {})
        experiments = []
        for path in sorted((root / "experiments").glob("*.json")):
            record = json.loads(path.read_text())
            experiments.append(
                dict(
                    id=record["id"],
                    reference="proof_" + record["id"],
                    status=record["status"],
                    stage=record.get("stage", "evidence"),
                    binding=record["binding"],
                    receipt=str(path.relative_to(self.root)),
                    receipt_sha256=sha(path),
                    outputs=record["outputs"],
                    artifacts=record.get("artifacts", {}),
                )
            )
        reviews = [json.loads(p.read_text()) for p in sorted((root / "reviews").glob("*.json"))]
        methods = [json.loads(p.read_text()) for p in sorted((root / "methods").glob("*.json"))]
        monitor = hashlib.sha256(str(root).encode()).hexdigest()[:20]
        return dict(
            root=str(root),
            drive="proof",
            status="retired" if global_plan.get("status") == "retired" else state.get(
                "status", "starting"),
            global_plan={k: global_plan[k] for k in ("id", "action", "status") if k in global_plan},
            activity=state.get("activity"),
            last_error=state.get("last_error"),
            deadline=manifest["deadline"],
            remaining_seconds=max(0, manifest["deadline"] - time.time()),
            monitor_url="/monitor?campaign=" + monitor + "&lang=zh-CN",
            experiments=experiments,
            reviews=reviews,
            methods=methods,
            report=report_status(root, manifest),
            usage={k: v for k, v in state.items() if k.startswith("usage_")},
            authority="Independent proof track; foreign receipts are not "
            "original-track experiments "
            "or scientific verdicts. Inspect sources and reviews "
            "before cross-track use",
        )

    def proof_observations(self):
        """Read-only namespaced observations for scoring, never root claim closure."""
        from .research_service import ResearchService, sha

        root = self.proof_root()
        if not (root / "research.json").is_file():
            return {}
        child = ResearchService(root)
        rows = {}
        held = child.global_evidence_holds()
        for record in child._all("experiments"):
            if record["status"] != "succeeded" or record["id"] in held:
                continue
            try:
                workspace = root / "experiments" / record["id"] / "workspace"
                if not record.get("artifacts") or any(
                    sha(workspace / name) != meta["sha256"]
                    for name, meta in record["artifacts"].items()
                ):
                    continue
                source = record["binding"]["source"]
                if sha(workspace / source) != record["binding"]["inputs"][source]:
                    continue
                reference = "proof_" + record["id"]
                rows[reference] = dict(
                    sha256=sha(root / "experiments" / (record["id"] + ".json")),
                    observed_metrics={},
                    authority="Proof-track receipt, separate independent review required",
                )
            except (OSError, KeyError, ValueError):
                continue
        return rows

    def control_proof_track(self, action):
        from .mvp_launch import load_supervisor_record, process_identity_matches
        from .research_service import put

        root = self.proof_root()
        identity = load_supervisor_record(root) if root.exists() else None
        if identity and process_identity_matches(identity):
            if action not in {"pause", "cancel"}:
                raise ValueError("Unknown proof control action")
            (root / "supervisor").mkdir(exist_ok=True)
            put(root / "supervisor/control.json", dict(command=action))
            return True
        return False
