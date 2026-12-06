"""Independent, fixed wall-clock global reviews alongside native research."""

from __future__ import annotations

import copy
import os
import signal
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path

from . import global_goal_review as review
from .agent_supervisor import AgentSupervisor, parse_judge_stream


class GlobalReviewSupervision:
    def boundary(self):
        if hasattr(self, "service") and not getattr(self, "_in_global_tick", False):
            self._in_global_tick = True
            try:
                self.global_review_tick()
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                self.diagnostic_error("global_review", error)
            finally:
                self._in_global_tick = False
        boundary = super().boundary()
        if (
            not boundary
            and hasattr(self, "service")
            and self.service.global_plan().get("status") == "retired"
        ):
            return "paused"
        return boundary

    def worker_environment(self):
        return os.environ | {
            "SIMJECTURE_GLOBAL_PLAN_ID": self.service.global_plan().get("id", "none")
        }

    def launch(self, directory, prompt, *, judge=False, director=False):
        if not judge:
            self._worker_global_plan_at_launch = self.service.global_plan().get("id")
        return super().launch(directory, prompt, judge=judge, director=director)

    def global_plan_checkpoint(self):
        return self.service.global_plan().get("id") != getattr(
            self, "_worker_global_plan_at_launch", None
        )

    def global_review_tick(self, *, now=None, background=True):
        """Runs at host boundaries, including worker/provider waits; never a turn counter."""
        from .research_finalization import execution_deadline
        from .research_service import put

        if now is None:
            if time.monotonic() < getattr(self, "_next_global_tick", 0):
                return False
            self._next_global_tick = time.monotonic() + 2
            now = time.time()
        if self.service.manifest.get("proof_parent"):
            return False
        state = review.read(review.folder(self.service) / "state.json", {})
        if not state:
            return False
        pending = getattr(self, "_global_review_pending", None)
        if pending:
            if (
                not state["config"]["enabled"]
                or state["policy_revision"] != pending["body"]["policy_revision"]
            ):
                pending["runner"].cancelled = True
            if pending["future"].done():
                try:
                    rc = pending["future"].result()
                    if self.continue_global_reading(pending, rc):
                        return False
                    self.finish_global_review(pending, rc)
                except Exception as error:
                    from .provider_retry import ProviderFailure

                    deadline = pending["runner"].state.get("deadline")
                    protocol_timeout = False
                    stream = pending["directory"] / "response.json"
                    if stream.is_file():
                        import json

                        for line in stream.read_text(errors="replace").splitlines()[-8:]:
                            with suppress(ValueError):
                                event = json.loads(line)
                                protocol_timeout = protocol_timeout or (
                                    isinstance(event, dict) and event.get("type") == "result"
                                    and event.get("is_error") is True
                                    and event.get("result") == "Agent time budget reached"
                                )
                    expired = deadline is not None and (
                        time.time() >= deadline
                        or (protocol_timeout and time.time() >= deadline - 2)
                    )
                    if (isinstance(error, ProviderFailure) and error.category == "transient"
                            and expired
                            and self.continue_global_reading(pending, 124)):
                        return False
                    self.global_review_error(error, pending)
                self.collect_global_usage(pending)
                self._global_review_pending = None
            return False
        recovery = state.get("pending") or {}
        if recovery.get("status") == "resume_ready":
            directory = Path(recovery.get("active_directory") or recovery["directory"])
            resumed = self.continue_global_reading(dict(
                directory=directory, body=review.read(directory / "packet.json"), runner=None,
                started_at=recovery["started_at"],
            ), 124)
            if not resumed:
                self.global_review_error(ValueError("Global reading recovery is no longer valid"))
            return False
        if state.get("applying_decision"):
            result = review.apply_actions(self.service)
            if result:
                self.event("global_review_actions", decision=result["id"], status=result["status"])
            # Control retries do not suspend the fixed campaign-wide review clock.
            state = review.read(review.folder(self.service) / "state.json", {})
        if (
            not state["config"]["enabled"]
            or getattr(self, "cancelled", False)
            or now >= execution_deadline(self.service.manifest)
            or self.service.campaign_closeout()
        ):
            return False
        period = state["config"]["interval_seconds"]
        slot = max(0, int((now - state["origin"]) // period))
        retry = state.get("stale_retry") or {}
        retrying = (
            retry.get("slot") == slot
            and retry.get("policy_revision") == state["policy_revision"]
            and now >= retry.get("after", float("inf"))
        )
        if slot <= state["last_slot"] and not retrying:
            return False
        directory = self.directory / f"global-review-{slot:05d}-{uuid.uuid4().hex[:8]}"
        directory.mkdir()
        with review.locked(self.service):
            # Operator updates and another host checkpoint cannot duplicate this slot.
            current = review.read(review.folder(self.service) / "state.json")
            if current.get("pending") or current["policy_revision"] != state["policy_revision"]:
                return False
            current["skipped_slots"] = current.get("skipped_slots", 0) + max(
                0, slot - current["last_slot"] - 1
            )
            current["last_slot"] = slot
            current.pop("stale_retry", None)
            current["pending"] = dict(
                directory=str(directory),
                slot=slot,
                policy_revision=current["policy_revision"],
                started_at=now,
                status="running",
            )
            put(review.folder(self.service) / "state.json", current)
        try:
            body = review.packet(self.service, directory, slot, current["policy_revision"])
            put(directory / "packet.json", body)
            if body.get("required_reading"):
                with review.locked(self.service):
                    state = review.read(review.folder(self.service) / "state.json")
                    if (state.get("pending") or {}).get("directory") == str(directory):
                        state["pending"]["required_reading"] = body["required_reading"]
                        put(review.folder(self.service) / "state.json", state)
            args = copy.copy(self.args)
            args.state_dir = directory
            args.turn_seconds = self.review_allowance()
            runner = AgentSupervisor(args)
            runner.required_reading = body.get("required_reading")
            runner.record_review_identity = True
            runner.state["deadline"] = min(
                self.service.manifest["deadline"], time.time() + args.turn_seconds
            )
            runner.launch_deadline = runner.state["deadline"]
            pending = dict(runner=runner, directory=directory, body=body, started_at=now)
            self.event(
                "global_review_started",
                slot=slot,
                directory=str(directory),
                role="global_goal_reviewer",
                concurrent_with_worker=True,
            )
            if not background:
                rc = self.launch_global_reviewer(runner, directory, review.prompt(body))
                try:
                    return self.finish_global_review(pending, rc)
                finally:
                    self.collect_global_usage(pending)
            if getattr(self, "_global_review_executor", None) is None:
                self._global_review_executor = ThreadPoolExecutor(max_workers=1)
            pending["future"] = self._global_review_executor.submit(
                self.launch_global_reviewer, runner, directory, review.prompt(body)
            )
            self._global_review_pending = pending
        except Exception as error:
            self.global_review_error(error, pending)
        return False

    def launch_global_reviewer(self, runner, directory, prompt):
        # Fresh reviewer context and reviewer permissions. No worker cursor is reused.
        if runner.required_reading and self.review_backend() != "builtin":
            raise ValueError("Complete reading needs the built-in auditable review reader")
        return runner.launch(directory, prompt, judge=True)

    def continue_global_reading(self, pending, rc):
        """Resume the same independent reading snapshot after a bounded time slice."""
        from .research_finalization import execution_deadline
        from .research_service import put
        from .review_reading import ReadingGate

        required = pending["body"].get("required_reading")
        if (rc != 124 or not required or getattr(self, "cancelled", False)
                or getattr(pending.get("runner"), "cancelled", False)
                or time.time() >= execution_deadline(self.service.manifest)):
            return False
        gate = ReadingGate(self.root, Path(required["path"]).parent, required["sha256"])
        coverage = gate.status()
        if coverage["complete"] or coverage["blocked_count"]:
            return False
        with review.locked(self.service):
            state = review.read(review.folder(self.service) / "state.json")
            current = state.get("pending") or {}
            active_directory = current.get("active_directory") or current.get("directory")
            if (active_directory != str(pending["directory"])
                    or not state["config"]["enabled"] or current.get("revoked")
                    or state["policy_revision"] != pending["body"]["policy_revision"]):
                return False
            attempt = current.get("reading_attempt", 1) + 1
            directory = self.directory / (
                f"global-review-{current['slot']:05d}-resume-{uuid.uuid4().hex[:8]}"
            )
            directory.mkdir()
            put(directory / "packet.json", pending["body"])
            args = copy.copy(self.args)
            args.state_dir = directory
            args.turn_seconds = self.review_allowance()
            runner = AgentSupervisor(args)
            runner.required_reading = required
            runner.record_review_identity = True
            runner.state["deadline"] = min(
                execution_deadline(self.service.manifest), time.time() + args.turn_seconds
            )
            runner.launch_deadline = runner.state["deadline"]
            state["pending"] = current | dict(
                active_directory=str(directory), status="running", reading_attempt=attempt,
                previous_directory=str(pending["directory"]), required_reading=required,
            )
            put(review.folder(self.service) / "state.json", state)
        if pending.get("runner") is not None:
            self.collect_global_usage(pending)
        next_pending = dict(runner=runner, directory=directory, body=pending["body"],
                            started_at=pending["started_at"])
        if getattr(self, "_global_review_executor", None) is None:
            self._global_review_executor = ThreadPoolExecutor(max_workers=1)
        next_pending["future"] = self._global_review_executor.submit(
            self.launch_global_reviewer, runner, directory, review.prompt(pending["body"])
        )
        self._global_review_pending = next_pending
        self.event("global_review_reading_continued", slot=current["slot"],
                   reading_attempt=attempt, directory=str(directory), coverage=coverage)
        return True

    def finish_global_review(self, pending, rc):
        from .research_service import put

        if rc:
            raise ValueError(f"Global reviewer exited with {rc}")
        verdict = parse_judge_stream(
            pending["directory"] / "response.json", self.review_backend(), allow_readonly_tools=True
        )
        record = review.submit(self.service, pending["body"], verdict)
        if record["status"] == "applying":
            record = review.apply_actions(self.service) or record
        with review.locked(self.service):
            state = review.read(review.folder(self.service) / "state.json")
            state.pop("pending", None)
            state.pop("last_error", None)
            state.pop("stale_retry", None)
            state["last_review_at"] = time.time()
            # Fixed slots already consumed; a slow reviewer never shifts the origin.
            elapsed_slot = max(
                0, int((time.time() - state["origin"]) // state["config"]["interval_seconds"])
            )
            state["skipped_slots"] = state.get("skipped_slots", 0) + max(
                0, elapsed_slot - state["last_slot"]
            )
            state["last_slot"] = max(state["last_slot"], elapsed_slot)
            put(review.folder(self.service) / "state.json", state)
        put(pending["directory"] / "verdict.json", record)
        self.event("global_review_finished", decision=record["id"], status=record["status"])
        if record["decision"] != "continue" and record["status"] != "observed":
            self.state.pop("waiting_for", None)
            self.service.wake_worker("Global goal review supplied concrete next actions")
        self.save()
        return True

    def global_review_error(self, error, pending=None):
        from .research_service import put

        message = str(error)[:1000]
        with review.locked(self.service):
            state = review.read(review.folder(self.service) / "state.json", {})
            state.pop("pending", None)
            state["last_error"] = message
            elapsed = max(
                0, int((time.time() - state["origin"]) // state["config"]["interval_seconds"])
            )
            state["skipped_slots"] = state.get("skipped_slots", 0) + max(
                0, elapsed - state["last_slot"]
            )
            state["last_slot"] = max(state["last_slot"], elapsed)
            if (
                pending
                and message in {
                    "Research structure changed during global review; stale decision",
                    "Cited evidence changed during global review",
                }
                and state.get("config", {}).get("enabled")
                and state["policy_revision"] == pending["body"]["policy_revision"]
                and elapsed == pending["body"]["schedule_slot"]
            ):
                # Never apply a stale plan. Retry with a fresh frozen packet at
                # most twice in this fixed hourly slot, without stopping work.
                retries = state.setdefault("stale_retry_counts", {})
                count = retries.get(str(elapsed), 0)
                if count < 2:
                    retries[str(elapsed)] = count + 1
                    state["stale_retry"] = dict(
                        slot=elapsed, policy_revision=state["policy_revision"],
                        after=time.time() + 30, attempt=count + 1,
                    )
            put(review.folder(self.service) / "state.json", state)
        if pending:
            put(pending["directory"] / "error.json", dict(error=message, at=time.time()))
        self.event("global_review_error", error=message)

    def collect_global_usage(self, pending):
        seen = self.state.setdefault("global_review_usage_collected", [])
        key = pending["directory"].name
        if key in seen:
            return
        role_state = pending["runner"].state
        role_state["usage_roles_by_thread"] = {
            k: "global_reviewer" for k in role_state.get("usage_by_thread", {})
        }
        if not role_state.get("usage_by_thread"):
            role_state.setdefault("usage_unreported_threads", {})[key] = "global_reviewer"
        self.collect_director_usage(pending)
        seen.append(key)
        self.save()

    def recover_global_review(self):
        """Run after acquiring the campaign lock; verify identity before stopping an orphan."""
        from .mvp_launch import ProcessIdentity, process_identity_matches
        from .provider_usage import request_accounting
        from .research_service import put

        if self.service.manifest.get("proof_parent"):
            return
        with review.locked(self.service):
            state = review.read(review.folder(self.service) / "state.json", {})
            pending = state.get("pending")
            if not pending:
                return
            directory = Path(pending.get("active_directory") or pending["directory"]).resolve()
            if directory.parent != self.directory or not directory.name.startswith(
                "global-review-"
            ):
                raise ValueError("Unexpected global reviewer recovery directory")
            raw = review.read(directory / "child_identity.json")
            if raw:
                identity = ProcessIdentity.model_validate(raw)
                if identity.run_directory != str(directory):
                    raise ValueError("Global review process identity has a different directory")
                if process_identity_matches(identity) and os.getpgid(identity.pid) == identity.pid:
                    with suppress(ProcessLookupError):
                        os.killpg(identity.pid, signal.SIGTERM)
                        until = time.monotonic() + 5
                        while process_identity_matches(identity) and time.monotonic() < until:
                            time.sleep(0.05)
                        if process_identity_matches(identity):
                            os.killpg(identity.pid, signal.SIGKILL)
            usage = request_accounting(directory / "response.json")
            if directory.name not in self.state.get("global_review_usage_collected", []):
                if usage:
                    self.state.setdefault("usage_by_thread", {})[directory.name] = usage
                    self.state.setdefault("usage_roles_by_thread", {})[directory.name] = (
                        "global_reviewer"
                    )
                else:
                    self.state.setdefault("usage_unreported_threads", {})[directory.name] = (
                        "global_reviewer"
                    )
                self.state.setdefault("global_review_usage_collected", []).append(directory.name)
            latest = review.read(review.folder(self.service) / "latest.json", {})
            required = pending.get("required_reading")
            if (required and state["config"]["enabled"] and not pending.get("revoked")
                    and state["policy_revision"] == pending["policy_revision"]
                    and not state.get("applying_decision")
                    and latest.get("schedule_slot") != pending["slot"]):
                from .research_finalization import execution_deadline
                from .review_reading import ReadingGate

                coverage = ReadingGate(
                    self.root, Path(required["path"]).parent, required["sha256"]
                ).status()
                if (not coverage["complete"] and not coverage["blocked_count"]
                        and time.time() < execution_deadline(self.service.manifest)):
                    state["pending"]["status"] = "resume_ready"
                    put(review.folder(self.service) / "state.json", state)
                    self.save()
                    return
            if (
                not state.get("applying_decision")
                and not pending.get("revoked")
                and latest.get("schedule_slot") != pending["slot"]
            ):
                state["last_slot"] = min(state["last_slot"], pending["slot"] - 1)
            state.pop("pending", None)
            put(review.folder(self.service) / "state.json", state)
        self.save()

    def stop_global_review(self):
        pending = getattr(self, "_global_review_pending", None)
        if pending:
            pending["runner"].cancelled = True
        executor = getattr(self, "_global_review_executor", None)
        if executor:
            executor.shutdown(wait=True, cancel_futures=True)
        if pending:
            self.collect_global_usage(pending)
            # Leave the durable slot for verified recovery on resume.
        self._global_review_pending = None
        self._global_review_executor = None
