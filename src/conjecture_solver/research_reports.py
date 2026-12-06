"""Independent report requests, separate from scientific claim adjudication."""

from __future__ import annotations

import hashlib
import json
import time


class ReportService:
    def report_record_identity(self):
        from .research_service import fingerprint, sha

        records = {
            kind: [[p.stem, sha(p)] for p in sorted((self.root / kind).glob("*.json"))]
            for kind in ("experiments", "methods", "reviews", "commitments")
        }
        if self.global_plan() or self.global_evidence_holds():
            records["global_goal_plan"] = [
                [self.global_plan().get("id"), fingerprint(self.global_evidence_holds())]
            ]

        annotations = [
            (n["id"], n["measured_fields"])
            for n in self._all("notebook")
            if n.get("measured_fields")
        ]
        if annotations:
            records["inspected_measurements"] = [list(pair) for pair in sorted(annotations)]
        if self.taste_config().extensions.get("progress") == "active":
            from .scientific_state import Journal

            rows = (
                Journal(self, "active").snapshot("cognition")[1].get("knowledge_contributions", {})
            )
            if rows:
                records["knowledge_contributions"] = [
                    [i, fingerprint(r)] for i, r in sorted(rows.items())
                ]
        if proof := self.parallel_proof_status():
            records["parallel_proof"] = [
                [r["reference"], r["receipt_sha256"]]
                for r in proof["experiments"]
                if r["status"] not in {"queued", "running"}
            ]
            # Only material independent decisions, not clocks/progress messages.
            records["parallel_proof_reviews"] = [
                [r["id"], fingerprint(r)]
                for r in proof["reviews"] + proof["methods"]
                if r.get("status") == "resolved"
            ]
            from .research_service import ResearchService

            child = ResearchService(self.proof_root())
            if child.global_evidence_holds():
                records["proof_scientific_holds"] = [[fingerprint(child.global_evidence_holds())]]
        return records

    def exploration_report_current(self, packet):
        """Bind bounded completion to the delivered work, live receipts and operator guidance."""
        from .research_continuation import steering
        from .research_finalization import execution_deadline
        from .research_service import fingerprint
        from .scientific_exploration import pending_exploration_interventions

        if packet.get("review_target"):
            return False  # A scoped assessment cannot close the original investigation.
        identity = packet.get("record_identity", {})
        handoff = self.exploration_handoff_digest()
        messages = steering(self.root)
        pending = pending_exploration_interventions(self)
        at_cutoff = identity.get("unanswered_at_cutoff", [])
        return bool(
            handoff
            and identity.get("exploration_handoff_sha256") == handoff
            and identity.get("records") == self.report_record_identity()
            and (
                "recorded_measurements_sha256" not in identity
                or identity["recorded_measurements_sha256"]
                == fingerprint(self.recorded_measurements())
            )
            and identity.get("steering_ids") == [m["id"] for m in messages]
            and (not pending or time.time() >= execution_deadline(self.manifest))
            and pending == at_cutoff
            and all(m.get("delivered_at") or m["id"] in at_cutoff for m in messages)
            and identity.get("budget_revision") == len(self.manifest.get("budget_extensions", []))
        )

    def explore_revision(self):
        from .scientific_exploration import FAMILY
        from .scientific_state import Journal

        revision, _ = Journal(self, "active").snapshot(FAMILY)
        return revision

    def seal_exploration(self):
        """Publish the terminal handoff under the same lock as steering and budget changes."""
        from .research_service import put

        with self.lock():
            if self.campaign_closeout():
                return True
            delivery = self.explore().get("delivery")
            review = (delivery or {}).get("report_review", {})
            if review.get("status") != "accepted":
                return False
            if any(r["status"] in {"queued", "running"} for r in self._all("experiments")):
                return False
            record = {
                "status": "closed",
                "finished_at": time.time(),
                "reason": "Independent report review accepted the bounded exploration handoff.",
                "report_id": review.get("report_id"),
                "report": review["report"],
                "report_sha256": review["report_sha256"],
                "packet_sha256": review["packet_sha256"],
                "exploration_handoff_sha256": delivery["handoff_sha256"],
                "authority": "Bounded report delivery only; claim reviews are recorded separately.",
            }
            put(self.root / "campaign_closeout.json", record)
            return True

    def campaign_closeout(self):
        path = self.root / "campaign_closeout.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def close_campaign(self, report, *, reason, director_decision):
        """Finish an investigation without accepting or changing a scientific claim.

        Host/director operation; deliberately absent from the worker's lab API.
        The accepted report must describe the current retained scientific record.
        """
        from .research_continuation import steering
        from .research_service import put

        if not isinstance(reason, str) or not 16 <= len(reason.strip()) <= 3000:
            raise ValueError("Campaign closeout needs a concrete reason no useful work remains")
        with self.lock():
            existing = self.campaign_closeout()
            if existing:
                if existing["report_id"] != report:
                    raise ValueError("Campaign already closed with another report")
                return existing
            decision = self._read("director", director_decision)
            if decision.get("decision") != "finish" or decision.get("closeout_report") != report:
                raise ValueError("Campaign closeout requires an explicit director finish decision")
            if self.pending_director_replan():
                raise ValueError("Resolve the pending director replan before finishing")
            if any(not r.get("delivered_at") for r in steering(self.root)):
                raise ValueError("New operator guidance must be considered before finishing")
            for kind in ("experiments", "methods", "reviews", "report_requests"):
                if any(r["status"] in {"queued", "running"} for r in self._all(kind)):
                    raise ValueError(f"Cannot finish with pending {kind}")
            assessment = self.report_assessment_status(report)
            if (
                assessment["status"] != "resolved"
                or assessment.get("assessment", {}).get("decision") != "accepted"
                or not assessment["current_report_unchanged"]
            ):
                raise ValueError("Finishing requires an accepted, unchanged report")
            packet = json.loads((self.root / assessment["packet"]).read_text())
            if packet.get("review_target"):
                raise ValueError("A scoped goal assessment cannot close the whole investigation")
            if packet.get("record_identity", {}).get("records") != self.report_record_identity():
                raise ValueError("Scientific records changed since report assessment")
            if self.manifest.get(
                "completion_policy"
            ) == "explore" and not self.exploration_report_current(packet):
                raise ValueError("Review the current exploration handoff before finishing")
            record = dict(
                status="closed",
                finished_at=time.time(),
                reason=reason.strip(),
                director_decision=director_decision,
                report_id=report,
                report=assessment["report"],
                report_sha256=assessment["report_sha256"],
                packet_sha256=assessment["packet_sha256"],
                authority="Investigation finished; scientific dispositions remain unchanged",
            )
            put(self.root / "campaign_closeout.json", record)
            return record

    def reconcile_report_assessments(self):
        """Recover a queued request already fulfilled by the bound final assessor."""
        from .research_finalization import ReportAssessment
        from .research_service import put, sha

        path = self.root / "finalization.json"
        if not path.exists():
            return
        try:
            final = json.loads(path.read_text())
            if final.get("report_status") not in {"reviewed", "needs_revision"}:
                return
            verdict = ReportAssessment.model_validate(final["assessment"]).model_dump(mode="json")
            for key in ("report", "packet"):
                if not isinstance(final.get(key), str):
                    return
                target = (self.root / final[key]).resolve()
                if not target.is_relative_to(self.root) or sha(target) != final[key + "_sha256"]:
                    return  # A changed snapshot cannot fulfil any request.
        except (OSError, KeyError, ValueError):
            return  # Incomplete historical metadata is not an accepted assessment.
        for record in self._all("report_requests"):
            if (
                record["status"] in {"queued", "running", "failed", "deferred"}
                and record["report_sha256"] == final["report_sha256"]
                and record["packet_sha256"] == final["packet_sha256"]
                and record["report"] == final["report"]
                and record["packet"] == final["packet"]
            ):
                if record.get("error"):
                    record.setdefault("previous_errors", []).append(record.pop("error"))
                record.update(
                    status="resolved",
                    assessment=verdict,
                    resolved_at=final.get("finished_at") or final.get("updated_at"),
                    reviewed_during_finalization=True,
                )
                put(self.root / "report_requests" / (record["id"] + ".json"), record)

    def report_target(self, target):
        if target in (None, "root"):
            return None
        from .scientific_exploration import FAMILY
        from .scientific_state import Journal

        _, state = Journal(self, "active").snapshot(FAMILY)
        revisions = state.get("goal_search", {}).get("decompositions", [])
        goals = revisions[-1]["subproblems"] if revisions else []
        node = next((goal for goal in goals if goal["id"] == target), None)
        if node is None:
            raise ValueError("Unknown report target; select a current decomposition node ID")
        return {"node": node, "decomposition_revision": revisions[-1]["revision"]}

    def freeze_report(self, report="RESULTS.md", *, target=None):
        from .research_service import fingerprint, put, sha

        if (
            isinstance(report, str)
            and report.startswith("research/")
            and not (self.work / report).is_file()
            and (self.work / report.removeprefix("research/")).is_file()
        ):
            report = report.removeprefix("research/")
        review_target = self.report_target(target)
        path = self._source(report)
        if path.stat().st_size > 512 * 1024 or not path.read_text().strip():
            raise ValueError("Supply a nonempty UTF-8 report of at most 512 KiB")
        body = path.read_bytes()
        if self.manifest.get("completion_policy") == "explore":
            from .research_policy import science_first

            if (
                science_first(self)
                and review_target is None
                and not self.exploration_handoff_digest()
            ):
                self.explore(
                    "deliver",
                    dict(
                        summary="Scientific findings, evidence and limitations are recorded in "
                        + str(path.relative_to(self.work))
                        + ".",
                        limitations=[],
                        open_questions=[],
                    ),
                )
            self.explore("checkpoint")
        snapshot = self.status(compact=True)
        # Time and previous report requests cannot create duplicate requests for
        # the same report and scientific record.
        identity = dict(
            report_sha256=hashlib.sha256(body).hexdigest(),
            source_report=str(path.relative_to(self.root)),
            protocol_sha256=self.manifest.get("protocol_sha256"),
            records=self.report_record_identity(),
        )
        if review_target is not None:
            identity["review_target"] = review_target
        if "exploration" in snapshot:
            from .research_continuation import steering
            from .research_finalization import execution_deadline

            identity.update(
                exploration_handoff_sha256=self.exploration_handoff_digest(),
                unanswered_at_cutoff=(
                    snapshot["exploration"]["pending_interventions"]
                    if time.time() >= execution_deadline(self.manifest)
                    else []
                ),
                steering_ids=[m["id"] for m in steering(self.root)],
                budget_revision=len(self.manifest.get("budget_extensions", [])),
            )
        from .review_assets import report_references

        references = report_references(self, body, identity["records"], identity["source_report"])
        identity["report_references_sha256"] = fingerprint(references)
        measurements = self.recorded_measurements()
        if measurements:
            identity["recorded_measurements_sha256"] = fingerprint(measurements)
        contributions = []
        if self.taste_config().extensions.get("progress") == "active":
            from .scientific_state import Journal

            cognition = Journal(self, "active").snapshot("cognition")[1]
            contributions = list(cognition.get("knowledge_contributions", {}).values())
            if contributions:
                identity["knowledge_contributions_sha256"] = fingerprint(contributions)
        identifier = fingerprint(identity)
        directory = self.root / "report_reviews" / identifier
        packet = dict(
            original_hypothesis=self.manifest["hypothesis"],
            operator_protocol=self.manifest.get("operator_protocol"),
            study_root=str(self.root),
            scientific_snapshot=snapshot,
            review_assets=references,
            continuation=self.manifest.get("continuation", {}),
            report=body.decode(),
            report_sha256=identity["report_sha256"],
            source_report=identity["source_report"],
            record_identity=identity,
            scope="Report assessment only; does not approve claims or change evidence stages.",
        )
        if review_target is not None:
            packet["review_target"] = review_target
        if measurements:
            packet["recorded_measurements"] = measurements
        if contributions:
            packet["knowledge_contributions"] = contributions
        with self.lock():
            directory.mkdir(parents=True, exist_ok=True)
            if (directory / "packet.json").exists():
                saved = json.loads((directory / "packet.json").read_text())
                if (
                    saved["record_identity"] != identity
                    or sha(directory / "RESULTS.md") != identity["report_sha256"]
                ):
                    raise ValueError("Frozen report changed; assessment rejected")
                packet = saved
            else:
                (directory / "RESULTS.md").write_bytes(body)
                put(directory / "packet.json", packet)
        return directory, packet

    def assess_report(
        self,
        report="RESULTS.md",
        *,
        reason="Assess the retained scientific findings and limits",
        target=None,
    ):
        from .research_finalization import execution_deadline, report_status
        from .research_service import put, sha

        if not isinstance(reason, str) or not 8 <= len(reason.strip()) <= 2400:
            raise ValueError("Report assessment requires a concrete reason")
        target = None if target == "root" else target
        if time.time() >= self.manifest["deadline"]:
            raise ValueError("Campaign deadline reached")
        frozen, packet = self.freeze_report(report, target=target)
        identifier = "report_" + frozen.name[:24]
        with self.lock():
            directory = self.root / "report_requests"
            directory.mkdir(exist_ok=True)
            path = directory / (identifier + ".json")
            if not path.exists():
                put(
                    path,
                    dict(
                        id=identifier,
                        status="queued",
                        created_at=time.time(),
                        reason=reason.strip(),
                        target=target,
                        report=str((frozen / "RESULTS.md").relative_to(self.root)),
                        source_report=packet["source_report"],
                        packet=str((frozen / "packet.json").relative_to(self.root)),
                        report_sha256=packet["report_sha256"],
                        packet_sha256=sha(frozen / "packet.json"),
                        authority="Report review only; never scientific claim acceptance",
                    ),
                )
            else:
                record = json.loads(path.read_text())
                if record["status"] == "failed" and time.time() < execution_deadline(self.manifest):
                    # Explicit resubmission retries the same frozen report. A
                    # failed reviewer transport must not require editing prose.
                    record.setdefault("previous_errors", []).append({
                        key: record[key] for key in ("resolved_at", "error") if key in record
                    })
                    record.pop("error", None)
                    record.pop("resolved_at", None)
                    record.update(status="queued", reason=reason.strip())
                    put(path, record)
                if record["status"] == "deferred" and time.time() < execution_deadline(
                    self.manifest
                ):
                    final = report_status(self.root, self.manifest)
                    if (
                        final.get("trigger") == "handoff"
                        and final.get("report_status") == "unreviewed"
                    ):
                        # A failed early handoff leaves the ordinary review queue available.
                        # Reuse this exact packet when its author asks for assessment again.
                        record["last_deferral"] = {
                            key: record.pop(key)
                            for key in ("resolved_at", "error")
                            if key in record
                        }
                        record.update(status="queued", reason=reason.strip())
                        put(path, record)
        return self.report_assessment_status(identifier)

    def report_assessment_status(self, identifier):
        from .research_service import sha

        record = self._read("report_requests", identifier)
        for key in ("report", "packet"):
            path = (self.root / record[key]).resolve()
            if not path.is_relative_to(self.root) or sha(path) != record[key + "_sha256"]:
                raise ValueError("Frozen report or packet changed; assessment rejected")
        source = self.root / record.get("source_report", "research/RESULTS.md")
        record["current_report_unchanged"] = (
            source.is_file()
            and not source.is_symlink()
            and source.resolve().is_relative_to(self.work)
            and sha(source) == record["report_sha256"]
        )
        return record
