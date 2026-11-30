"""ExpeL decision trajectories, evidence-conditioned reactivation and paired feedback.

Worker observations and language-model insights remain advisory. Scientific verdicts
are looked up in the existing study service. The store is versioned by its caller's
study transaction and the worker never supplies a trusted evaluation report.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import statistics
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from .harness_evaluation import digest, verify_report
from .research_issues import Identifier, References, TasteModel, Text


class Conditions(TasteModel):
    settings: dict[Identifier, str | float | bool] = Field(default_factory=dict)
    resources: dict[Identifier, float] = Field(default_factory=dict)
    capabilities: list[Identifier] = Field(default_factory=list)

    @model_validator(mode="after")
    def finite(self):
        if any(v < 0 or not math.isfinite(v) for v in self.resources.values()):
            raise ValueError("Resource observations must be finite and nonnegative")
        if any(type(v) is float and not math.isfinite(v) for v in self.settings.values()):
            raise ValueError("Settings must be finite")
        return self


class Predicate(TasteModel):
    settings: dict[Identifier, str | float | bool] = Field(default_factory=dict)
    ranges: dict[Identifier, tuple[float | None, float | None]] = Field(default_factory=dict)
    min_resources: dict[Identifier, float] = Field(default_factory=dict)
    capabilities: list[Identifier] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid(self):
        for lower, upper in self.ranges.values():
            if lower is None and upper is None:
                raise ValueError("Specify at least one range bound")
            if lower is not None and upper is not None and lower > upper:
                raise ValueError("Reversed condition range")
            if any(not math.isfinite(x) for x in (lower, upper) if x is not None):
                raise ValueError("Nonfinite bound")
        if any(not math.isfinite(x) or x < 0 for x in self.min_resources.values()):
            raise ValueError("Resource minimums must be nonnegative and finite")
        return self


def _match(predicate, current):
    """Three-valued conjunction: unknown measurements never enable reactivation."""
    tests = []
    for key, value in predicate["settings"].items():
        observed = current["settings"].get(key)
        tests.append(
            None if observed is None else type(observed) is type(value) and observed == value
        )
    for key, (lo, hi) in predicate["ranges"].items():
        value = current["settings"].get(key)
        tests.append(
            None
            if type(value) not in (int, float)
            else ((lo is None or value >= lo) and (hi is None or value <= hi))
        )
    for key, minimum in predicate["min_resources"].items():
        observed = current["resources"].get(key)
        tests.append(None if observed is None else observed >= minimum)
    tests.extend(cap in current["capabilities"] for cap in predicate["capabilities"])
    return False if False in tests else None if None in tests else True


class Experience(TasteModel):
    id: Identifier
    task_id: Identifier
    partition: Literal["learning", "held_out"] = "learning"
    claim_id: Identifier = "root"
    scenario: Text
    core_proposition: Text
    candidates: dict[Identifier, Text] = Field(min_length=2, max_length=24)
    choice: Identifier
    rationale: Text
    trajectory: list[Text] = Field(min_length=1, max_length=80)
    result: Text
    boundaries: Text
    conditions: Conditions
    applicable_when: Predicate = Field(default_factory=Predicate)
    status: Literal["observed", "proposition_falsified", "conditional_failure", "resource_blocked"]
    failed_when: Predicate = Field(default_factory=Predicate)
    evidence_refs: References = Field(default_factory=list)
    review_ref: Identifier | None = None
    contribution_ref: Identifier | None = None
    failure_kind: Literal["scientific", "implementation"] = "scientific"

    @model_validator(mode="after")
    def valid(self):
        if self.choice not in self.candidates or len(set(self.candidates.values())) != len(
            self.candidates
        ):
            raise ValueError("Record distinct alternatives including the actual choice")
        cond = self.conditions.model_dump()
        if self.status == "conditional_failure":
            failed = self.failed_when.model_dump()
            if not any(failed.values()) or _match(failed, cond) is not True:
                raise ValueError(
                    "Conditional failure needs observed conditions satisfying the failure region"
                )
        if self.status == "resource_blocked":
            req = self.applicable_when.model_dump()
            if not (req["min_resources"] or req["capabilities"]):
                raise ValueError("Specify the missing resource or measurement capability")
            needed = Predicate(
                min_resources=req["min_resources"], capabilities=req["capabilities"]
            ).model_dump()
            if _match(needed, cond) is not False:
                raise ValueError(
                    "Missing measurement capability or insufficient measured resources required"
                )
        if self.status == "proposition_falsified" and not self.review_ref:
            raise ValueError("Falsification requires an independently reviewed claim")
        if self.review_ref and not self.evidence_refs:
            raise ValueError("A review must be linked to its actual experiments")
        if len(set(self.evidence_refs)) != len(self.evidence_refs):
            raise ValueError("Duplicate experimental receipt")
        return self


def _parse(cls, obj):
    # From the tool's JSON contract, including JSON arrays for bounded intervals.
    return cls.model_validate_json(json.dumps(obj, allow_nan=False)).model_dump(mode="json")


def _verdict(row, service):
    if service is not None and row.get("failure_kind") == "implementation" and row["evidence_refs"]:
        receipts = [service._taste_reference("experiments", e) for e in row["evidence_refs"]]
        if all(r["status"] == "failed" for r in receipts) and row["status"] != "proposition_falsified":
            return dict(outcome="failure", source=dict(kind="host_execution_failure", scope="Implementation only; no scientific falsification"))
    if service is not None and row.get("contribution_ref") and not row["review_ref"]:
        from .harness_science import contribution_projection
        from .research_harness import Journal

        cognition = Journal(service, getattr(service, "lane", "active")).snapshot("cognition")[1]
        approved, _, _ = contribution_projection(service, cognition)
        scoped = approved.get(row["contribution_ref"])
        if scoped and set(row["evidence_refs"]) <= set(scoped["experiments"]) and row["status"] != "proposition_falsified":
            return dict(outcome="success", source=dict(kind="reviewed_scoped_contribution", contribution=scoped["id"],
                                                       scope=scoped["scope"], review=scoped["authority"]))
    if not row["review_ref"]:
        return dict(outcome="pending", source=None)
    if service is None:
        raise ValueError("A live study review is required for reviewed experience")
    service._taste_claim(row["claim_id"])
    service._taste_evidence(row["evidence_refs"], qualified=True, claim=row["claim_id"])
    source = service._taste_reference("reviews", row["review_ref"])
    if (
        source.get("claim") != row["claim_id"]
        or source.get("status") != "resolved"
        or not set(row["evidence_refs"]).issubset(source.get("experiments", []))
    ):
        raise ValueError("Review is unresolved or does not cover this claim and its experiments")
    verdict = source["verdict"]
    if verdict["decision"] not in ("approved", "needs_revision"):
        raise ValueError("Unsupported review decision")
    if row["status"] == "proposition_falsified" and (
        verdict["decision"] != "approved" or verdict["disposition"] != "falsified"
    ):
        raise ValueError("Only an independently accepted falsification can retire a proposition")
    return dict(
        outcome="success" if verdict["decision"] == "approved" else "failure",
        source=dict(
            review=row["review_ref"],
            decision=verdict["decision"],
            disposition=verdict["disposition"],
            rationale=verdict["rationale"],
        ),
    )


def refresh_verdicts(store, service):
    """Refresh derived authority without rewriting frozen choices or historic banks."""
    if service is None:
        return
    for row in store.get("experiences", {}).values():
        try:
            verdict = _verdict(row, service)
            row.pop("evidence_error", None)
        except (OSError, ValueError, KeyError) as exc:
            verdict = dict(outcome="pending", source=None)
            row["evidence_error"] = str(exc)[:1000]
        row.update(verdict)


def record_experience(store, experience, *, service=None):
    row = _parse(Experience, experience)
    verdict = _verdict(row, service)
    entry = {**row, **verdict}
    records = store.get("experiences", {})
    prior = records.get(row["id"])
    if row["id"].startswith("prior-"):
        raise ValueError("Reserved historical memory ID")
    if row["id"] in store.get("insights", {}):
        raise ValueError("An insight already uses this memory ID")
    entry["provenance"] = {"registration": "retrospective"}
    if row["id"] in store.get("precommits", {}):
        raise ValueError("Use complete for a prospectively registered decision")
    if prior and prior != entry:
        mutable = {
            "review_ref",
            "evidence_refs",
            "outcome",
            "source",
            "result",
            "status",
            "failed_when",
            "trajectory",
            "contribution_ref",
            "failure_kind",
        }
        extends_trace = entry["trajectory"][: len(prior["trajectory"])] == prior["trajectory"]
        if (
            prior["outcome"] != "pending"
            or not (row["review_ref"] or row.get("contribution_ref"))
            or not extends_trace
            or any(prior[k] != entry[k] for k in prior if k not in mutable)
        ):
            raise ValueError("An experience ID already identifies a different trajectory")
    store.setdefault("experiences", {})[row["id"]] = entry
    return copy.deepcopy(entry)


class ProspectiveDecision(TasteModel):
    id: Identifier
    task_id: Identifier
    partition: Literal["learning", "held_out"] = "learning"
    claim_id: Identifier = "root"
    scenario: Text
    core_proposition: Text
    candidates: dict[Identifier, Text] = Field(min_length=2, max_length=24)
    choice: Identifier
    rationale: Text
    boundaries: Text
    conditions: Conditions
    applicable_when: Predicate = Field(default_factory=Predicate)


class Completion(TasteModel):
    trajectory: list[Text] = Field(min_length=1, max_length=80)
    result: Text
    status: Literal["observed", "proposition_falsified", "conditional_failure", "resource_blocked"]
    failed_when: Predicate = Field(default_factory=Predicate)
    evidence_refs: References = Field(default_factory=list)
    review_ref: Identifier | None = None
    contribution_ref: Identifier | None = None
    failure_kind: Literal["scientific", "implementation"] = "scientific"


def precommit(store, decision, service):
    if service is None:
        raise ValueError("Prospective registration requires the live study journal")
    row = _parse(ProspectiveDecision, decision)
    key = row["id"]
    prior = store.get("precommits", {}).get(key)
    if prior:
        if prior["decision"] != row:
            raise ValueError("The actual choice and decision state are frozen")
        return copy.deepcopy(prior)
    if (
        key in store.get("experiences", {})
        or key in store.get("insights", {})
        or key.startswith("prior-")
        or row["choice"] not in row["candidates"]
        or len(set(row["candidates"].values())) != len(row["candidates"])
    ):
        raise ValueError("A fresh decision ID and distinct candidate options are required")
    service._taste_claim(row["claim_id"])
    checkpoint = dict(
        decision=row,
        prior_experiments=sorted(r["id"] for r in service._all("experiments")),
        prior_reviews=sorted(r["id"] for r in service._all("reviews")),
    )
    checkpoint["digest"] = digest(checkpoint)
    store.setdefault("precommits", {})[key] = checkpoint
    return copy.deepcopy(checkpoint)


def complete(store, key, completion, service):
    checkpoint = store.get("precommits", {}).get(key)
    if checkpoint is None:
        raise ValueError("Register the choice before completing its trajectory")
    outcome = _parse(Completion, completion)
    if set(outcome["evidence_refs"]).intersection(checkpoint["prior_experiments"]) or (
        outcome["review_ref"] and outcome["review_ref"] in checkpoint["prior_reviews"]
    ):
        raise ValueError(
            "A prospectively attributed outcome must use new experiment and review receipts"
        )
    row = _parse(Experience, {**checkpoint["decision"], **outcome})
    if not row["review_ref"] and row["status"] == "proposition_falsified":
        raise ValueError("Falsification requires an independent review")
    verdict = _verdict(row, service)
    entry = dict(
        row,
        **verdict,
        provenance={"registration": "prospective", "checkpoint": checkpoint["digest"]},
    )
    prior = store.get("experiences", {}).get(key)
    if (
        prior
        and prior != entry
        and (
            prior["outcome"] != "pending"
            or not (row["review_ref"] or row.get("contribution_ref"))
            or prior["trajectory"] != row["trajectory"][: len(prior["trajectory"])]
        )
    ):
        raise ValueError("An existing completion may only acquire a review and append observations")
    store.setdefault("experiences", {})[key] = entry
    return copy.deepcopy(entry)


def extraction_batches(store, group_size=4, seed=0):
    """Same-task success/failure contrasts, plus disjoint cross-task successful groups."""
    if type(group_size) is not int or group_size < 2:
        raise ValueError("Sample at least two distinct tasks for cross-task extraction")
    tasks = defaultdict(lambda: defaultdict(list))
    for row in sorted(store.get("experiences", {}).values(), key=lambda r: r["id"]):
        if row.get("partition", "learning") == "learning" and row["outcome"] in (
            "success",
            "failure",
        ):
            tasks[row["task_id"]][row["outcome"]].append(row["id"])
    groups = []

    def add(kind, ids):
        groups.append(dict(id=digest([kind, sorted(ids)]), kind=kind, trajectories=ids))

    rng = random.Random(seed)
    pools = []
    for task in sorted(tasks):
        rows = tasks[task]
        for good in rows["success"]:
            for bad in rows["failure"]:
                add("same_task_contrast", [good, bad])
        successful = list(rows["success"])
        rng.shuffle(successful)
        if successful:
            pools.append(successful)
    while sum(bool(pool) for pool in pools) >= 2:
        available = [pool for pool in pools if pool]
        rng.shuffle(available)
        for i in range(0, len(available) - 1, group_size):
            chunk = available[i : i + group_size]
            if len(chunk) >= 2:
                add("cross_task_successes", [pool.pop() for pool in chunk])
    return groups


def _batch(store, batch_id):
    for item in extraction_batches(store):
        if item["id"] == batch_id:
            return item
    raise ValueError("Unknown extraction batch")


def extraction_prompt(store, batch):
    return dict(
        instructions=(
            "Compare a success with a failure on the same task, or infer common decision practices "
            "across successful tasks. Ground each insight in the actual "
            "choice, alternatives, measured "
            "result and applicability boundaries. Return ADD, EDIT, UPVOTE "
            "or DOWNVOTE operations on "
            "the current insight bank. Cite the supplied trajectory IDs. "
            "Abstain if evidence is inadequate."
        ),
        batch=batch,
        trajectories=[store["experiences"][i] for i in batch["trajectories"]],
        insights={k: v for k, v in store.get("insights", {}).items() if v["importance"] > 0},
    )


class Operation(TasteModel):
    op: Literal["ADD", "EDIT", "UPVOTE", "DOWNVOTE"]
    id: Identifier
    text: Text | None = None
    reason: Text


def apply_operations(store, batch, operations):
    batch = _batch(store, batch["id"])
    ops = [_parse(Operation, op) for op in operations]
    if len({x["id"] for x in ops}) != len(ops):
        raise ValueError("Only one operator per insight and extraction batch")
    committed = store.get("extractions", {}).get(batch["id"])
    if committed:
        if committed["operations"] != ops:
            raise ValueError("This frozen extraction batch was already consumed")
        return copy.deepcopy(committed)
    insights = copy.deepcopy(store.get("insights", {}))
    for op in ops:
        key, verb = op["id"], op["op"]
        row = insights.get(key)
        if verb == "ADD":
            if (
                key.startswith("prior-")
                or key in store.get("experiences", {})
                or (row and row["importance"] > 0)
                or not op["text"]
            ):
                raise ValueError("ADD requires a new insight ID and text")
            row = dict(id=key, text=op["text"], importance=2, sources=[], history=[])
            insights[key] = row
        else:
            if not row or row["importance"] <= 0:
                raise ValueError("EDIT and votes require a retained insight")
            if verb == "EDIT":
                if not op["text"]:
                    raise ValueError("EDIT requires replacement text")
                row["text"] = op["text"]
            row["importance"] += -1 if verb == "DOWNVOTE" else 1
        row["sources"] = sorted(set(row["sources"]) | set(batch["trajectories"]))
        row["history"].append({**op, "batch": batch["id"]})
    result = dict(batch=batch["id"], operations=ops, trajectory_ids=batch["trajectories"])
    store["insights"] = insights
    store.setdefault("extractions", {})[batch["id"]] = result
    return copy.deepcopy(result)


def _eligible(row, conditions):
    if row.get("partition", "learning") != "learning" or row["status"] == "proposition_falsified":
        return False
    if _match(row["applicable_when"], conditions) is not True:
        return False
    return row["status"] != "conditional_failure" or _match(row["failed_when"], conditions) is False


def reactivate(store, previous, current):
    old, new = _parse(Conditions, previous), _parse(Conditions, current)
    result = []
    for row in _pool(store, "experiences").values():
        if row["status"] not in ("conditional_failure", "resource_blocked"):
            continue
        if _eligible(row, old) or not _eligible(row, new):
            continue
        key = digest([row["id"], old, new])
        entry = dict(
            id=key,
            experience=row["id"],
            core_proposition=row["core_proposition"],
            from_conditions=old,
            to_conditions=new,
            status="eligible_for_retest",
            reason=row["status"],
            qualification="Subject to a new experiment and independent review.",
        )
        store.setdefault("reactivations", {})[key] = entry
        result.append(entry)
    return result


_MODEL_SHA = "aa5c27172d77bbd1cbae3628cbac4b26d7c12adabff25d2d4285d0f29159b237"
_TOKENIZER_SHA = "b8be2c30ba5dd723a6d5ee26d013da103d5408d92ddcb23747622f9e48f1d842"


@lru_cache(maxsize=1)
def _mpnet(path):
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    root = Path(path)
    for name, sha in (("model.onnx", _MODEL_SHA), ("tokenizer.json", _TOKENIZER_SHA)):
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                raise ValueError(f"Unexpected ExpeL encoder asset: {name}")
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=384)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"), pad_token="<pad>")
    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(
        str(root / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
    )

    def encode(texts):
        vectors = []
        for i in range(0, len(texts), 8):
            items = tokenizer.encode_batch(texts[i : i + 8])
            mask = np.asarray([r.attention_mask for r in items], dtype="int64")
            ids = np.asarray([r.ids for r in items], dtype="int64")
            states = session.run(["last_hidden_state"], {"input_ids": ids, "attention_mask": mask})[
                0
            ]
            means = (states * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None]
            vectors.extend((means / np.linalg.norm(means, axis=1)[:, None]).tolist())
        return vectors

    return encode


class Query(TasteModel):
    scenario: Text
    conditions: Conditions


def _priority(store, key):
    values = list(store.get("credits", {}).get(key, {}).values())
    for bank in store.get("prior_banks", {}).values():
        values.extend(bank.get("credits", {}).get(key, {}).values())
    # A legacy zero-gain penalty cannot propagate from a saturated local pilot.
    transferable = [
        v
        for v in values
        if v.get("policy_version") == 2
        or v.get("knowledge_gain", {}).get("interval95") != [0.0, 0.0]
    ]
    return statistics.mean(v["priority_change"] for v in transferable) if transferable else 0.0


def recall(store, query, k=3, embed=None, *, use_feedback=True):
    query = _parse(Query, query)
    if type(k) is not int or not 1 <= k <= 32:
        raise ValueError("k must be between 1 and 32")
    records = _pool(store, "experiences")
    rows = [
        r
        for r in records.values()
        if r["outcome"] == "success" and _eligible(r, query["conditions"])
    ]
    valid_sources = {r["id"] for r in records.values() if r["outcome"] in {"success", "failure"}}
    applicable = {r["id"] for r in records.values() if r["id"] in valid_sources and _eligible(r, query["conditions"])}
    rules = [
        r
        for r in _pool(store, "insights").values()
        if r["importance"] > 0 and set(r["sources"]) <= valid_sources and applicable.intersection(r["sources"])
    ]
    ranked_rules = sorted(
        rules,
        key=lambda r: (
            -(_priority(store, r["id"]) if use_feedback else 0),
            -r["importance"],
            r["id"],
        ),
    )
    if not rows:
        return dict(trajectories=[], insights=ranked_rules, encoding="empty eligible success pool")
    if embed is None:
        path = Path(
            os.environ.get(
                "SIMJECTURE_EXPEL_ENCODER",
                Path.home() / ".local/share/simjecture/models/expel-mpnet",
            )
        )
        if not (path / "model.onnx").is_file() or not (path / "tokenizer.json").is_file():
            raise ValueError(
                "Install the pinned ExpeL encoder under "
                "~/.local/share/simjecture/models/expel-mpnet "
                "or configure SIMJECTURE_EXPEL_ENCODER"
            )
        embed = _mpnet(str(path))
    vectors = embed([query["scenario"]] + [r["scenario"] for r in rows])
    if len(vectors) != len(rows) + 1 or not len(vectors[0]):
        raise ValueError("Embedding cardinality mismatch")
    if any(len(v) != len(vectors[0]) or any(not math.isfinite(x) for x in v) for v in vectors):
        raise ValueError("Invalid embedding vectors")
    scored = []
    for row, vector in zip(rows, vectors[1:], strict=True):
        similarity = sum(a * b for a, b in zip(vectors[0], vector, strict=True))
        priority = _priority(store, row["id"]) if use_feedback else 0
        scored.append(
            dict(
                experience=row,
                similarity=similarity,
                feedback=priority,
                score=similarity + priority,
            )
        )
    # Feedback only reranks a semantic shortlist; a high historical gain cannot
    # cause an unrelated trajectory to displace the entire relevant pool.
    nearest = sorted(scored, key=lambda x: (-x["similarity"], x["experience"]["id"]))[: 4 * k]
    ordered = sorted(nearest, key=lambda x: (-x["score"], x["experience"]["id"]))
    return copy.deepcopy(
        dict(
            trajectories=ordered[:k],
            insights=ranked_rules,
            encoding="semantic inner product; bounded paired feedback if enabled",
        )
    )


def register_evaluation(store, report):
    """Owner-side registration ONLY. The owner authenticates executor/review provenance.

    An unkeyed report hash is an integrity check, not an identity credential.
    This function is deliberately absent from the worker command registry.
    """
    report_id = verify_report(report)
    store.setdefault("owner_evaluations", {})[report_id] = copy.deepcopy(report)
    return report_id


def memory_digest(store, target):
    """Stable content identity for an idea or rule as it existed at preregistration."""
    row = _pool(store, "experiences").get(target)
    if row:
        return digest(
            dict(
                kind="decision",
                core=row["core_proposition"],
                alternatives=row["candidates"],
                choice=row["choice"],
                rationale=row["rationale"],
                scope=row["applicable_when"],
            )
        )
    insight = _pool(store, "insights").get(target)
    if insight:
        return digest(dict(kind="insight", text=insight["text"], sources=insight["sources"]))
    raise ValueError("Unknown memory target")


def apply_feedback(store, report_id):
    report = store.get("owner_evaluations", {}).get(report_id)
    if report is None:
        raise ValueError("Feedback needs an owner-registered independent evaluation")
    if report["plan"]["kind"] != "research":
        raise ValueError("Demonstration results cannot change scientific memory priority")
    if report_id in store.get("applied_reports", {}):
        return copy.deepcopy(store["applied_reports"][report_id])
    delta, credits = [], copy.deepcopy(store.get("credits", {}))
    plan = report["plan"]
    for contrast in report["contrasts"]:
        target = contrast.get("memory_target")
        if not target:
            continue
        if target not in _pool(store, "experiences") and target not in _pool(store, "insights"):
            raise ValueError("Contrast has no corresponding historical decision or insight")
        policy = plan["arms"][contrast["treatment"]][contrast["changes"][0]]
        if policy["content_sha256"] != memory_digest(store, target):
            raise ValueError(
                "The tested treatment differs from the current idea or insight revision"
            )
        partition = contrast["partitions"].get("development")
        if not partition:
            continue
        stats = partition["metrics"]["knowledge_gain"]
        if stats["task_count"] < 2:
            continue
        # Bound the change in retrieval score using a conservative endpoint.
        # A precisely zero return incurs a small retention penalty; wide intervals
        # crossing zero trigger no update. Original trajectories remain auditable.
        lo, hi = stats["interval95"]
        cases = [c for c in plan["cases"] if c["split"] == "development"]
        scale = statistics.mean(sum(c["rubric"]["claims"].values()) for c in cases)
        change = lo / scale if lo > 0 else hi / scale if hi < 0 else -0.05 if lo == hi == 0 else 0.0
        subset = {c["id"]: c for c in cases}
        eligible = [
            r
            for r in report["runs"]
            if r["case"] in subset and r["arm"] in (contrast["baseline"], contrast["treatment"])
        ]

        def ceiling(row, cases_by_id=subset):
            rubric = cases_by_id[row["case"]]["rubric"]
            maximum = sum(v for k, v in rubric["claims"].items() if k not in rubric["known"])
            return row["metrics"]["knowledge_gain"] >= maximum

        saturated = all(ceiling(r) for r in eligible)
        small = stats["task_count"] < 5
        # A ceiling prevents detection of positive gain; a small all-tie pilot
        # provides little power. Neither supports a transferable pruning penalty.
        if saturated or (small and lo == hi == 0):
            change = 0.0
        change = max(-0.25, min(0.25, change))
        # Prevent overlapping tasks/seeds reused by another report from voting twice.
        block_ids = {
            digest(
                [
                    c["state"],
                    s,
                    plan["controls"],
                    plan["arms"][contrast["baseline"]],
                    plan["arms"][contrast["treatment"]],
                ]
            )
            for c in cases
            for s in plan["seeds"]
        }
        bucket = credits.setdefault(target, {})
        if any(block_ids.intersection(v["blocks"]) for v in bucket.values()):
            raise ValueError("Previously credited matched runs cannot be reused")
        entry = dict(
            report=report_id,
            contrast=contrast["id"],
            target=target,
            blocks=sorted(block_ids),
            knowledge_gain=stats,
            priority_change=change,
            policy_version=2,
            observed_ceiling=saturated,
            few_independent_tasks=small,
        )
        bucket[digest([report_id, contrast["id"]])] = entry
        delta.append(entry)
    store["credits"] = credits
    store.setdefault("applied_reports", {})[report_id] = dict(report_id=report_id, updates=delta)
    return copy.deepcopy(store["applied_reports"][report_id])


_EXAMPLE = dict(
    id="angle-study",
    task_id="oscillator",
    scenario="Measure amplitude dependence of period",
    core_proposition="Larger oscillation amplitude increases period.",
    candidates={
        "sweep": "Time two separated amplitudes with replicates",
        "repeat": "Repeat a small angle",
    },
    choice="sweep",
    rationale="Separate period predictions with a matched reference",
    trajectory=["Proposed a paired measurement", "Timed two oscillations"],
    result="Pending review",
    boundaries="Planar oscillations in the measured range",
    conditions={"settings": {"rig": "bench"}},
    status="observed",
)

_OPERATIONS = {
    "experience": {
        "record": dict(required=["experience"], example={"experience": _EXAMPLE}),
        "precommit": dict(
            required=["decision"],
            example={
                "decision": {
                    k: v for k, v in _EXAMPLE.items() if k in ProspectiveDecision.model_fields
                }
            },
        ),
        "complete": dict(
            required=["id", "completion"],
            example={
                "id": "angle-study",
                "completion": {
                    "trajectory": ["Timed the two preregistered amplitudes."],
                    "result": "See approved verdict",
                    "status": "observed",
                    "evidence_refs": ["experiment-id"],
                    "review_ref": "review-id",
                },
            },
        ),
        "batches": dict(required=[], example={}),
        "identity": dict(required=["id"], example={"id": "angle-study"}),
        "prompt": dict(required=["batch_id"], example={"batch_id": "<ID returned by batches>"}),
        "extract": dict(
            required=["batch_id", "operations"],
            example={
                "batch_id": "<ID returned by batches>",
                "operations": [
                    dict(
                        op="ADD",
                        id="matched-reference",
                        text="Repeat the reference condition.",
                        reason="Both accepted trajectories used a matched reference.",
                    )
                ],
            },
        ),
        "recall": dict(
            required=["query"],
            example={
                "query": {
                    "scenario": "Time a pendulum under contrasting amplitudes",
                    "conditions": {"settings": {"rig": "bench"}},
                },
                "k": 3,
            },
        ),
    },
    "reactivation": {
        "scan": dict(
            required=["previous", "current"],
            example={
                "previous": {"resources": {"samples": 2}, "capabilities": []},
                "current": {"resources": {"samples": 10}, "capabilities": ["timing"]},
            },
        )
    },
    "value_feedback": {
        "apply": dict(required=["report_id"], example={"report_id": "<owner-registered SHA256>"})
    },
    "evaluation": {
        "reports": dict(required=[], example={}),
        "summary": dict(required=["report_id"], example={"report_id": "<owner-registered SHA256>"}),
    },
}


def memory_schema(module):
    result = dict(module=module, actions=copy.deepcopy(_OPERATIONS[module]))
    if module == "experience":
        result["contracts"] = dict(
            experience=Experience.model_json_schema(),
            decision=ProspectiveDecision.model_json_schema(),
            completion=Completion.model_json_schema(),
            query=Query.model_json_schema(),
            operation=Operation.model_json_schema(),
        )
    if module == "reactivation":
        result["contracts"] = dict(conditions=Conditions.model_json_schema())
    if module == "evaluation":
        result["owner_entrypoint"] = (
            "harness_evaluation.evaluate(plan, execute, review); "
            "harness_memory.register_evaluation(store, report)"
        )
    return result


def memory_command(module, action, payload, store, *, service=None):
    if action not in _OPERATIONS.get(module, {}):
        raise ValueError(f"Unknown {module} action {action}")
    required = set(_OPERATIONS[module][action]["required"])
    allowed = required | ({"k"} if action == "recall" else set())
    if set(payload) - allowed or required - set(payload):
        raise ValueError(
            f"Invalid {action} arguments; expected {sorted(required)}, allowed {sorted(allowed)}"
        )
    if action == "precommit":
        return {"checkpoint": precommit(store, payload["decision"], service)}
    if action == "complete":
        return {"experience": complete(store, payload["id"], payload["completion"], service)}
    if action == "record":
        return {"experience": record_experience(store, payload["experience"], service=service)}
    if action == "recall":
        refresh_verdicts(store, service)
        modes = service.frozen_taste_config().extensions if service is not None else {}
        credit_enabled = modes.get("value_feedback", "off") == getattr(service, "lane", "active")
        return recall(store, payload["query"], payload.get("k", 3), use_feedback=credit_enabled)
    if action == "identity":
        return {"memory_id": payload["id"], "content_sha256": memory_digest(store, payload["id"])}
    if action == "batches":
        return {"batches": extraction_batches(store)}
    if action in {"prompt", "extract"}:
        batch = _batch(store, payload["batch_id"])
        if action == "prompt":
            return extraction_prompt(store, batch)
        return apply_operations(store, batch, payload["operations"])
    if action == "scan":
        return {"eligible_for_retest": reactivate(store, payload["previous"], payload["current"])}
    if action == "apply":
        return apply_feedback(store, payload["report_id"])
    reports = store.get("owner_evaluations", {})
    if action == "reports":
        return {
            "reports": [
                dict(id=i, kind=r["plan"]["kind"], runs=len(r["runs"])) for i, r in reports.items()
            ]
        }
    report = reports.get(payload["report_id"])
    if report is None:
        raise ValueError("Unknown owner-registered evaluation")
    # Unseen case identities, results and evidence stay in the owner-side report.
    visible = [
        {
            **contrast,
            "partitions": {k: v for k, v in contrast["partitions"].items() if k == "development"},
        }
        for contrast in report["contrasts"]
    ]
    return dict(
        id=report["id"],
        plan_hash=report["plan_hash"],
        runs=len(report["runs"]),
        kind=report["plan"]["kind"],
        contrasts=copy.deepcopy(visible),
    )


def _pool(store, field):
    entries = dict(store.get(field, {}))
    for bank in store.get("prior_banks", {}).values():
        entries.update(bank.get(field, {}))
    return entries


def inherit_memory(target_store, source_store, source_study):
    """Freeze advisory priors once, keeping original evidence in the parent namespace.

    This owner-side continuation operation never writes a target study claim,
    evidence, review, extraction vote or tested status.
    """
    if not isinstance(source_study, str) or not source_study.strip():
        raise ValueError("Provide a stable source study identity")
    banks = copy.deepcopy(target_store.get("prior_banks", {}))
    # Inherited banks are already namespaced; carry their frozen contents only.
    for name, ancestor in source_store.get("prior_banks", {}).items():
        if name in banks and banks[name]["digest"] != ancestor["digest"]:
            raise ValueError("Historical study snapshot already frozen at another revision")
        banks[name] = copy.deepcopy(ancestor)
    bank = dict(origin=source_study, experiences={}, insights={}, credits={})

    def scoped(key):
        return "prior-" + digest([source_study, key])

    def bind(row):
        return dict(
            copy.deepcopy(row),
            id=scoped(row["id"]),
            origin={
                "study": source_study,
                "local_id": row["id"],
                "authority": "historical_advisory",
            },
        )

    for key, row in source_store.get("experiences", {}).items():
        if row.get("partition", "learning") == "learning" and (
            row["outcome"] != "pending"
            or row["status"] in {"resource_blocked", "conditional_failure"}
        ):
            bank["experiences"][scoped(key)] = bind(row)
    for key, row in source_store.get("insights", {}).items():
        sources = [scoped(s) for s in row["sources"]]
        if row["importance"] > 0 and sources and all(s in bank["experiences"] for s in sources):
            bank["insights"][scoped(key)] = dict(bind(row), sources=sources)
    for key, credit in source_store.get("credits", {}).items():
        if scoped(key) in bank["experiences"] or scoped(key) in bank["insights"]:
            bank["credits"][scoped(key)] = copy.deepcopy(credit)
    bank["digest"] = digest(bank)
    old = banks.get(source_study)
    if old and old["digest"] != bank["digest"]:
        raise ValueError("Parent memory snapshot was already frozen at another revision")
    banks[source_study] = bank
    target_store["prior_banks"] = banks
    return dict(
        study=source_study,
        digest=bank["digest"],
        experiences=len(bank["experiences"]),
        insights=len(bank["insights"]),
        ancestor_banks=len(banks) - 1,
    )
