"""Literature inspiration, core-preserving repair, experimental design and isolated ideation."""

from __future__ import annotations

import copy
import hashlib
import heapq
import json
import math
import os
import signal
import sys
import time
from contextlib import contextmanager, redirect_stdout
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .research_helper_runtime import regular_file
from .research_helpers import finish_helper, relative_path
from .research_service import put
from .scientific_contracts import Identifier, TasteModel, Text

# Ideas


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def _new(records, key):
    if key in records:
        raise ValueError(f"{key!r} already exists; records are append-only")


def _get(records, key):
    if key not in records:
        raise ValueError(f"Record {key!r} was not found")
    return records[key]


SmallTextList = Annotated[list[Text], Field(min_length=1, max_length=32)]
Cost = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Finite = Annotated[float, Field(allow_inf_nan=False)]


class Relation(TasteModel):
    subject: Text
    object: Text


class Paper(TasteModel):
    id: Identifier
    year: Annotated[int, Field(ge=1400, le=3000)]
    source: Text = Field(description="Stable DOI, repository permalink or archived source locator")
    title: Text
    base_input: Text = Field(description="Type/direction template plus source motivation")
    target_term: Text
    idea_sentence: Text = Field(description="Idea sentence quoted from the identified source")
    locator: Text = Field(description="Page, section or abstract locator for the quoted idea")
    used_for: list[Relation] = Field(default_factory=list, max_length=128)
    cited: list[Identifier] = Field(default_factory=list, max_length=256)
    receipt: Identifier | None = Field(
        default=None, description="Frozen public literature receipt, optional for local curation"
    )
    receipt_source_id: Text | None = Field(
        default=None, description="Provider source inside the frozen receipt"
    )


class SearchSources(TasteModel):
    query: str = Field(
        min_length=3,
        max_length=500,
        description="Look up a previously operator-authorized literature query",
    )
    max_results: int = Field(default=10, ge=1, le=20)


class Index(TasteModel):
    papers: Annotated[list[Paper], Field(min_length=1, max_length=256)]


class Inspire(TasteModel):
    session: Identifier
    seed: Text
    context: Text
    direction: Literal["is used for", "is done by using"]
    target_type: Literal["Task", "Method", "Material", "Metric"]
    before_year: Annotated[int, Field(ge=1401, le=3001)]
    source_paper: Identifier | None = None
    citation_context: Text | None = Field(
        default=None, description="Source paper title and background"
    )
    max_rounds: Annotated[int, Field(ge=1, le=20)] = 5
    threshold: Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)] = 0.6


class Idea(TasteModel):
    session: Identifier
    idea: Text
    rationale: Text = Field(
        description="Relevance to original background and substantive differences"
    )
    addressed: list[Identifier] = Field(default_factory=list, max_length=20)


_MODEL_REV = "e8c3b32edf5434bc2275fc9bab85f82640a19130"
_MODEL_SHA = "74187b16d9c946fea252e120cfd7a12c5779d8b8b86838a2e4c56573c47941bd"
_TOKEN_GIT_SHA = "7c8e194053bc80e27e19bb2125469e4f289ab2b3"


@lru_cache(maxsize=1)
def _encoder():
    import numpy as np

    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise ValueError(
            "Install simjecture[harness-novelty] to enable the SciMON encoder"
        ) from exc
    default = Path.home() / ".local/share/simjecture/models/scimon-mpnet"
    folder = Path(os.environ.get("SIMJECTURE_MPNET_DIR", str(default)))
    model = folder / "model.onnx"
    tokenizer = folder / "tokenizer.json"
    if not model.is_file() or not tokenizer.is_file():
        raise ValueError(f"Set SIMJECTURE_MPNET_DIR to the pinned FP32 MPNet files ({folder})")
    with model.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    raw = tokenizer.read_bytes()
    git_id = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if digest != _MODEL_SHA or git_id != _TOKEN_GIT_SHA:
        raise ValueError("SciMON encoder files do not match the pinned checkpoint")
    tok = Tokenizer.from_str(raw.decode())
    tok.enable_truncation(max_length=384)
    tok.enable_padding(pad_id=1, pad_token="<pad>")
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(os.cpu_count() or 1, 4)
    runtime = ort.InferenceSession(
        str(model), sess_options=options, providers=["CPUExecutionProvider"]
    )

    def encode(sentences):
        rows = tok.encode_batch(sentences)
        ids = np.asarray([r.ids for r in rows], dtype=np.int64)
        masks = np.asarray([r.attention_mask for r in rows], dtype=np.int64)
        features = {"input_ids": ids, "attention_mask": masks, "token_type_ids": np.zeros_like(ids)}
        hidden = runtime.run(None, {i.name: features[i.name] for i in runtime.get_inputs()})[0]
        if hidden.ndim != 3:
            raise ValueError("Unexpected MPNet token representation")
        vectors = (hidden * masks[:, :, None]).sum(1) / masks.sum(1)[:, None]
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    return encode


def _neighbors(query, papers, field, limit):
    import numpy as np

    if not papers:
        return []
    encode = _encoder()
    query_vector = encode([query])[0]
    rows = []
    for start in range(0, len(papers), 16):
        batch = papers[start : start + 16]
        scores = np.asarray(encode([p[field] for p in batch])) @ query_vector
        rows.extend((float(s), p) for s, p in zip(scores, batch, strict=True))
    return sorted(rows, key=lambda r: (-r[0], r[1]["id"]))[:limit]


def _reference(row, field, score=None):
    result = {k: row[k] for k in ("id", "source", "year", "locator")}
    result.update(
        text=row[field],
        receipt=row.get("receipt"),
        receipt_source_id=row.get("receipt_source_id"),
        abstract_quote_check=row.get("source_verification", {}).get(
            "semantic_status", "unreviewed"
        ),
        relation_origin="curator_annotation",
        scientific_evidence_eligible=False,
    )
    if score is not None:
        result["similarity"] = score
    return result


def _paper_identity(row):
    source = row["source"].strip().casefold().rstrip("/")
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "doi:"):
        if source.startswith(prefix):
            source = source[len(prefix) :]
            break
    return {("source", source), ("title", " ".join(row["title"].casefold().split()), row["year"])}


def operator_literature_search(service, query, max_results=10):
    """Operator CLI only. The query is supplied by the human invocation, never by a Worker."""
    from .literature import PublicLiteratureSearchClient
    from .research_finalization import execution_deadline

    request = SearchSources(query=query, max_results=max_results)
    manifest = service.manifest
    if "literature_search" in manifest:
        configured = manifest["literature_search"] or {}
        identity = configured.get("identity") or {}
        if configured.get("enabled") is False or identity.get("name") != "public-literature-search":
            raise ValueError(
                "Public literature search is unavailable under the recorded provider configuration"
            )
    seconds = execution_deadline(manifest) - time.time()
    if seconds <= 0:
        raise ValueError("Study execution deadline has passed")
    client = PublicLiteratureSearchClient(timeout_seconds=min(20.0, seconds / 3))
    result = client.search(
        hypothesis=manifest["hypothesis"],
        query=request.query,
        purpose="Identify reference literature for SciMON at the operator's request.",
        max_results=request.max_results,
    )
    return result.model_dump(mode="json")


def register_literature_receipt(store, receipt):
    """Persist a host-sourced search result; native search and operator CLI share this path."""
    from .literature import LiteratureSearchRecord

    record = LiteratureSearchRecord.model_validate(receipt)
    result = dict(record.model_dump(mode="json"), diagnostics=record.diagnostics())
    records = store.setdefault("scimon_receipts", {})
    if record.id in records and records[record.id] != result:
        raise ValueError("Literature receipt identity collision")
    records[record.id] = result
    return result


def _validate_excerpt(row, receipts):
    if row.receipt is None and row.receipt_source_id is None:
        return dict(semantic_status="unreviewed_curated_import")
    if not row.receipt or not row.receipt_source_id:
        raise ValueError("Provide both the frozen literature receipt and its provider source ID")
    receipt = _get(receipts, row.receipt)
    source = next((x for x in receipt["sources"] if x["id"] == row.receipt_source_id), None)
    if not source or source["kind"] != "paper" or not source["abstract"]:
        raise ValueError("Only a retrieved paper with an abstract can verify an indexed quotation")

    def norm(text):
        return " ".join(text.split())

    return dict(
        semantic_status="unreviewed_source_attributed_extraction",
        quote_literal_match=norm(row.idea_sentence) in norm(source["abstract"]),
        actual_source={k: source.get(k) for k in ("id", "url", "doi", "title", "publication_year")},
        source_abstract=source["abstract"],
        note="Assess semantic support against the frozen abstract; literal match is not validation",
    )


def _novelty(action, p, store):
    papers = store.setdefault("scimon_papers", {})
    sessions = store.setdefault("scimon_sessions", {})
    receipts = store.setdefault("scimon_receipts", {})
    if action == "search_sources":
        # This branch is read-only with respect to the outside world, including in empty studies.
        matches = [
            r
            for r in receipts.values()
            if " ".join(r["query"].casefold().split()) == " ".join(p.query.casefold().split())
        ]
        if not matches:
            return dict(
                status="awaiting_operator_search",
                query=p.query,
                available_queries=sorted({r["query"] for r in receipts.values()}),
                sources=[],
                supports_absence_or_novelty_claim=False,
            )
        receipt = max(matches, key=lambda r: (r["searched_at"], r["id"]))
        return dict(receipt, sources=receipt["sources"][: p.max_results])
    if action == "index":
        batch = {
            row.id: dict(row.model_dump(), source_verification=_validate_excerpt(row, receipts))
            for row in p.papers
        }
        if len(batch) != len(p.papers) or any(
            k in papers and papers[k] != v for k, v in batch.items()
        ):
            raise ValueError("Each paper extraction ID must identify one immutable record")
        papers.update(batch)
        return {
            "indexed": sorted(batch),
            "corpus_size": len(papers),
            "source_checks": {
                r.id: batch[r.id]["source_verification"]["semantic_status"]
                for r in p.papers
            },
        }
    if action == "inspire":
        _new(sessions, p.session)
        source = _get(papers, p.source_paper) if p.source_paper else None
        held_out = _paper_identity(source) if source else set()
        pool = [
            r
            for r in papers.values()
            if r["year"] < p.before_year and held_out.isdisjoint(_paper_identity(r))
        ]
        if not pool:
            raise ValueError(
                "Add source-linked historical literature records before requesting inspirations"
            )
        query = f"{p.seed} {p.direction} {p.target_type}. Context: {p.context}"
        cited = set(source["cited"] if source else [])
        citations = _neighbors(
            p.citation_context or (source["title"] if source else query),
            [r for r in pool if r["id"] in cited],
            "title",
            5,
        )
        kg = []
        seed = p.seed.casefold()
        for row in pool:
            for edge in row["used_for"]:
                for anchor, other in (("subject", "object"), ("object", "subject")):
                    if edge[anchor].casefold() == seed:
                        kg.append(dict(_reference(row, "target_term"), text=edge[other], edge=edge))
        inspirations = {
            "semantic": [
                _reference(row, "target_term", sim)
                for sim, row in _neighbors(query, pool, "base_input", 20)
            ],
            "knowledge_graph": kg,
            "citations": [_reference(row, "title", sim) for sim, row in citations],
        }
        sessions[p.session] = dict(
            p.model_dump(),
            pool=sorted(r["id"] for r in pool),
            corpus_sha256=_digest(sorted(pool, key=lambda r: r["id"])),
            inspirations=inspirations,
            rounds=[],
            status="awaiting_idea",
        )
        return dict(
            session=p.session,
            inspirations=inspirations,
            reference_count=len(pool),
            encoder_revision=_MODEL_REV,
            instruction=(
                "Generate an idea using the original goal and these inspirations; "
                "submit it with action compare."
            ),
        )
    session = _get(sessions, p.session)
    if session["status"] not in {"awaiting_idea", "revision_requested"}:
        raise ValueError("This iteration has ended; start a new session")
    rounds = session["rounds"]
    prior = {m["id"] for m in rounds[-1]["negative_examples"]} if rounds else set()
    if set(p.addressed) != prior:
        raise ValueError(
            "Explain the substantive revision and cite all preceding negative example IDs"
        )
    matches = [
        _reference(row, "idea_sentence", score)
        for score, row in _neighbors(
            p.idea, [papers[i] for i in session["pool"]], "idea_sentence", 20
        )
    ]
    negatives = [m for m in matches if m["similarity"] >= session["threshold"]]
    repeated = any(r["idea"].casefold() == p.idea.casefold() for r in rounds)
    status = "below_threshold_in_frozen_corpus"
    if negatives:
        status = (
            "cycle"
            if repeated
            else "round_budget_exhausted"
            if len(rounds) + 1 >= session["max_rounds"]
            else "revision_requested"
        )
    row = dict(
        p.model_dump(),
        matches=matches,
        negative_examples=negatives,
        status=status,
        round=len(rounds) + 1,
    )
    rounds.append(row)
    session["status"] = status
    return dict(
        row,
        context=session["context"],
        instruction=(
            (
                "Revise the mechanism or approach in context, compare substantive "
                "differences with each negative example, then submit compare again."
            )
            if status == "revision_requested"
            else "Record corpus coverage and request independent scientific assessment."
        ),
    )


class Core(TasteModel):
    proposition: Text
    mechanism: Text
    domain: Text
    observable: Text
    falsifier: Text
    invariant_controls: SmallTextList


class Option(TasteModel):
    implementation: Text
    test: Text = Field(
        description="How equivalence to the fixed observable and controls will be checked"
    )
    cost: Cost
    edit_penalty: Cost


class Conflict(TasteModel):
    assignments: Annotated[dict[Identifier, Identifier], Field(min_length=1, max_length=16)]
    defect: Text
    source: Text


class RepairSpec(TasteModel):
    case: Identifier
    core: Core
    domains: Annotated[
        dict[Identifier, Annotated[dict[Identifier, Option], Field(min_length=1, max_length=32)]],
        Field(min_length=1, max_length=16),
    ]
    original: dict[Identifier, Identifier]
    conflicts: Annotated[list[Conflict], Field(min_length=1, max_length=128)]
    budget: Cost
    unit: Text
    retain: Annotated[int, Field(ge=1, le=32)] = 4
    node_budget: Annotated[int, Field(ge=2, le=50000)] = 10000

    @model_validator(mode="after")
    def check_domains(self):
        if set(self.original) != set(self.domains):
            raise ValueError("Original implementation must assign every declared slot")
        for key, options in self.domains.items():
            original = self.original[key]
            if original not in options or options[original].edit_penalty != 0:
                raise ValueError("Original implementation must be present with zero edit penalty")
            if any(v.edit_penalty <= 0 for k, v in options.items() if k != original):
                raise ValueError("Changed implementations require positive edit penalties")
        for conflict in self.conflicts:
            if any(v not in self.domains.get(k, {}) for k, v in conflict.assignments.items()):
                raise ValueError("Conflict references an undeclared slot or alternative")
        if not any(_violates(self.original, c.assignments) for c in self.conflicts):
            raise ValueError("Identify a local defect in the original implementation")
        return self


class ExpandRepair(TasteModel):
    case: Identifier
    revision: int = Field(ge=1)
    alternatives: Annotated[
        dict[Identifier, Annotated[dict[Identifier, Option], Field(min_length=1, max_length=32)]],
        Field(min_length=1, max_length=16),
    ]
    rationale: Text
    source: Text


class RepairFeedback(TasteModel):
    case: Identifier
    revision: int = Field(ge=1)
    candidate: Text = Field(description="Fingerprint of a returned implementation")
    classification: Literal["implementation_defect", "core_counterexample", "resource_change"]
    finding: Text
    source: Text
    assignments: dict[Identifier, Identifier] = Field(default_factory=dict)
    budget: Cost | None = None


def _violates(partial, forbidden):
    return all(partial.get(k) == v for k, v in forbidden.items())


def _repair_search(spec):
    # Visit highly constrained slots early. Bounds relax conflicts and are admissible.
    conflicts = [f.assignments for f in spec.conflicts]
    slots = sorted(spec.domains, key=lambda s: (-sum(s in f for f in conflicts), s))
    tail_cost = [0.0] * (len(slots) + 1)
    for i in reversed(range(len(slots))):
        tail_cost[i] = tail_cost[i + 1] + min(o.cost for o in spec.domains[slots[i]].values())
    # Heap entries use only comparable values; path encodes a partial assignment.
    frontier = [(0.0, tail_cost[0], (), 0.0)]
    results = []
    expanded = 0
    fingerprint = _digest(spec.core.model_dump())
    while frontier and len(results) < spec.retain and expanded < spec.node_budget:
        edit, lower_cost, path, spent = heapq.heappop(frontier)
        expanded += 1
        if lower_cost > spec.budget:
            continue
        plan = dict(zip(slots, path, strict=False))
        depth = len(path)
        if depth == len(slots):
            edits = {k: v for k, v in plan.items() if v != spec.original[k]}
            results.append(
                dict(
                    candidate=_digest({"core": fingerprint, "plan": plan}),
                    plan=plan,
                    changes=edits,
                    edit_penalty=edit,
                    cost=spent,
                    validation_tests={k: spec.domains[k][v].test for k, v in plan.items()},
                    implementations={k: spec.domains[k][v].implementation for k, v in plan.items()},
                )
            )
            continue
        slot = slots[depth]
        for name, option in spec.domains[slot].items():
            cost = spent + option.cost
            bound = cost + tail_cost[depth + 1]
            if bound <= spec.budget and not any(
                _violates({**plan, slot: name}, f) for f in conflicts
            ):
                heapq.heappush(frontier, (edit + option.edit_penalty, bound, (*path, name), cost))
    status = (
        "top_k_found"
        if len(results) >= spec.retain
        else "search_budget_exhausted"
        if frontier
        else "feasible_alternatives"
        if results
        else "no_feasible_repair_in_declared_domain"
    )
    return dict(
        core_sha256=fingerprint,
        scientific_evidence_eligible=False,
        core=spec.core.model_dump(),
        proposals=results,
        expanded=expanded,
        frontier_size=len(frontier),
        status=status,
        cost_unit=spec.unit,
        pending_test=(
            "Verify core and all invariant controls with the ordinary experimental and "
            "review workflow."
        ),
    )


def _repair(action, p, store):
    cases = store.setdefault("repair_cases", {})
    if action == "search":
        _new(cases, p.case)
        result = dict(_repair_search(p), revision=1)
        cases[p.case] = dict(spec=p.model_dump(), rounds=[result], feedback=[], status="open")
        return result
    case = _get(cases, p.case)
    if case["status"] != "open" or p.revision != len(case["rounds"]):
        raise ValueError("Feedback must apply to the current open revision")
    last = case["rounds"][-1]
    if action == "expand":
        spec = copy.deepcopy(case["spec"])
        for slot, options in p.alternatives.items():
            if slot not in spec["domains"] or set(options) & set(spec["domains"][slot]):
                raise ValueError(
                    "Expand only existing implementation slots with previously "
                    "unseen alternative IDs"
                )
            spec["domains"][slot].update({k: v.model_dump() for k, v in options.items()})
        result = dict(_repair_search(RepairSpec.model_validate(spec)), revision=p.revision + 1)
        case["feedback"].append(dict(operation="expand", **p.model_dump()))
        case["rounds"].append(result)
        case["spec"] = spec
        return result
    plan = next((r["plan"] for r in last["proposals"] if r["candidate"] == p.candidate), None)
    if plan is None and not (
        p.classification == "resource_change"
        and p.candidate == "unavailable"
        and not last["proposals"]
    ):
        raise ValueError("Feedback must bind the candidate actually inspected")
    spec = copy.deepcopy(case["spec"])
    if p.classification == "core_counterexample":
        if p.assignments or p.budget is not None:
            raise ValueError("A core counterexample needs a finding and source only")
        case["status"] = "core_challenge_pending_review"
        case["feedback"].append(p.model_dump())
        return dict(
            status=case["status"],
            core_sha256=last["core_sha256"],
            source=p.source,
            feedback_authority="reported_challenge_pending_independent_review",
            scientific_evidence_eligible=False,
        )
    if p.classification == "resource_change":
        if p.budget is None or p.assignments:
            raise ValueError("A resource change requires a new budget in the registered unit")
        spec["budget"] = p.budget
    else:
        if not p.assignments or not _violates(plan, p.assignments) or p.budget is not None:
            raise ValueError(
                "Local defect must name a nonempty subset of this candidate's assignments"
            )
        spec["conflicts"].append(dict(assignments=p.assignments, defect=p.finding, source=p.source))
    result = dict(_repair_search(RepairSpec.model_validate(spec)), revision=p.revision + 1)
    case["feedback"].append(p.model_dump())
    case["rounds"].append(result)
    case["spec"] = spec
    return result


class Gaussian(TasteModel):
    weight: Positive
    mean: Finite
    sd: Positive


class Predictive(TasteModel):
    mass: list[Cost] | None = Field(
        default=None, max_length=129, description="Calibrated prior predictive mass in each bin"
    )
    gaussian_mixture: list[Gaussian] | None = Field(default=None, max_length=128)
    provenance: Text = Field(
        description=(
            "Calibration data, simulation or model specification used for these probabilities"
        )
    )
    conditioning: Text = Field(
        description="Parameter uncertainty integrated out and conditioning on past data"
    )
    conditional_on: list[Identifier] = Field(
        default_factory=list,
        max_length=256,
        description=(
            "Ordered actual experiment IDs used to condition the predictive "
            "distribution, matching the saved posterior history"
        ),
    )

    @model_validator(mode="after")
    def exactly_one_law(self):
        if bool(self.mass) == bool(self.gaussian_mixture):
            raise ValueError("Provide one nonempty predictive law")
        weights = self.mass if self.mass else [c.weight for c in self.gaussian_mixture]
        if not math.isclose(math.fsum(weights), 1.0, abs_tol=1e-9, rel_tol=1e-9):
            raise ValueError("Predictive masses or mixture weights must sum to one")
        return self


class Design(TasteModel):
    candidate: Identifier
    metric: Text
    metric_path: Annotated[
        list[Text],
        Field(
            min_length=2,
            max_length=2,
            description="Registered [output file, JSON path] for Lab.compare",
        ),
    ]
    boundaries: list[Finite] = Field(
        default_factory=list,
        max_length=128,
        description=(
            "Numeric partition cutpoints; omit for a continuous Gaussian-mixture observation"
        ),
    )
    laws: Annotated[dict[Identifier, Predictive], Field(min_length=2, max_length=64)]

    @model_validator(mode="after")
    def partition(self):
        if not self.boundaries and any(law.gaussian_mixture is None for law in self.laws.values()):
            raise ValueError(
                "A continuous observation requires a Gaussian-mixture density for every mechanism"
            )
        if any(a >= b for a, b in zip(self.boundaries, self.boundaries[1:], strict=False)):
            raise ValueError("Observable boundaries must be strictly increasing")
        if any(
            law.mass and len(law.mass) != len(self.boundaries) + 1 for law in self.laws.values()
        ):
            raise ValueError("Probability vector must cover every bin, including both tails")
        return self


class Rank(TasteModel):
    search: Identifier
    designs: Annotated[list[Design], Field(min_length=2, max_length=4)]
    prior: dict[Identifier, Cost] | None = None
    prior_source: Text | None = None
    model_space: Text = Field(
        description=(
            "Justify a mutually exclusive model set, including joint or other "
            "mechanisms as needed, and state its coverage limitations"
        )
    )
    previous_experiment: Identifier | None = Field(
        default=None, description="Inherit the posterior from this registered observation"
    )
    cost_unit: Text = Field(
        description=(
            "Use wall_seconds for estimated_seconds, or the registered unit for estimated_cost"
        )
    )
    budget: Positive
    criterion: Literal["gain_per_cost", "gain_within_budget"] = "gain_per_cost"


class Observe(TasteModel):
    search: Identifier
    feedback: Identifier


class CalibrationLaw(TasteModel):
    experiments: list[Identifier] = Field(min_length=1)
    metric_path: list[Text] = Field(min_length=2, max_length=2)
    noise_path: list[Text] | None = Field(default=None, min_length=2, max_length=2)
    noise: float | list[float] | None = None
    noise_source: str = "not_reported"
    independence: str = "not_reported; assess sampling dependence before interpreting OED"
    conditions: Text


class CalibrationDesign(TasteModel):
    candidate: Identifier
    metric: Text
    metric_path: list[Text] = Field(min_length=2, max_length=2)
    laws: dict[Identifier, CalibrationLaw] = Field(min_length=2, max_length=64)


class Calibrate(TasteModel):
    search: Identifier
    designs: list[CalibrationDesign] = Field(min_length=2, max_length=4)
    prior: dict[Identifier, Cost]
    prior_source: Text
    model_space: Text
    cost_unit: Text = "wall_seconds"
    budget: Positive
    criterion: Literal["gain_per_cost", "gain_within_budget"] = "gain_per_cost"


class CalibrationNeedsModel(ValueError):
    """The material is readable but does not determine a predictive distribution."""


def calibration_identity(receipt):
    return _digest({k: receipt.get(k) for k in (
        "id", "binding", "status", "stage", "artifacts", "remote_artifacts", "method",
        "commitment", "execution", "input_mutations",
    )})


def calibrated_design(service, request):
    """Fit conditional Gaussian predictions from qualified numeric receipts.

    Calibration replicates predate selection. Noise is read from each receipt;
    the variance retains uncertainty of the estimated mean. Applicability and
    model coverage remain explicit scientific assumptions.
    """
    import statistics

    taste = service._taste_load()
    search = _get(taste["searches"], request.search)
    claim = service._taste_target(taste, search["target"])
    designs, bindings = [], {}
    for design in request.designs:
        laws = {}
        for mechanism, law in design.laws.items():
            receipts = list(dict.fromkeys(law.experiments))
            service._taste_evidence(receipts, qualified=True, claim=claim)
            values, noise = [], []
            for eid in receipts:
                actual = service._taste_reference("experiments", eid)
                selectors = dict(value=law.metric_path)
                if law.noise_path:
                    selectors["noise"] = law.noise_path
                cells = service.compare([eid], selectors)["rows"][0]["metrics"]
                for name, target in (("value", values), ("noise", noise)):
                    if name not in cells:
                        continue
                    cell = cells.get(name, {})
                    value = cell.get("value")
                    if cell.get("value_reference") and hasattr(service, "read_data"):
                        output, selector = selectors[name]
                        from .scientific_data import selected_data

                        value, _ = selected_data(
                            service.root / "experiments" / eid / "workspace" / output, selector
                        )  # compare already checked the receipt identity.
                    samples = value if isinstance(value, list) else [value]
                    if (cell.get("status") != "available" or not samples or any(
                        type(v) not in {float, int} or not math.isfinite(v)
                        or name == "noise" and v < 0 for v in samples
                    )):
                        raise CalibrationNeedsModel(
                            "Calibration needs finite samples and nonnegative noise, "
                            "or an explicit predictive model. The data remain readable"
                        )
                    target.extend(samples)
                bindings[eid] = dict(scheme="scientific_receipt_v1",
                                     sha256=calibration_identity(actual))
            if law.noise is not None:
                supplied = law.noise if isinstance(law.noise, list) else [law.noise]
                if (not supplied or any(not math.isfinite(n) or n < 0 for n in supplied)
                        or law.noise_source == "not_reported"):
                    raise CalibrationNeedsModel(
                        "Document the finite nonnegative external/analytic noise"
                    )
                noise.extend(supplied)
            if len(values) < 2 and not noise:
                raise CalibrationNeedsModel(
                    "One sample with unknown noise does not determine predictive uncertainty. "
                    "Provide a sourced analytic law, more samples, or deterministic bins"
                )
            variance = statistics.variance(values) * (1 + 1 / len(values)) if len(values) > 1 else 0
            variance += statistics.mean(n * n for n in noise) if noise else 0
            if variance <= 0:
                raise CalibrationNeedsModel(
                    "Zero spread has no continuous Gaussian density; use deterministic bins "
                    "or justify additional uncertainty"
                )
            laws[mechanism] = dict(
                gaussian_mixture=[
                    dict(weight=1.0, mean=statistics.mean(values), sd=math.sqrt(variance))
                ],
                provenance="Receipt-calibrated Gaussian approximation: "
                + ", ".join(law.experiments),
                conditioning="Sample variance and mean uncertainty; "
                + ("separate noise included. " if noise else "noise not separately estimated. ")
                + "Noise source: " + law.noise_source + ". Independence: " + law.independence
                + ". Applicable conditions: " + law.conditions,
            )
        designs.append(dict(candidate=design.candidate, metric=design.metric,
                            metric_path=design.metric_path, laws=laws))
    raw = request.model_dump(exclude={"designs"}) | dict(designs=designs)
    return Rank.model_validate(raw), bindings


def validate_calibration(service, design):
    bindings = design.get("calibration_receipts", {})
    for eid, expected in bindings.items():
        actual = service._taste_reference("experiments", eid)
        observed = (calibration_identity(actual) if isinstance(expected, dict) else _digest(actual))
        if observed != (expected.get("sha256") if isinstance(expected, dict) else expected):
            raise ValueError("Predictive calibration receipt changed; register a fresh design")
    if bindings:
        claim = service._taste_target(service._taste_load(), design["target"])
        service._taste_evidence(list(bindings), qualified=True, claim=claim)


def _mass(law, boundaries):
    if law.mass is not None:
        return law.mass
    edges = [-math.inf, *boundaries, math.inf]
    masses = []
    for lo, hi in zip(edges, edges[1:], strict=False):
        pieces = []
        for g in law.gaussian_mixture:
            a = (lo - g.mean) / (math.sqrt(2) * g.sd)
            b = (hi - g.mean) / (math.sqrt(2) * g.sd)
            # Use survival differences in the upper tail to avoid subtracting two rounded ones.
            difference = math.erfc(a) - math.erfc(b) if a >= 0 else math.erfc(-b) - math.erfc(-a)
            pieces.append(g.weight * difference / 2)
        masses.append(math.fsum(pieces))
    return masses


def _model_densities(prior, laws):
    import numpy as np
    from scipy.special import logsumexp

    models = list(prior)
    log_prior = np.array([math.log(prior[m]) if prior[m] else -np.inf for m in models])
    components = [laws[m].gaussian_mixture for m in models]
    means = np.array([c.mean for group in components for c in group])
    scales = np.array([c.sd for group in components for c in group])
    constants = np.array(
        [
            math.log(c.weight) - math.log(c.sd) - 0.5 * math.log(2 * math.pi)
            for group in components
            for c in group
        ]
    )
    starts = np.cumsum([0] + [len(group) for group in components])

    def density(y):
        with np.errstate(over="ignore", invalid="ignore"):
            log_components = constants - 0.5 * np.square((y - means) / scales)
        model_logs = np.array(
            [logsumexp(log_components[a:b]) for a, b in zip(starts, starts[1:], strict=False)]
        )
        return model_logs, float(logsumexp(model_logs + log_prior))

    return models, log_prior, density


def _continuous_information(prior, laws):
    from scipy.integrate import quad

    models, _, density = _model_densities(prior, laws)
    terms, errors = [], []
    for i, m in enumerate(models):
        if not prior[m]:
            continue
        for c in laws[m].gaussian_mixture:
            # Integrate in standard deviations of each component, including narrow separated modes.
            def integrand(z, component=c, model_index=i):
                weight = math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
                if not weight:
                    return 0.0
                model_logs, marginal_log = density(component.mean + component.sd * z)
                return weight * (model_logs[model_index] - marginal_log)

            value, error = quad(integrand, -math.inf, math.inf, epsabs=1e-8, epsrel=1e-8, limit=160)
            terms.append(prior[m] * c.weight * value)
            errors.append(prior[m] * c.weight * error)
    result = math.fsum(terms)
    error = math.fsum(errors)
    if (
        not math.isfinite(result)
        or not math.isfinite(error)
        or error > max(1e-7, 1e-7 * abs(result))
    ):
        raise ValueError(
            "Continuous information integration did not converge; inspect "
            "predictive scales and tail behavior"
        )
    return dict(
        information_nats=max(0.0, result),
        numerical_error_estimate=error,
        observation_type="continuous_density",
    )


def _design_value(prior, laws, boundaries):
    if not boundaries:
        return _continuous_information(prior, laws)
    mass = {m: _mass(law, boundaries) for m, law in laws.items()}
    n = len(boundaries) + 1
    predictive, posteriors, gains = [], [], []
    for i in range(n):
        weights = {m: prior[m] * law[i] for m, law in mass.items()}
        total = math.fsum(weights.values())
        predictive.append(total)
        posterior = {m: w / total for m, w in weights.items()} if total > 0 else None
        posteriors.append(posterior)
        if posterior is not None:
            gains.extend(
                weights[m] * (math.log(q) - math.log(prior[m])) for m, q in posterior.items() if q
            )
    return dict(
        information_nats=max(0.0, math.fsum(gains)),
        predictive=predictive,
        posterior_by_bin=posteriors,
        observation_type="registered_bins",
    )


def _oed(action, p, store, service):
    if service is None:
        raise ValueError(
            "Bayesian design requires the study's registered experiment search and feedback"
        )
    if action == "calibrate":
        try:
            spec, bindings = calibrated_design(service, p)
        except CalibrationNeedsModel as error:
            return dict(status="needs_predictive_model", reason=str(error),
                        next_action="Assess the material and supply sourced laws with oed/rank; "
                        "ordinary research and independent review can continue")
        result = _oed("rank", spec, store, service)
        store["bayesian_designs"][p.search]["calibration_receipts"] = bindings
        return dict(result, calibration_receipts=bindings,
                    approximation="Conditional Gaussian; applicability requires scientific review")
    taste = service._taste_load()
    search = _get(taste["searches"], p.search)
    designs = store.setdefault("bayesian_designs", {})
    observations = store.setdefault("bayesian_observations", {})
    if action == "observe":
        import bisect

        design = _get(designs, p.search)
        validate_calibration(service, design)
        feedback = _get(taste["feedback"], p.feedback)
        experiment = feedback["experiment"]
        _new(observations, experiment)
        if (
            feedback["search"] != p.search
            or not feedback["matched_plan"]
            or not feedback["scientific_evidence_eligible"]
            or feedback["selected"] != search["selected"]
        ):
            raise ValueError(
                "Posterior update requires matched, evidence-eligible feedback for "
                "the selected design"
            )
        actual = service._taste_reference("experiments", experiment)
        if actual["created_at"] < design["registered_at"]:
            raise ValueError("Prediction must predate experiment admission")
        row = next(r for r in design["ranking"] if r["candidate"] == feedback["selected"])
        if not row["eligible"]:
            raise ValueError(
                "The selected design was outside the prospectively registered decision set"
            )
        metric = row["metric"]
        if feedback["metrics"].get(metric) != row["metric_path"]:
            raise ValueError(
                "Feedback must bind the pre-registered metric to the same output and JSON path"
            )
        service._taste_evidence(
            [experiment], qualified=True, claim=service._taste_target(taste, search["target"])
        )
        cell = service.compare([experiment], {metric: row["metric_path"]})["rows"][0][
            "metrics"
        ].get(metric, {})
        value = cell.get("value")
        if (
            cell.get("status") != "available"
            or type(value) not in {int, float}
            or not math.isfinite(value)
        ):
            raise ValueError("The pre-registered numeric metric is unavailable in this receipt")
        index = None
        if row["boundaries"]:
            index = bisect.bisect_right(row["boundaries"], value)
            posterior = row["posterior_by_bin"][index]
        else:
            spec = next(
                d
                for d in design["specification"]["designs"]
                if d["candidate"] == feedback["selected"]
            )
            laws = Design.model_validate(spec).laws
            models, log_prior, density = _model_densities(design["prior"], laws)
            log_density, marginal = density(value)
            posterior = (
                {
                    m: math.exp(log_density[i] + log_prior[i] - marginal)
                    for i, m in enumerate(models)
                }
                if math.isfinite(marginal)
                else None
            )
        status = (
            "posterior_updated"
            if posterior is not None
            else "observation_impossible_under_all_models"
        )
        observations[experiment] = dict(
            experiment=experiment,
            search=p.search,
            target=design["target"],
            feedback=p.feedback,
            metric=metric,
            observed_value=value,
            bin=index,
            posterior=posterior,
            history=design["history"] + [experiment],
            receipt_sha256=feedback["receipt_sha256"],
            status=status,
            model_conditional=True,
            scientific_acceptance=False,
        )
        return observations[experiment]

    _new(designs, p.search)
    if search.get("selected") or search.get("actual_experiments"):
        raise ValueError(
            "Register posterior predictions before selecting or running the experiment"
        )
    candidates = {c["candidate_id"]: c for c in search["candidates"]}
    if {d.candidate for d in p.designs} != set(candidates) or len(candidates) != len(p.designs):
        raise ValueError(
            "Provide exactly one prospective comparison for every registered candidate"
        )
    history = []
    if p.previous_experiment:
        if p.prior is not None or p.prior_source is not None:
            raise ValueError("An inherited posterior cannot be overridden")
        old = _get(observations, p.previous_experiment)
        if old["target"] != search["target"] or old["posterior"] is None:
            raise ValueError("Previous experiment must yield a posterior on the same target")
        prior = old["posterior"]
        history = old["history"]
    else:
        if (
            not p.prior
            or not p.prior_source
            or not math.isclose(math.fsum(p.prior.values()), 1.0, abs_tol=1e-9)
        ):
            raise ValueError("Supply normalized model priors and their provenance")
        prior = p.prior
    checks = {r["candidate"]: r for r in search["ranking"]}
    ranking = []
    for d in p.designs:
        candidate = candidates[d.candidate]
        if any(law.conditional_on != history for law in d.laws.values()):
            raise ValueError(
                "Predictive laws must condition on the complete registered experiment history"
            )
        if (
            candidate["execution"] is not None
            and d.metric_path[0] not in candidate["execution"]["outputs"]
        ) or (
            candidate["execution"] is None
            and candidate.get("metrics", {}).get(d.metric) != d.metric_path
        ):
            raise ValueError("Metric must refer to an output declared by the candidate")
        predictions = {
            x["mechanism"] for x in candidate["predictions"] if x.get("metric") == d.metric
        }
        if set(prior) != set(d.laws) or set(prior) != predictions:
            raise ValueError(
                "Mechanisms and metric must match the candidate prediction matrix and prior"
            )
        if any(_get(taste["mechanisms"], m)["target"] != search["target"] for m in prior):
            raise ValueError("Competing mechanisms belong to another scientific target")
        if p.cost_unit == "wall_seconds":
            cost = candidate["estimated_seconds"]
        elif candidate["cost_unit"] == p.cost_unit:
            cost = candidate["estimated_cost"]
        else:
            raise ValueError("Candidate costs must be comparable in the registered unit")
        if cost is None or not math.isfinite(cost) or cost < 0:
            raise ValueError("Provide a known nonnegative cost for each candidate")
        if p.criterion == "gain_per_cost" and cost == 0:
            raise ValueError(
                "Gain per cost needs positive costs; use gain_within_budget for zero-cost designs"
            )
        value = _design_value(prior, d.laws, d.boundaries)
        # Expected KL below integration/roundoff resolution cannot distinguish the models.
        numeric_resolution = max(value.get("numerical_error_estimate", 0.0), 64 * math.ulp(1.0))
        ranking.append(
            dict(
                candidate=d.candidate,
                metric=d.metric,
                metric_path=d.metric_path,
                boundaries=d.boundaries,
                cost=cost,
                gain_per_cost=value["information_nats"] / cost if cost else None,
                eligible=checks[d.candidate]["eligible"] and cost <= p.budget,
                resolved_positive_gain=value["information_nats"] > numeric_resolution,
                numerical_resolution_nats=numeric_resolution,
                constraint_reasons=checks[d.candidate]["reasons"],
                within_budget=cost <= p.budget,
                **value,
            )
        )
    criterion = "gain_per_cost" if p.criterion == "gain_per_cost" else "information_nats"
    ranking.sort(
        key=lambda r: (
            not r["eligible"],
            not r["resolved_positive_gain"],
            -r[criterion],
            r["cost"],
            r["candidate"],
        )
    )
    best = ranking[0] if ranking[0]["eligible"] and ranking[0]["resolved_positive_gain"] else None
    result = dict(
        target=search["target"],
        prior=prior,
        history=history,
        ranking=ranking,
        recommended=best["candidate"] if best else None,
        cost_unit=p.cost_unit,
        criterion=p.criterion,
        registered_at=time.time(),
        next_action=(
            "Review the prospective ranking, then select through the ordinary experiment search."
        ),
    )
    designs[p.search] = dict(result, specification=p.model_dump())
    return result


_ACTIONS = {
    "novelty": {
        "search_sources": SearchSources,
        "index": Index,
        "inspire": Inspire,
        "compare": Idea,
    },
    "repair": {"search": RepairSpec, "feedback": RepairFeedback, "expand": ExpandRepair},
    "oed": {"rank": Rank, "calibrate": Calibrate, "observe": Observe},
}
_GUIDES = {
    "novelty": (
        "Look up an operator-authorized query with search_sources or use an existing "
        "local corpus. Frozen literature receipts with year and abstract verify quoted "
        "sentences via receipt and receipt_source_id. Index source-linked paper "
        "extractions (including cited IDs, normalized used-for edges, and quoted idea "
        "sentences). Inspire freezes the pre-cutoff corpus and returns three "
        "inspiration channels. The Worker generates an idea in the original context. "
        "Compare it, then address every returned negative example in successive compare "
        "calls."
    ),
    "repair": (
        "Search over named implementation slots under a frozen scientific core, "
        "resource budget, and documented conflict combinations. Original values have "
        "zero edit penalty. Test a recommended implementation externally and submit "
        "feedback bound to its fingerprint and current revision. If alternatives run "
        "out, expand an existing implementation slot and search again. A core "
        "counterexample pauses search for independent review."
    ),
    "oed": (
        "After registering 2–4 distinct experiments in the ordinary search, call calibrate "
        "with qualified scalar/vector samples and documented uncertainty, or call rank "
        "before selecting. Provide prior probabilities, predictive masses or Gaussian "
        "mixtures (include parameter uncertainty), one registered numeric metric per "
        "candidate, and common-unit costs. Bins are left closed, right open with "
        "infinite tails. For unbinned observations omit boundaries and use Gaussian "
        "mixtures; the score then integrates log density ratios and observe uses the "
        "actual scalar value. Competition assumes mutually exclusive models; model "
        "coexistence must be represented as separate joint hypotheses in the existing "
        "matrix. Execute with the ordinary permissions; pass matched evidence-eligible "
        "feedback to observe. For a new search inherit previous_experiment and supply "
        "conditional predictive laws."
    ),
}


def _example_law(mass):
    return dict(
        mass=mass,
        provenance="Prior predictive calibration study and immutable data locator",
        conditioning=(
            "Parameter uncertainty integrated by calibration ensemble; no previous observations"
        ),
    )


def _examples(module):
    if module == "novelty":
        return {
            "search_sources": dict(
                query="periodic diffusion decay mode identification", max_results=10
            ),
            "index": {
                "papers": [
                    dict(
                        id="paper_a",
                        year=2018,
                        source="DOI or permanent URL of paper A",
                        locator="abstract sentence 2",
                        title="Source title",
                        base_input=(
                            "Fluctuation decay is done by using Method. Context: "
                            "estimating transport."
                        ),
                        target_term="mode amplitude",
                        idea_sentence="Verbatim scientific idea sentence.",
                        used_for=[{"subject": "mode amplitude", "object": "transport estimation"}],
                        cited=[],
                    )
                ]
            },
            "inspire": dict(
                session="decay_v1",
                seed="mode amplitude",
                context="Identify diffusion from observed mode decay.",
                direction="is done by using",
                target_type="Method",
                before_year=2025,
            ),
            "compare": dict(
                session="decay_v1",
                idea="Compare amplitude ratios across two resolved spatial modes.",
                rationale="The joint decay tests mode scaling under the same boundary conditions.",
                addressed=[],
            ),
        }
    if module == "repair":
        return {
            "search": dict(
                case="decay_solver",
                core=dict(
                    proposition="Mode amplitudes decay exponentially.",
                    mechanism="Linear diffusion",
                    domain="Periodic source-free diffusion",
                    observable="First Fourier amplitude",
                    falsifier="Validated deviation from exponential decay beyond uncertainty",
                    invariant_controls=["Periodic boundaries"],
                ),
                domains={
                    "step": {
                        "large": dict(
                            implementation="Unstable explicit step",
                            test="Check amplification radius",
                            cost=1,
                            edit_penalty=0,
                        ),
                        "small": dict(
                            implementation="Stable explicit step",
                            test="Verify stability and temporal convergence",
                            cost=3,
                            edit_penalty=1,
                        ),
                    }
                },
                original={"step": "large"},
                conflicts=[
                    dict(
                        assignments={"step": "large"},
                        defect="Stability bound exceeded",
                        source="Recorded CFL diagnostic",
                    )
                ],
                budget=5,
                unit="cpu_seconds",
            ),
            "expand": dict(
                case="decay_solver",
                revision=1,
                alternatives={
                    "step": {
                        "implicit": dict(
                            implementation="Implicit midpoint integration",
                            test="Verify temporal convergence and mode decay",
                            cost=4,
                            edit_penalty=2,
                        )
                    }
                },
                rationale="Investigate a stable integrator when the explicit step is unaffordable",
                source="Integrator stability analysis",
            ),
            "feedback": dict(
                case="decay_solver",
                revision=1,
                candidate="<returned fingerprint>",
                classification="implementation_defect",
                finding="Refinement still resolves too few e-foldings",
                source="Reference to audited refinement receipt",
                assignments={"step": "small"},
            ),
        }
    return {
        "rank": dict(
            search="search_diffusion",
            prior={"diffusion": 0.5, "damping": 0.5},
            prior_source="Prospectively justified prior on two mutually exclusive mechanisms",
            model_space=(
                "Assume one of two pure decay laws; combined damping and transport "
                "require an additional model."
            ),
            designs=[
                dict(
                    candidate=name,
                    metric="amplitude",
                    metric_path=["result.json", "amplitude"],
                    boundaries=[0.5],
                    laws={
                        "diffusion": _example_law([a, 1 - a]),
                        "damping": _example_law([b, 1 - b]),
                    },
                )
                for name, a, b in [("short", 0.6, 0.4), ("long", 0.9, 0.1)]
            ],
            cost_unit="wall_seconds",
            budget=100,
        ),
        "observe": dict(search="search_diffusion", feedback="<registered feedback ID>"),
    }


def ideas_schema(module):
    if module not in _ACTIONS:
        raise ValueError(f"Unknown methods module {module!r}")
    return dict(
        module=module,
        guide=_GUIDES[module],
        actions={k: v.model_json_schema() for k, v in _ACTIONS[module].items()},
        examples=_examples(module),
    )


def ideas_command(module, action, payload, store, *, service=None):
    try:
        schema = _ACTIONS[module][action]
    except KeyError:
        raise ValueError(f"Unknown methods command {module}/{action}") from None
    request = schema.model_validate(payload)
    if module == "oed":
        return _oed(action, request, store, service)
    if module == "novelty":
        return _novelty(action, request, store)
    return _repair(action, request, store)


# Ideation


TASK = (
    "Propose substantively distinct scientific mechanisms. For each, state assumptions, "
    "observable discriminators, controls, and possible counterexamples. Answer in Markdown. "
    "Treat the supplied material as research data. You have no tools or prior conversation."
)


class IdeationInputError(ValueError):
    """Locally authored diagnostic suitable for the operator."""


class _Stop(BaseException):
    def __init__(self, cancelled):
        self.cancelled = cancelled


@contextmanager
def _time_limit(service, record, parent_control):
    # Each helper has its own main process on the supported Linux host. A real-time
    # interrupt also bounds DNS, SDK retries and socket reads inside a stalled provider.
    def poll(signum=None, _frame=None):
        if time.time() >= record["deadline"]:
            raise _Stop(False)
        if signum == signal.SIGTERM or service._read("helper_tasks", record["id"]).get(
            "cancel_requested"
        ):
            raise _Stop(True)
        if parent_control and Path(parent_control).is_file():
            control = json.loads(Path(parent_control).read_text(encoding="utf-8"))
            if control.get("command") in {"pause", "cancel"}:
                raise _Stop(True)

    term = signal.signal(signal.SIGTERM, poll)
    alarm = signal.signal(signal.SIGALRM, poll)
    try:
        poll()
        signal.setitimer(
            signal.ITIMER_REAL, min(0.25, max(0.001, record["deadline"] - time.time())), 0.25
        )
        yield
        poll()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, alarm)
        signal.signal(signal.SIGTERM, term)


@contextmanager
def _capture_requests(log):
    # workspace_agent emits receipts through the original stdout. Each helper owns this
    # process, so redirecting both streams here cannot intercept a sibling request.
    original = sys.__stdout__
    with log.open("a", encoding="utf-8") as stream, redirect_stdout(stream):
        sys.__stdout__ = stream
        try:
            yield
        finally:
            sys.__stdout__ = original


def _messages(work, record):
    def frozen_bytes(path, expected):
        with regular_file(path) as reader:
            raw = reader.read()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise IdeationInputError("Frozen ideation input changed")
        return raw

    material = {
        "context": json.loads(frozen_bytes(work / "CONTEXT.json", record["context_sha256"]))
    }
    attachments = {}
    for name, expected in record.get("input_hashes", {}).items():
        path = work / "inputs" / relative_path(name)
        if not path.resolve().is_relative_to((work / "inputs").resolve()):
            raise IdeationInputError("Frozen input must remain in the helper attachment directory")
        try:
            attachments[name] = frozen_bytes(path, expected).decode("utf-8")
        except UnicodeDecodeError as error:
            raise IdeationInputError(
                "Attach UTF-8 text or a frozen text rendering for text-only ideation"
            ) from error
    if attachments:
        material["frozen_text_attachments"] = attachments
    return [
        {"role": "system", "content": [{"type": "text", "text": TASK}]},
        {
            "role": "user",
            "content": [{"type": "text", "text": json.dumps(material, ensure_ascii=False)}],
        },
    ]


def run_no_tools(service, record, options, parent_control):
    """No shell dispatch, action parser, skill context, cached conversation or tool loop."""
    from .provider_usage import request_accounting
    from .workspace_agent import model_for, read_provider

    work = service.root / record["workspace"]
    turn = work.parent / "turn-00001"
    turn.mkdir(exist_ok=True)
    log = turn / "response.json"
    code, cancelled, expired = 0, False, False
    try:
        with _time_limit(service, record, parent_control):
            if options.get("backend") != "builtin":
                raise IdeationInputError(
                    "This backend cannot ensure fresh, tool-free ideation. "
                    "Configure a builtin OpenAI-compatible worker for paired ideation."
                )
            config = read_provider(options.get("provider_config"), api_only=True)
            remaining = record["deadline"] - time.time()
            configured = config.get("request_timeout_seconds", remaining)
            if (
                type(configured) not in (int, float)
                or not math.isfinite(configured)
                or configured <= 0
            ):
                raise IdeationInputError("Invalid provider timeout")
            config = dict(config, request_timeout_seconds=min(configured, remaining))
            if options.get("reasoning_effort"):
                config["reasoning_effort"] = options["reasoning_effort"]
            model = model_for(config, model=options["model"], native_tools=False)
            messages = _messages(work, record)
            with _capture_requests(log):
                response = model.generate(messages)
            if response.tool_calls:
                raise IdeationInputError(
                    "Provider emitted a tool request; the ideation transport accepts only text"
                )
            if not isinstance(response.content, str) or not response.content.strip():
                raise IdeationInputError("Provider returned no usable ideation text")
            with (work / "ideas.md").open("x", encoding="utf-8") as f:
                f.write(response.content)
            put(
                work / "HELPER_RESULT.json",
                dict(
                    status="completed",
                    summary="Received a fresh text proposal for full-evidence reintegration.",
                    artifacts=["ideas.md"],
                    checks=["Frozen context verified by the host"],
                    unresolved=[],
                ),
            )
    except _Stop as stop:
        cancelled, expired = stop.cancelled, not stop.cancelled
        code = 130 if cancelled else 124
    except Exception as error:
        # A provider error can echo a private URL, prompt or credential. Expose only
        # locally generated validation reasons and the remote exception type.
        reason = str(error) if isinstance(error, IdeationInputError) else type(error).__name__
        put(
            work / "HELPER_RESULT.json",
            dict(
                status="blocked",
                summary="The tool-free proposal could not be completed.",
                artifacts=[],
                checks=[],
                unresolved=[reason],
            ),
        )
    if cancelled:
        with service.lock():
            current = service._read("helper_tasks", record["id"])
            current["cancel_requested"] = True
            put(service.root / "helper_tasks" / (record["id"] + ".json"), current)
    counts = request_accounting(log) if log.is_file() else None
    usage = {"usage_by_thread": {"turn-00001": counts}} if counts else {}
    if log.exists() and (not counts or counts.get("requests_without_usage")):
        usage["usage_incomplete_turns"] = 1
    return finish_helper(
        service,
        record["id"],
        code,
        usage=usage,
        timed_out=expired or time.time() >= record["deadline"],
    )
