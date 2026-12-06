"""Normal Worker entry, frozen sources, and receipt-driven Bayesian updates."""

import math
from itertools import product

import pytest

from conjecture_solver.research_service import ResearchService
from conjecture_solver.scientific_ideas import Design, _design_value, _encoder, ideas_schema
from conjecture_solver.scientific_state import Journal
from tests.test_research_taste import demo, feedback, finish, register, search


@pytest.fixture
def study(tmp_path):
    s = ResearchService.create(
        tmp_path / "study",
        "Distinguish finite periodic diffusion and local damping",
        wall_seconds=300,
        execution_backend="process-cooperative",
        scientific_taste={
            "mode": "active",
            "extensions": {m: "active" for m in ("novelty", "oed", "repair")},
        },
    )
    s.freeze_protocol("Preserve original equations, observables and controls")
    (s.work / "diffusion.py").write_text(demo.CALCULATION)
    return s


def call(study, module, action, payload):
    return study.taste("extension", dict(module=module, action=action, inputs=payload))["data"]


def test_pinned_semantic_encoder_and_iterative_literature(study):
    try:
        _encoder()
    except ValueError as e:
        if str(e).startswith(("Install simjecture", "Set SIMJECTURE_MPNET_DIR")):
            pytest.skip(str(e))
        raise
    src = ideas_schema("novelty")["examples"]["index"]["papers"][0]
    scimon = dict(
        src,
        id="wang",
        year=2024,
        source="https://aclanthology.org/2024.acl-long.18/",
        locator="Abstract, pp. 279",
        title="SciMON: Scientific Inspiration Machines Optimized for Novelty",
        base_input=(
            "Scientific hypothesis generation is done by using Method. Context: Improve "
            "the novelty of proposed ideas."
        ),
        target_term="literature inspiration retrieval",
        idea_sentence=(
            "We present SciMON, a modeling framework that uses retrieval of "
            "“inspirations” from past scientific papers, and explicitly optimizes for "
            "novelty by iteratively comparing to prior papers and updating idea "
            "suggestions until sufficient novelty is achieved."
        ),
        used_for=[
            dict(
                subject="literature inspiration retrieval",
                object="scientific hypothesis generation",
            )
        ],
    )
    hainy = dict(
        src,
        id="hainy",
        year=2022,
        source="https://doi.org/10.1007/s11222-022-10078-2",
        locator="Abstract",
        title="Optimal Bayesian design for model discrimination via classification",
        base_input=(
            "Model discrimination is done by using Method. Context: Comparing simulator models."
        ),
        target_term="supervised classification",
        idea_sentence=(
            "A new approach using supervised classification methods is developed to "
            "perform Bayesian optimal model discrimination design."
        ),
        used_for=[],
    )
    # Synthetic source context exercises the citation channel with explicit local citations.
    source = dict(
        src,
        id="query_paper",
        title="Methods in research decision making",
        year=2026,
        source="test-fixture:query",
        cited=["wang", "hainy"],
    )
    source.update(source="https://doi.org/10.1234/synthetic", year=2023)
    alias = dict(source, id="earlier_alias", source="DOI:10.1234/SYNTHETIC", title="Earlier alias")
    future = dict(hainy, id="future_paper", title="Future discovery", year=2027)
    call(study, "novelty", "index", {"papers": [scimon, hainy, source, alias, future]})
    query = dict(
        session="ideas",
        seed="scientific hypothesis generation",
        direction="is done by using",
        target_type="Method",
        before_year=2025,
        source_paper="query_paper",
        context="Generate novel research questions based on earlier literature.",
    )
    inspiration = call(study, "novelty", "inspire", query)
    assert inspiration["reference_count"] == 2
    channels = inspiration["inspirations"]
    assert channels["semantic"][0]["id"] == "wang"
    assert all(not r["scientific_evidence_eligible"] for group in channels.values() for r in group)
    assert channels["semantic"][0]["abstract_quote_check"] == "unreviewed_curated_import"
    assert all(
        r["id"] not in {"query_paper", "earlier_alias", "future_paper"}
        for group in channels.values()
        for r in group
    )
    assert {r["id"] for r in channels["citations"]} == {"wang", "hainy"}
    assert channels["knowledge_graph"][0]["text"] == "literature inspiration retrieval"
    first = call(
        study,
        "novelty",
        "compare",
        dict(
            session="ideas",
            idea=scimon["idea_sentence"],
            rationale="Deliberately resubmit the source idea to exercise the duplicate check.",
        ),
    )
    assert first["status"] == "revision_requested" and first["matches"][0]["similarity"] > 0.9999
    second = call(
        study,
        "novelty",
        "compare",
        dict(
            session="ideas",
            idea=(
                "Blind a second panel to the identities of competing diffusion models "
                "and test its calibration on held-out decay trajectories."
            ),
            rationale=(
                "Replace similarity-based iterative generation with a blinded "
                "calibration experiment."
            ),
            addressed=[r["id"] for r in first["negative_examples"]],
        ),
    )
    assert second["status"] == "below_threshold_in_frozen_corpus"
    print(
        "SciMON cosine (original, revision)",
        first["matches"][0]["similarity"],
        second["matches"][0]["similarity"],
    )


def test_repair_matches_exhaustive_oracle_and_learns_a_conflict(study):
    spec = ideas_schema("repair")["examples"]["search"]
    opt = spec["domains"]["step"]["small"]
    spec["domains"]["step"]["half"] = dict(opt, edit_penalty=2, cost=2)
    spec["domains"]["grid"] = {
        "coarse": dict(opt, edit_penalty=0, cost=1),
        "fine": dict(opt, edit_penalty=1, cost=2),
    }
    spec["original"]["grid"] = "coarse"
    spec["conflicts"].append(
        dict(
            assignments={"grid": "fine", "step": "half"},
            defect="Aliasing control fails",
            source="Grid test",
        )
    )
    result = call(study, "repair", "search", spec)
    oracle = []
    for step, grid in product(spec["domains"]["step"], spec["domains"]["grid"]):
        plan = {"step": step, "grid": grid}
        if any(all(plan[k] == v for k, v in f["assignments"].items()) for f in spec["conflicts"]):
            continue
        options = [spec["domains"][k][v] for k, v in plan.items()]
        cost = sum(o["cost"] for o in options)
        if cost <= spec["budget"]:
            oracle.append((sum(o["edit_penalty"] for o in options), cost, plan))
    assert [(r["edit_penalty"], r["cost"], r["plan"]) for r in result["proposals"]] == sorted(
        oracle, key=lambda r: r[:2]
    )
    winner = result["proposals"][0]
    updated = call(
        study,
        "repair",
        "feedback",
        dict(
            case=spec["case"],
            revision=1,
            candidate=winner["candidate"],
            classification="implementation_defect",
            finding="Current combination fails a convergence check",
            source="Test receipt",
            assignments=winner["plan"],
        ),
    )
    assert updated["core_sha256"] == result["core_sha256"] and updated["core"] == spec["core"]
    assert all(r["candidate"] != winner["candidate"] for r in updated["proposals"])
    assert updated["revision"] == 2
    before = study._taste_load()
    disputed = call(
        study,
        "repair",
        "feedback",
        dict(
            case=spec["case"],
            revision=2,
            candidate=updated["proposals"][0]["candidate"],
            classification="core_counterexample",
            finding="Unverified investigator's counterexample",
            source="Unreviewed worker note",
        ),
    )
    assert disputed["status"] == "core_challenge_pending_review"
    assert disputed["scientific_evidence_eligible"] is False
    assert study._taste_load() == before and study._all("reviews") == []


def test_oed_normal_entry_observes_real_metric_and_rejects_replay(study):
    register(study)
    legacy = search(study)
    first, second = [c["candidate_id"] for c in legacy["candidates"]]
    m1, m2 = "mechanism_diffusion", "mechanism_damping"
    ex = ideas_schema("oed")["examples"]["rank"]
    ex.update(search=legacy["search_id"], prior={m1: 0.5, m2: 0.5})
    for c, row, probs in zip(
        (first, second), ex["designs"], ((0.9, 0.1), (0.5, 0.5)), strict=False
    ):
        law = next(iter(row["laws"].values()))
        row.update(
            candidate=c,
            boundaries=[0.8],
            laws={m: dict(law, mass=[a, 1 - a]) for m, a in zip((m1, m2), probs, strict=False)},
        )
    design = call(study, "oed", "rank", ex)
    assert design["recommended"] == first
    expected = 0.9 * math.log(1.8) + 0.1 * math.log(0.2)
    assert design["ranking"][0]["information_nats"] == pytest.approx(expected)
    assert design["ranking"][1]["information_nats"] == pytest.approx(0)
    selection = study.taste(
        "select",
        dict(
            search=legacy["search_id"], reason="Maximize expected model information within budget"
        ),
    )
    receipt = finish(study, selection)
    observed = feedback(study, receipt)
    inputs = dict(search=legacy["search_id"], feedback=observed["id"])
    response = call(study, "oed", "observe", inputs)
    assert response["observed_value"] == pytest.approx(0.7259, abs=0.0001)
    assert response["posterior"][m1] == pytest.approx(0.9)
    with pytest.raises(ValueError, match="already exists"):
        call(study, "oed", "observe", inputs)
    later = [demo.candidate("candidate_k3", k=3), demo.candidate("candidate_k4", k=4)]
    search(study, identifier="search_repeat", candidates=later)
    ex.update(search="search_repeat", previous_experiment=receipt["id"])
    del ex["prior"], ex["prior_source"]
    for d, c in zip(ex["designs"], later, strict=False):
        d["candidate"] = c["candidate_id"]
    with pytest.raises(ValueError, match="complete registered experiment history"):
        call(study, "oed", "rank", ex)
    for d in ex["designs"]:
        for law in d["laws"].values():
            law.update(
                conditional_on=response["history"],
                conditioning="Fixed parameter example; conditional law unchanged",
            )
    conditional = call(study, "oed", "rank", ex)
    assert conditional["history"] == [receipt["id"]]
    assert conditional["prior"] == response["posterior"]
    assert conditional["ranking"][0]["information_nats"] < expected
    print(
        "OED real diffusion metric, EIG, posterior",
        response["observed_value"],
        expected,
        response["posterior"],
    )


def test_gaussian_observation_partition_integrates_tails():
    gaussian = dict(
        provenance="Analytic calibration",
        conditioning="Unit variance",
        gaussian_mixture=[dict(weight=0.75, mean=1, sd=1), dict(weight=0.25, mean=-1, sd=1)],
    )
    d = Design.model_validate(
        dict(
            candidate="c",
            metric="amplitude",
            metric_path=["result.json", "amplitude"],
            boundaries=[-8, 0, 8],
            laws={"a": gaussian, "b": gaussian},
        )
    )
    value = _design_value({"a": 0.6, "b": 0.4}, d.laws, d.boundaries)
    assert sum(value["predictive"]) == pytest.approx(1.0) and min(value["predictive"]) > 0
    assert value["information_nats"] == pytest.approx(0, abs=1e-12)


def test_repair_exhausted_domain_can_be_expanded(study):
    ex = ideas_schema("repair")["examples"]
    spec = ex["search"]
    spec["domains"]["step"].pop("small")
    frozen = call(study, "repair", "search", spec)
    assert frozen["status"] == "no_feasible_repair_in_declared_domain"
    expanded = call(study, "repair", "expand", ex["expand"])
    assert expanded["core_sha256"] == frozen["core_sha256"]
    assert expanded["proposals"][0]["plan"] == {"step": "implicit"}
    with pytest.raises(ValueError, match="current open revision"):
        call(study, "repair", "expand", ex["expand"])


def test_continuous_design_scores_and_updates_without_binning(study):
    register(study)
    legacy = search(study)
    names = ["mechanism_diffusion", "mechanism_damping"]
    spec = ideas_schema("oed")["examples"]["rank"]
    spec.update(search=legacy["search_id"], prior=dict.fromkeys(names, 0.5))
    for row, candidate, means in zip(
        spec["designs"], legacy["candidates"], ((0.7, 0.9), (0.83, 0.83)), strict=False
    ):
        row.pop("boundaries")
        row["candidate"] = candidate["candidate_id"]
        row["laws"] = {
            m: dict(
                gaussian_mixture=[dict(weight=1.0, mean=mu, sd=0.1)],
                provenance="Analytic scenario",
                conditioning="Prospective known noise scale",
            )
            for m, mu in zip(names, means, strict=False)
        }
    design = call(study, "oed", "rank", spec)
    best = design["ranking"][0]
    assert 0.33 < best["information_nats"] < 0.35
    assert best["numerical_error_estimate"] < 1e-7
    assert design["ranking"][1]["information_nats"] == pytest.approx(0, abs=1e-13)
    selection = study.taste(
        "select", dict(search=legacy["search_id"], reason="Compare the continuous model forecasts")
    )
    receipt = finish(study, selection)
    observed = feedback(study, receipt)
    result = call(
        study, "oed", "observe", dict(search=legacy["search_id"], feedback=observed["id"])
    )
    y = result["observed_value"]
    log_odds = ((y - 0.9) ** 2 - (y - 0.7) ** 2) / 0.02
    assert result["bin"] is None
    assert result["posterior"][names[0]] == pytest.approx(1 / (1 + math.exp(-log_odds)))
    print("Continuous EIG, observed posterior", best["information_nats"], result["posterior"])


def test_operator_search_receipts_bind_index_and_never_grant_worker_network(study, monkeypatch):
    import httpx

    from conjecture_solver import literature
    from conjecture_solver.scientific_ideas import (
        operator_literature_search,
        register_literature_receipt,
    )
    from conjecture_solver.scientific_state import transact

    calls = []

    def respond(request):
        calls.append(str(request.url))
        if request.url.host == "api.openalex.org":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/W1",
                            "title": "A diffusion model",
                            "publication_year": 2024,
                            "doi": "https://doi.org/10.0000/test",
                            "abstract_inverted_index": {"Use": [0], "Fourier": [1], "modes.": [2]},
                        }
                    ]
                },
            )
        raise httpx.ConnectError("Offline provider")

    monkeypatch.setattr(
        literature.PublicLiteratureSearchClient,
        "_client",
        lambda self: httpx.Client(transport=httpx.MockTransport(respond)),
    )
    query = dict(query="diffusion model", max_results=3)
    missing = call(study, "novelty", "search_sources", query)
    assert missing["status"] == "awaiting_operator_search" and not calls
    raw = operator_literature_search(study, **query)
    transact(
        study,
        "active",
        "ideas",
        "operator.literature",
        raw,
        lambda s: register_literature_receipt(s, raw),
    )
    count = len(calls)
    assert count == 3 and all("Distinguish+finite" not in url for url in calls)
    result = call(study, "novelty", "search_sources", query)
    assert len(calls) == count and result["diagnostics"]["partial_provider_failure"]
    ref = result["sources"][0]
    paper = dict(
        ideas_schema("novelty")["examples"]["index"]["papers"][0],
        id="diffusion",
        source=ref["url"],
        title=ref["title"],
        year=ref["publication_year"],
        receipt=result["id"],
        receipt_source_id=ref["id"],
        locator="abstract",
        idea_sentence="Use Fourier modes.",
    )
    assert (
        call(study, "novelty", "index", {"papers": [paper]})["source_checks"]["diffusion"]
        == "unreviewed_source_attributed_extraction"
    )
    call(study, "novelty", "index", {"papers": [
        dict(paper, id="unverified_quote", idea_sentence="A paraphrase needing semantic review.")
    ]})
    row = Journal(study, "active").snapshot("ideas")[1]["scimon_papers"]["unverified_quote"]
    assert not row["source_verification"]["quote_literal_match"]
    assert row["source_verification"]["source_abstract"]
    monkeypatch.setattr(
        literature.PublicLiteratureSearchClient,
        "_client",
        lambda self: httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(503))),
    )
    failure = operator_literature_search(study, "no network available")
    frozen = register_literature_receipt({}, failure)
    assert frozen["sources"] == [] and frozen["diagnostics"]["coverage"] == "providers_unavailable"
    assert not frozen["diagnostics"]["supports_absence_or_novelty_claim"]


@pytest.mark.parametrize("decision", ["default", "override", "uninformative", "over_budget"])
def test_active_oed_selection_uses_the_actual_registered_design(study, decision):
    register(study)
    legacy = search(study)
    candidates = legacy["candidates"]
    first, second = (c["candidate_id"] for c in candidates)
    assert legacy["recommended"] == first
    names = ["mechanism_diffusion", "mechanism_damping"]
    spec = ideas_schema("oed")["examples"]["rank"]
    spec.update(search=legacy["search_id"], prior=dict.fromkeys(names, 0.5))
    for idx, (row, candidate) in enumerate(zip(spec["designs"], candidates, strict=True)):
        law = next(iter(row["laws"].values()))
        masses = (0.9, 0.1) if idx == 1 and decision != "uninformative" else (0.5, 0.5)
        row.update(
            candidate=candidate["candidate_id"],
            boundaries=[0.8],
            laws={m: dict(law, mass=[a, 1 - a]) for m, a in zip(names, masses, strict=True)},
        )
    if decision == "over_budget":
        spec["budget"] = 1.5  # Excludes the first (2 s); admits the second (1 s).
    ranking = call(study, "oed", "rank", spec)
    selection = dict(search=legacy["search_id"], reason="Select using the registered comparison")
    if decision == "uninformative":
        assert ranking["recommended"] is None
        with pytest.raises(ValueError, match="No eligible candidate|no information|No informative"):
            study.taste("select", selection)
        assert study._taste_load()["searches"][legacy["search_id"]]["selected"] is None
        assert study._all("experiments") == []
        return
    assert ranking["recommended"] == second
    if decision == "over_budget":
        with pytest.raises(ValueError, match="constraints"):
            study.taste("select", dict(selection, candidate=first))
    if decision == "override":
        selection.update(candidate=first, reason="Use a validated baseline calibration on this run")
    chosen = study.taste("select", selection)
    assert chosen["candidate"] == (first if decision == "override" else second)
    assert chosen["adopted_recommendation"] == (decision != "override")
    saved = study._taste_load()["searches"][legacy["search_id"]]
    assert saved["heuristic_recommended"] == first and saved["recommended"] == second
    assert saved["selection"]["reason"] == selection["reason"]
    assert chosen["run_arguments"]["args"] == next(
        c["execution"]["args"] for c in candidates if c["candidate_id"] == chosen["candidate"]
    )
    receipt = finish(study, chosen)
    actual = feedback(study, receipt)
    assert actual["selected"] == chosen["candidate"] and actual["recommended"] == second
    assert actual["adopted"] == (decision != "override")
