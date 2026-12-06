"use strict";

// Polling replaces some panels. Keep the reader's state by stable record keys,
// including explicitly closed details (which an open-only set cannot represent).
window.SimjectureViewState = (() => {
  const selector = "[id], [data-key], [data-detail-key], [data-scroll-key]";
  const key = node => node.id ? `id:${node.id}`
    : node.dataset.key ? `key:${node.dataset.key}`
    : node.dataset.detailKey ? `detail:${node.dataset.detailKey}`
    : node.dataset.scrollKey ? `scroll:${node.dataset.scrollKey}` : null;
  const nodes = root => [["root", root], ...Array.from(
    root.querySelectorAll(selector), node => [key(node), node],
  )];

  function capture(root) {
    const active = document.activeElement;
    return new Map(nodes(root).map(([id, node]) => [id, {
      open: node.localName === "details" ? node.open : undefined,
      left: node.scrollLeft, top: node.scrollTop,
      focused: node === active,
      summaryFocused: node.localName === "details" && node.querySelector("summary") === active,
    }]));
  }

  function restore(root, saved) {
    if (!saved) return;
    const retained = nodes(root).filter(([id]) => saved.has(id));
    // Restore expansion before scroll so the content has its final dimensions.
    for (const [id, node] of retained) {
      const value = saved.get(id);
      if (value.open !== undefined) node.open = value.open;
    }
    for (const [id, node] of retained) {
      const value = saved.get(id);
      node.scrollLeft = value.left;
      node.scrollTop = value.top;
      if (document.activeElement === document.body) {
        const target = value.summaryFocused ? node.querySelector("summary") : value.focused ? node : null;
        target?.focus({preventScroll: true});
      }
    }
  }
  return {capture, restore};
})();

window.ExplorationTree = (() => {
  // i18n-technical-start: Historical receipt prefix matched before rendering localized copy.
  const checkFailurePrefix = "Evidence check failed (";
  // i18n-technical-end
  const kinds = {
    proposed: "workspace.explore.eventProposed", selected: "workspace.explore.eventSelected", pivot: "workspace.explore.eventPivot",
    reflection: "workspace.explore.eventReflection", experiment: "workspace.explore.eventExperiment", review: "workspace.explore.eventReview",
    review_feedback: "workspace.explore.review_feedback", operator_steer: "workspace.explore.eventOperator", intervention_response: "workspace.explore.eventResponse", delivery: "workspace.explore.eventDelivery",
  };
  const experimentTitleKeys = {
    experiment: "workspace.explore.experimentTitle.experiment",
    baseline: "workspace.explore.experimentTitle.baseline",
    diagnostic: "workspace.explore.experimentTitle.diagnostic",
    debug: "workspace.explore.experimentTitle.debug",
    comparison: "workspace.explore.experimentTitle.comparison",
    validation: "workspace.explore.experimentTitle.validation",
    timing: "workspace.explore.experimentTitle.timing",
    parity: "workspace.explore.experimentTitle.parity",
  };

  function element(tag, value, className) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (value !== undefined && value !== null) node.textContent = String(value);
    return node;
  }

  function label(tag, key) {
    return SimjectureI18n.text(element(tag), key);
  }

  const demoNodes = {
    root: ["workspace.pendulum.goal", "workspace.pendulum.card.root"],
    direction_calibration: ["workspace.pendulum.control.title", "workspace.pendulum.card.control"],
    direction_resolution: ["workspace.pendulum.release.title", "workspace.pendulum.card.release"],
    direction_timer_calibration: ["workspace.pendulum.timer.title", "workspace.pendulum.card.timer"],
  };
  const demoText = new Map(Object.entries(window.SimjectureMessages)
    .filter(([key]) => key.startsWith("workspace.pendulum.") && !key.startsWith("workspace.pendulum.card."))
    .map(([key, values]) => [values.en, key]));
  function isPendulumDemo(tree) {
    const expected = window.SimjectureMessages["workspace.pendulum.goal"]?.en;
    return !!expected && tree?.goal === expected && tree.nodes?.some(node =>
      node.id === "direction_calibration" &&
      node.title === window.SimjectureMessages["workspace.pendulum.control.title"]?.en);
  }

  function demoCopy(tree, value) {
    const key = isPendulumDemo(tree) && demoText.get(value);
    return key ? SimjectureI18n.message(key) : value;
  }

  function status(value) {
    const node = element("span", undefined, "exploration-state");
    const key = kinds[value] || "workspace.explore." + value;
    SimjectureI18n.bindText(node, () => {
      const translated = SimjectureI18n.t(key);
      return translated === key ? SimjectureI18n.label(value, value || "") : translated;
    });
    return node;
  }

  function field(host, name, value) {
    if (value === undefined || value === null || value === "") return;
    const line = element("div", undefined, "exploration-field");
    line.append(label("strong", name), element("span", value));
    host.append(line);
  }

  function entries(host, title, values) {
    if (!values?.length) return;
    host.append(label("h5", title));
    const list = element("ul");
    for (const value of values) list.append(element("li", value));
    host.append(list);
  }

  function forecasts(host, node, display) {
    const outcomes = Object.entries(node.outcomes || {});
    if (!outcomes.length && !node.resolution && !node.discrimination_test) return;
    const section = element("section");
    section.dataset.forecasts = node.id;
    section.append(label("h5", "workspace.explore.forecasts"));
    if (node.resolution) {
      const {predicted_difference, measurement_resolution, unit} = node.resolution;
      field(section, "workspace.explore.predictedDifference", `${predicted_difference} ${display(unit)}`);
      field(section, "workspace.explore.instrumentResolution", `${measurement_resolution} ${display(unit)}`);
    }
    if (node.discrimination_test) {
      field(section, "workspace.explore.discriminatingParameter", display(node.discrimination_test.parameter));
      field(section, "workspace.explore.decisionThreshold", display(node.discrimination_test.threshold));
      field(section, "workspace.explore.oppositeDecisions", display(node.discrimination_test.opposite_decisions));
    }
    if (outcomes.length) {
      const list = element("ul");
      for (const [id, outcome] of outcomes) {
        const row = element("li");
        row.dataset.outcome = id;
        row.append(element("strong", display(id)));
        field(row, "workspace.explore.ifObserved", display(outcome.prediction));
        field(row, "workspace.explore.actionIfObserved", display(outcome.decision));
        field(row, "workspace.explore.forecastProbability", outcome.probability);
        list.append(row);
      }
      section.append(list);
    }
    host.append(section);
  }

  function observations(host, row, selectors = {}) {
    const metrics = Object.entries(row.observed_metrics || {});
    if (metrics.length) {
      const list = element("dl", undefined, "exploration-metrics");
      for (const [name, value] of metrics) {
        list.append(element("dt", name));
        const item = element("dd");
        const output = element("output", typeof value === "number" && !Number.isInteger(value)
          ? Number(value.toPrecision(6)) : typeof value === "object" ? JSON.stringify(value) : value);
        output.title = String(value);
        item.append(output);
        const source = selectors[name];
        if (Array.isArray(source) && source.length === 2) {
          item.append(label("small", "workspace.explore.source"), element("code", source.join(" → ")));
        }
        list.append(item);
      }
      host.append(label("h5", "workspace.explore.measurements"), list);
    }
    entries(host, "workspace.explore.outputs", row.outputs);
  }

  function records(host, title, rows, getID, selectors, display = value => value) {
    if (!rows?.length) return;
    host.append(label("h5", title));
    const list = element("ul");
    for (const row of rows) {
      const item = element("li");
      item.dataset.receipt = getID(row);
      item.append(element("code", getID(row)), status(row.status));
      observations(item, row, selectors);
      if (row.conclusion || row.reason) {
        const reasonKeys = {
          "Host verified exploratory output fields": "workspace.explore.checkedDiagnosticFields",
          "Some exploratory fields were checked; others are unavailable": "workspace.explore.partialDiagnosticFields",
          "Host verified the recorded artifacts": "workspace.explore.checkedArtifactFields",
          "Execution succeeded; measurement fields are not registered": "workspace.explore.awaitingMeasurementFields",
          failed: "status.failed",
        };
        const reason = !row.conclusion && (
          row.reason_code === "measurement_not_registered"
            ? "workspace.explore.awaitingMeasurementFields" : reasonKeys[row.reason]
        );
        item.append(reason ? label("p", reason) : element("p", display(row.conclusion || row.reason)));
        if (Object.keys(row.measurement_errors || {}).length) {
          item.append(label("p", "workspace.explore.unavailableMeasurements"));
          for (const [name, detail] of Object.entries(row.measurement_errors)) {
            item.append(element("p", name + ": " + detail));
          }
        }
      }
      list.append(item);
    }
    host.append(list);
  }

  function outcomeCode(value) {
    const key = "workspace.explore." + value;
    return window.SimjectureMessages[key] ? SimjectureI18n.t(key)
      : SimjectureI18n.label(value, value.replaceAll("_", " "));
  }

  function latest(rows, time) {
    return rows.reduce((best, row) => !best || time(row) > time(best) ? row : best, null);
  }

  function terminal(value) {
    return ["budget_exhausted", "completed", "cancelled", "failed"].includes(value);
  }

  function runOutcome(tree, engine, open, key, display) {
    const childClaim = tree.claim && tree.claim.id !== "root";
    const ended = terminal(engine.status);
    if (!ended && !tree.delivery && !tree.review_feedback?.length) return null;
    const section = element("section", undefined, "exploration-outcome");
    section.append(label("h4", "workspace.explore.runOutcome"));
    const facts = element("dl", undefined, "exploration-outcome-facts");
    function fact(title, value) {
      if (value) facts.append(label("dt", title), element("dd", outcomeCode(value)));
    }
    if (ended) fact("workspace.explore.runStatus", engine.status);
    fact(childClaim ? "workspace.explore.claimDisposition" : "workspace.explore.originalClaim",
      childClaim ? tree.disposition : engine.original_disposition);
    const currentReview = latest((engine.report_assessments || []).filter(row =>
      row.source_report === "research/RESULTS.md" && row.current_report_unchanged === true &&
      row.status === "resolved" && row.assessment?.decision), row => row.resolved_at || 0);
    if (!childClaim) fact("workspace.explore.currentReport", currentReview?.assessment.decision);
    if (tree.delivery) fact("workspace.explore.handoffReview", tree.delivery.report_review?.status);
    if (!childClaim && engine.finalization?.phase === "finished") {
      fact("workspace.explore.protectedFinalization", engine.finalization.report_status);
    }
    if (facts.childElementCount) section.append(facts);
    const director = childClaim ? null : latest(engine.director_decisions || [], row => row.created_at || 0);
    if (tree.delivery) entries(section, "workspace.explore.treeOpen", tree.delivery.open_questions?.map(display));
    if (director?.next_action) field(section, "workspace.explore.directorNext", director.next_action);
    if (director?.rationale || tree.review_feedback?.length || tree.delivery?.continuation_assessment?.tests?.length) {
      const details = element("details");
      details.dataset.key = key + "-decision";
      details.open = open.has(details.dataset.key);
      details.append(label("summary", "workspace.explore.decisionRecord"));
      field(details, "workspace.explore.directorReason", director?.rationale);
      for (const feedback of tree.review_feedback || []) {
        const review = element("section");
        if (feedback.review) review.append(element("code", feedback.review));
        entries(review, "workspace.explore.evidenceGaps", feedback.evidence_gaps);
        field(review, "workspace.explore.reviewerNext", feedback.next_test);
        details.append(review);
      }
      for (const action of tree.delivery?.continuation_assessment?.tests || []) {
        const item = element("section");
        field(item, "workspace.explore.followup", action.test);
        field(item, "workspace.explore.blocker", action.blocker);
        field(item, "workspace.explore.reconsider", action.reconsider_when);
        details.append(item);
      }
      section.append(details);
    }
    return section.childElementCount > 1 ? section : null;
  }

  function eligibleDirections(tree, nodes, selectNode, display, inspector) {
    const choices = (tree.ranking || []).filter(row => row.eligible === true && nodes.has(row.direction));
    if (!choices.length || tree.delivery) return null;
    const section = element("section", undefined, "exploration-choices");
    section.append(label("h4", "workspace.explore.eligibleDirections"));
    const list = element("ul");
    for (const row of choices) {
      const node = nodes.get(row.direction);
      const item = element("li");
      const button = element("button", display(node.title), "secondary");
      button.type = "button";
      button.onclick = () => {
        selectNode(node.id);
        inspector.scrollIntoView({block: "nearest"});
        inspector.querySelector("details:not([hidden]) > summary")?.focus({preventScroll: true});
      };
      item.append(button);
      if (Number.isFinite(row.estimated_seconds)) {
        const cost = element("span");
        SimjectureI18n.text(cost, "workspace.explore.forecastSeconds", {seconds: Math.ceil(row.estimated_seconds)});
        item.append(cost);
      }
      list.append(item);
    }
    section.append(list);
    return section;
  }

  function earlyHandoff(tree, key, open) {
    const request = tree.handoff_request;
    const source = tree.delivery?.handoff_source;
    if (!request && (!source || source === "legacy")) return null;
    const section = element("section", undefined, "exploration-handoff-decision");
    section.append(label("h4", "workspace.explore.earlyHandoff"));
    const decisions = {
      pending: "workspace.explore.awaitingDirector", continue: "workspace.explore.continueResearch",
      stale: "workspace.explore.outdatedRequest", accepted: "workspace.explore.handoffApproved",
      cutoff: "workspace.explore.cutoffRequest", superseded: "workspace.explore.supersededRequest",
    };
    const sources = {
      independent_director: "workspace.explore.byDirector", worker_only: "workspace.explore.byWorker",
      compute_cutoff: "workspace.explore.atCutoff",
    };
    function showRequest(host, row) {
      const labelKey = decisions[row.status];
      if (labelKey) host.append(label("strong", labelKey));
      if (!tree.delivery) field(host, "workspace.explore.proposedHandoff", row.proposal?.summary);
      field(host, "workspace.explore.directorReason", row.assessment?.rationale);
      field(host, "workspace.explore.directorTest", row.assessment?.next_test);
      const references = [...new Set([row.id, row.assessment?.director_ref,
        ...(row.assessment?.evidence_refs || [])].filter(Boolean))];
      if (references.length) {
        const meta = element("details", undefined, "exploration-review-refs");
        meta.dataset.key = key + "-handoff-refs-" + row.id;
        meta.open = open.has(meta.dataset.key);
        meta.append(label("summary", "workspace.explore.reviewRecords"));
        references.forEach((ref, i) => {
          if (i) meta.append(document.createTextNode(" · "));
          meta.append(element("code", ref));
        });
        host.append(meta);
      }
    }
    if (request) showRequest(section, request);
    if (source && sources[source]) {
      field(section, "workspace.explore.handoffRoute", SimjectureI18n.t(sources[source]));
    }
    if (tree.handoff_review_history?.length) {
      const details = element("details");
      details.dataset.key = key + "-handoff-history";
      details.open = open.has(details.dataset.key);
      details.append(label("summary", "workspace.explore.earlierRequests"));
      const list = element("ol");
      for (const row of tree.handoff_review_history) {
        const item = element("li");
        showRequest(item, row);
        list.append(item);
      }
      details.append(list);
      section.append(details);
    }
    return section;
  }

  function delivery(host, row, nodes, selectDirection, display, hasOutcome, open, key) {
    const panel = element("section", undefined, "exploration-delivery");
    panel.append(label("h4", "workspace.explore.treeDelivery"));
    if (row.status) panel.append(status(row.status));
    if (!hasOutcome && row.report_review?.status) {
      const review = element("div");
      review.append(label("strong", "workspace.explore.handoffReview"), status(row.report_review.status));
      panel.append(review);
    }
    panel.append(element("p", display(row.summary)));
    const evidence = element("details", undefined, "exploration-delivery-evidence");
    evidence.dataset.key = key + "-delivery-evidence";
    evidence.open = open.has(evidence.dataset.key);
    const evidenceHeading = element("summary");
    SimjectureI18n.text(evidenceHeading, "monitor.evidenceReceipts", {count: (row.results || []).length});
    evidence.append(evidenceHeading);
    for (const result of row.results || []) {
      const entry = element("div", undefined, "exploration-field");
      entry.append(status(result.kind || result.type || result.status));
      const refs = [result.experiment, result.review, ...(result.evidence_refs || []),
        ...(result.experiments || [])].filter(Boolean);
      for (const ref of new Set(refs)) {
        const target = Array.from(host.querySelectorAll(".exploration-inspector [data-receipt]"))
          .find(item => item.dataset.receipt === ref);
        if (!target) {
          entry.append(element("code", ref));
          continue;
        }
        const button = element("button", ref, "secondary");
        button.type = "button";
        button.onclick = () => {
          const details = target.closest("details");
          selectDirection(details.dataset.inspectorNode, true);
          details.open = true;
          target.scrollIntoView({block: "center"});
        };
        entry.append(button);
      }
      observations(entry, result, nodes.get(result.direction)?.metrics);
      if (result.conclusion || result.statement) entry.append(element("p", result.conclusion || result.statement));
      evidence.append(entry);
    }
    if (row.results?.length) panel.append(evidence);
    const theory = row.theory_candidate;
    if (theory) {
      const candidate = element("section", undefined, "exploration-theory");
      candidate.append(label("h5", "workspace.explore.theoryCandidate"), element("strong", theory.title), status(theory.status));
      for (const [heading, value] of [
        ["workspace.explore.mechanism", theory.mechanism], ["workspace.explore.domain", theory.domain], ["workspace.explore.rival", theory.rival_explanation],
        ["workspace.explore.prediction", theory.discriminating_prediction], ["workspace.explore.rivalPrediction", theory.rival_prediction],
        ["workspace.explore.falsifier", theory.falsifier],
      ]) field(candidate, heading, value);
      entries(candidate, "workspace.explore.validationConditions", Array.isArray(theory.validation_conditions)
        ? theory.validation_conditions : [theory.validation_conditions].filter(Boolean));
      entries(candidate, "workspace.explore.treeEvidence", theory.verified_observation_refs);
      records(candidate, "workspace.explore.treeReview", theory.related_claim_reviews, r => r.review);
      for (const [receipt, explanation] of Object.entries(theory.explained_observations || {})) {
        const line = element("p", explanation);
        line.prepend(element("code", receipt), document.createTextNode(" "));
        candidate.append(line);
      }
      panel.append(candidate);
    }
    entries(panel, "workspace.explore.limitations", row.limitations?.map(display));
    if (!hasOutcome) entries(panel, "workspace.explore.treeOpen", row.open_questions?.map(display));
    host.append(panel);
  }

  function goalSearch(tree, open, key) {
    const free = tree.free_exploration;
    if (!free) return null;
    const panel = element("section", undefined, "exploration-outcome");
    panel.dataset.goalSearch = "true";
    panel.append(label("h4", "workspace.free.contract"));
    panel.append(label("p", free.goal_answered ? "workspace.free.answered" : "workspace.free.unanswered"));
    const completion = free.completion;
    if (completion?.available) {
      const score = element("section", undefined, "goal-completion-score");
      score.dataset.goalCompletion = "true";
      field(score, "workspace.free.completionProvisional", `${completion.provisional_score} / 100`);
      field(score, "workspace.free.completionReviewed", `${completion.reviewed_score} / 100`);
      score.append(label("p", "workspace.free.completionMeaning"));
      for (const item of completion.criteria) {
        score.append(element("p", `${item.description}: ${Math.round(100 * item.provisional)}% / ${Math.round(100 * item.reviewed)}%`));
      }
      const support = completion.research_support;
      if (support?.main_proposition) field(score, "workspace.free.mainProposition", support.main_proposition);
      for (const [kind, profile] of [["provisional", support?.provisional], ["reviewed", support?.reviewed]]) {
        if (!profile) continue;
        const block = element("section");
        block.dataset.researchSupport = kind;
        block.append(label("h4", "workspace.free.support." + kind));
        field(block, "workspace.free.support.main", `${Math.round(profile.main_support.support * 100)} / 100`);
        field(block, "workspace.free.support.refutation", `${Math.round(profile.main_refutation.support * 100)} / 100`);
        field(block, "workspace.free.support.adequacy", `${Math.round(profile.evidence_adequacy * 100)} / 100`);
        block.append(element("p", profile.strongest_conclusion));
        for (const goal of Array.isArray(profile.comparable_goals) ? profile.comparable_goals : []) {
          field(block, "workspace.free.support.comparable", `${Math.round(goal.support * 100)} / 100 · ${goal.statement}`);
        }
        score.append(block);
      }
      panel.append(score);
    }
    if (free.jump?.config.enabled) {
      const jump = element("section");
      jump.dataset.jumpExecution = "true";
      jump.append(label("h4", "workspace.free.jumpEnabled"));
      field(jump, "workspace.free.jumpContribution", free.jump.config.contribution_threshold);
      field(jump, "workspace.free.jumpSuccess", free.jump.config.success_probability_threshold);
      if (free.jump.recommended) field(jump, "workspace.free.jumpRecommended", free.jump.recommended);
      for (const trial of free.jump.experiments) {
        const row = element("p", `${trial.direction} · ${trial.experiment} · `);
        row.append(label("span", "workspace.free.jumpAudit." + trial.audit.status));
        jump.append(row);
      }
      panel.append(jump);
    }
    if (free.parallel_proof) {
      const proof = free.parallel_proof;
      const tracks = element("section");
      tracks.dataset.parallelProof = "true";
      tracks.append(label("h4", "workspace.free.parallelProof"));
      field(tracks, "workspace.free.falsificationTrack", tree.phase);
      field(tracks, "workspace.free.proofTrack", proof.status);
      field(tracks, "workspace.free.experiments", proof.experiments.length);
      if (proof.last_error) tracks.append(element("p", proof.last_error));
      const link = element("a");
      link.href = proof.monitor_url;
      link.append(label("span", "workspace.free.proofResults"));
      tracks.append(link);
      panel.append(tracks);
    }
    const budget = free.budget;
    field(panel, "workspace.free.experiments", `${budget.admitted_experiments} / ${budget.max_experiments}`);
    field(panel, "workspace.free.branches", `${budget.directions} / ${budget.max_directions}`);
    field(panel, "workspace.free.revisions", `${budget.decomposition_revisions} / ${budget.max_decompositions}`);
    if (free.goal_review) {
      field(panel, "workspace.free.synthesis", free.goal_review.assessment.answer);
      entries(panel, "workspace.explore.treeOpen", free.goal_review.assessment.unresolved_questions);
      entries(panel, "workspace.free.nextDecomposition", free.goal_review.assessment.next_decomposition);
    }
    const history = element("details");
    history.dataset.key = key + "-macro-history";
    history.open = open.has(history.dataset.key);
    history.append(label("summary", "workspace.free.researchStructure"));
    for (const revision of free.decomposition_history) {
      const row = element("section");
      row.append(element("strong", `${revision.revision}. ${revision.rationale}`));
      entries(row, "workspace.free.subproblems", revision.subproblems.map(p => p.question));
      entries(row, "workspace.explore.treeEvidence", revision.evidence_refs);
      history.append(row);
    }
    panel.append(history);
    const shared = free.cross_branch_inferences.filter(row => row.shared);
    if (shared.length) {
      const detail = element("details");
      detail.dataset.key = key + "-shared-evidence";
      detail.open = open.has(detail.dataset.key);
      detail.append(label("summary", "workspace.free.sharedEvidence"));
      detail.append(label("p", "workspace.free.provisional"));
      for (const row of shared) {
        const line = element("p", `${row.source_direction} → ${row.direction}: ${row.hypothesis} `);
        line.append(status(row.result), element("code", ` ${row.experiment}`));
        detail.append(line);
      }
      panel.append(detail);
    }
    return panel;
  }

  function render(host, tree, options = {}) {
    const key = options.key || "explore";
    if (host.dataset.treeKey !== key) {
      // A failed render must not leave another study under the new selector.
      host.replaceChildren();
      delete host.explorationSignature;
      delete host.dataset.selectedNode;
      delete host.dataset.treeKey;
    }
    const open = options.openDetails || new Set(
      Array.from(host.querySelectorAll("details[open]"), node => node.dataset.key)
    );
    const demo = isPendulumDemo(tree);
    const originals = new Set();
    const original = value => {
      const key = demo && demoText.get(value);
      if (!key) return value;
      originals.add(value);
      return SimjectureI18n.t(key);
    };
    const previous = options.selectedNode || (host.dataset.treeKey === key ? host.dataset.selectedNode : null);
    const sig = JSON.stringify([key, Boolean(options.onGuide), SimjectureI18n.getLanguage(), tree.nodes, tree.edges, tree.active, tree.phase,
      tree.constraints, tree.events, tree.interventions, tree.delivery, tree.review_feedback, tree.selections, tree.reflections, tree.ranking,
      tree.handoff_request, tree.handoff_review_history, tree.free_exploration,
      tree.structure, tree.diagram, Boolean(options.onStructureChange),
      options.engine?.status, options.engine?.original_disposition, options.engine?.report_assessments,
      options.engine?.director_decisions, options.engine?.finalization]);
    if (host.explorationSignature === sig && host.childElementCount) return;
    const view = host.dataset.treeKey === key ? window.SimjectureViewState.capture(host) : null;
    host.refreshExplorationLanguage = () => render(host, tree, {
      ...options, selectedNode: host.dataset.selectedNode, openDetails: null,
    });
    host.classList.add("exploration-tree");
    const ui = document.createDocumentFragment();
    const nodes = new Map((tree.nodes || []).map(node => [node.id, node]));
    const nodeTitle = node => node.title_source === "fallback"
      ? SimjectureI18n.t(experimentTitleKeys[node.purpose] || experimentTitleKeys.experiment, {number: node.experiment_number})
      : original(node.title);
    const header = element("header", undefined, "exploration-heading");
    const stats = element("span");
    const checked = new Set();
    const diagnostics = new Set();
    for (const node of nodes.values()) {
      for (const row of node.observations || []) {
        if (row.status === "checked_observation") checked.add(row.experiment);
        if (row.status === "checked_diagnostic") diagnostics.add(row.experiment);
      }
    }
    const directions = Array.from(nodes.values()).filter(node => node.kind === "direction").length;
    if (!directions && tree.claim && (tree.diagram || tree.nodes.some(node => ["experiment", "step"].includes(node.kind)))) {
      const root = nodes.get(tree.root);
      SimjectureI18n.text(stats, "workspace.explore.claimCounts", {
        experiments: new Set([...(root?.evidence_refs || []),
          ...(root?.current_experiments || []).map(row => row.id)]).size,
        reviews: root?.review_refs?.length || 0,
      });
    } else SimjectureI18n.text(stats, "workspace.explore.counts", {
      directions, observations: checked.size,
    });
    const headingKey = tree.structure?.mode === "brief" ? "workspace.explore.briefGraph" : "workspace.explore.tree";
    header.append(label("h3", headingKey), stats);
    if (tree.structure) {
      const choice = element("label", undefined, "exploration-structure-choice");
      choice.append(label("span", "workspace.explore.structure"));
      const select = element("select");
      select.dataset.structurePreference = "true";
      SimjectureI18n.attribute(select, "aria-label", () => SimjectureI18n.t("workspace.explore.structure"));
      for (const value of ["auto", "macro", "brief"]) {
        const option = label("option", "workspace.explore.structure." + value);
        option.value = value;
        select.append(option);
      }
      select.value = tree.structure.preference;
      select.disabled = !options.onStructureChange;
      const result = element("span");
      result.setAttribute("role", "status");
      select.onchange = async () => {
        select.disabled = true;
        try { await options.onStructureChange(select.value); }
        catch (error) { result.textContent = error.message; select.value = tree.structure.preference; }
        finally { select.disabled = !options.onStructureChange; }
      };
      choice.append(select, result);
      header.append(choice);
    }
    if (diagnostics.size) {
      const diagnosticStats = element("span");
      SimjectureI18n.text(diagnosticStats, "monitor.diagnosticCount", {count: diagnostics.size});
      header.append(diagnosticStats);
    }
    ui.append(header);
    if (tree.structure?.pending) ui.append(label("p", "workspace.explore.structurePending"));
    const goal = tree.structure?.mode === "brief" ? null : goalSearch(tree, open, key);
    if (goal) ui.append(goal);
    const children = new Map();
    for (const edge of tree.edges || []) {
      if (!nodes.has(edge.source) || !nodes.has(edge.target)) continue;
      if (!children.has(edge.source)) children.set(edge.source, []);
      children.get(edge.source).push(edge.target);
    }
    const canvas = element("div", undefined, "exploration-canvas");
    canvas.dataset.scrollKey = key + "-canvas";
    const top = element("ul", undefined, "exploration-branches");
    canvas.tabIndex = 0;
    canvas.setAttribute("role", "region");
    SimjectureI18n.attribute(canvas, "aria-label", () => SimjectureI18n.t(headingKey));
    canvas.append(top);
    const inspector = element("section", undefined, "exploration-inspector");
    const controls = new Map();
    function selectNode(id, focusCard = false) {
      host.dataset.treeKey = key;
      host.dataset.selectedNode = id;
      for (const [target, entry] of controls) {
        entry.button.setAttribute("aria-pressed", String(target === id));
        entry.panel.hidden = target !== id;
      }
      if (focusCard) controls.get(id)?.button.focus({preventScroll: true});
    }
    const visited = new Set();
    const stack = [[tree.root, top]];
    while (stack.length) {
      const [id, parent] = stack.pop();
      const node = nodes.get(id);
      if (!node || visited.has(id)) continue;
      visited.add(id);
      const item = element("li", undefined, "exploration-branch");
      item.dataset.explorationNode = id;
      const details = element("details");
      details.dataset.key = key + "-direction-" + id;
      details.open = true;
      const button = element("button", undefined, "exploration-node-card");
      button.dataset.key = key + "-node-" + id;
      button.type = "button";
      const title = nodeTitle(node);
      const [fullKey, shortKey] = demo && Object.hasOwn(demoNodes, id) ? demoNodes[id] : [];
      const short = shortKey && node.title === window.SimjectureMessages[fullKey]?.en
        ? SimjectureI18n.t(shortKey) : title;
      button.title = title;
      button.setAttribute("aria-label", title);
      button.append(element("strong", short), status(node.status));
      if (node.experiment_number && node.title_source !== "fallback") {
        const number = element("small");
        SimjectureI18n.text(number, "workspace.explore.experimentNumber", {number: node.experiment_number});
        button.append(number);
      }
      const currentExperiments = node.current_experiments || [];
      if (currentExperiments.length) {
        const execution = element("small", undefined, "exploration-pending");
        SimjectureI18n.text(execution, "workspace.explore.executingExperiments", {count: currentExperiments.length});
        button.append(execution);
      }
      if (tree.active === id && node.status !== "closed" && !tree.delivery &&
          !terminal(options.engine?.status)) {
        button.append(label("small", "workspace.explore.treeActive"));
      }
      button.onclick = () => selectNode(id);
      const summary = element("summary", title);
      details.append(summary);
      details.dataset.inspectorNode = id;
      controls.set(id, {button, panel: details});
      if (currentExperiments.length) {
        entries(details, "workspace.explore.currentExperiments", currentExperiments.map(row => row.id));
      }
      if (id === tree.root) field(details, "workspace.explore.scope", original(tree.constraints?.operator_protocol));
      else {
        const selection = (tree.selections || []).filter(row => row.direction === id).at(-1);
        const reflection = (tree.reflections || []).filter(row => row.direction === id).at(-1);
        if (selection || reflection) {
          field(details, "workspace.explore.treeReason", original(selection?.reason));
          field(details, "workspace.explore.finding", original(reflection?.finding));
          field(details, "workspace.explore.nextQuestion", original(reflection?.next_question));
        }
        field(details, "workspace.explore.question", original(node.question));
        field(details, "workspace.explore.stepSummary", original(node.summary));
        field(details, "workspace.explore.goalLink", original(node.goal_link));
        if (node.kind === "subproblem") {
          entries(details, "workspace.free.successCriteria", node.success_criteria);
          entries(details, "workspace.free.hypotheses", node.hypotheses.map(h => h.statement));
        }
        field(details, "workspace.explore.decisionTarget", original(node.decision_target));
        field(details, "workspace.explore.mechanism", original(node.mechanism));
        field(details, "workspace.explore.observable", original(node.observable));
        field(details, "workspace.explore.test", original(node.test));
        entries(details, "workspace.explore.controls", node.controls?.map(original));
        entries(details, "workspace.explore.basis", node.basis_refs);
        forecasts(details, node, original);
      }
      if (node.program) {
        const program = element("details");
        program.dataset.key = key + "-program-" + id;
        program.append(label("summary", "workspace.explore.executionDetails"));
        field(program, "workspace.explore.programSource", node.program.source);
        if (node.program.args?.length) field(program, "workspace.explore.programArguments", JSON.stringify(node.program.args));
        field(program, "workspace.explore.runKey", node.program.key);
        details.append(program);
      }
      const evidence = node.observations || [];
      if (evidence.length) records(details, "workspace.explore.treeEvidence", evidence, r => r.experiment, node.metrics, original);
      else entries(details, "workspace.explore.treeEvidence", node.evidence_refs);
      const reviews = node.reviews || [];
      if (reviews.length) records(details, "workspace.explore.treeReview", reviews, r => r.review);
      else entries(details, "workspace.explore.treeReview", node.review_refs);
      for (const instruction of tree.interventions || []) {
        if (instruction.direction !== id) continue;
        const intervention = element("section", undefined, "exploration-intervention");
        intervention.dataset.intervention = instruction.id;
        intervention.append(label("strong", "workspace.explore.instruction"), status(instruction.status));
        intervention.append(element("p", instruction.summary));
        if (instruction.response) {
          field(intervention, "workspace.explore.responseReason", instruction.response.reason);
          field(intervention, "workspace.explore.nextAction", instruction.response.next_action);
        }
        details.append(intervention);
      }
      if (options.onGuide && !["subproblem", "step"].includes(node.kind)) {
        const button = label("button", "workspace.explore.treeFocus");
        button.className = "secondary";
        button.type = "button";
        button.onclick = () => options.onGuide(node, button);
        details.append(button);
      }
      item.append(button);
      inspector.append(details);
      parent.append(item);
      const descendants = children.get(id) || [];
      if (descendants.length) {
        const nested = element("ul");
        item.append(nested);
        for (let i = descendants.length - 1; i >= 0; i--) stack.push([descendants[i], nested]);
      }
    }
    selectNode(nodes.has(previous) ? previous : (tree.active || tree.root));
    ui.append(canvas);
    if (nodes.size <= 1) {
      const note = element("p");
      note.append(label("span", "workspace.explore.treeEmpty"), status(tree.phase));
      ui.append(note);
    }
    const handoffDecision = earlyHandoff(tree, key, open);
    if (handoffDecision) ui.append(handoffDecision);
    if (!terminal(options.engine?.status)) {
      const choices = eligibleDirections(tree, nodes, selectNode, original, inspector);
      if (choices) ui.append(choices);
    }
    const outcome = options.engine && runOutcome(tree, options.engine, open, key, original);
    if (outcome) ui.append(outcome);
    ui.append(inspector);
    if (tree.events?.length) {
      const log = element("details", undefined, "exploration-events");
      log.dataset.key = key + "-exploration-events";
      log.open = open.has(log.dataset.key);
      log.append(label("summary", "workspace.explore.treeEvents"));
      const list = element("ol");
      for (const event of tree.events) {
        const item = element("li");
        item.dataset.explorationEvent = event.kind;
        item.append(status(event.kind));
        const titles = [event.source, event.target].filter(Boolean).map(id => nodes.has(id) ? nodeTitle(nodes.get(id)) : id);
        if (titles.length) item.append(element("strong", titles.join(" → ")));
        else if (nodes.has(event.node_id)) item.append(element("strong", nodeTitle(nodes.get(event.node_id))));
        if (event.record_id) item.append(element("code", event.record_id));
        if (event.summary) {
          const messages = {
            "Host verified exploratory output fields": "workspace.explore.checkedDiagnosticFields",
          "Some exploratory fields were checked; others are unavailable": "workspace.explore.partialDiagnosticFields",
            "Host verified the recorded artifacts": "workspace.explore.checkedArtifactFields",
            "Execution succeeded; measurement fields are not registered": "workspace.explore.awaitingMeasurementFields",
          };
          const message = messages[event.summary];
          if (message) item.append(label("p", message));
          else if (event.kind === "experiment" && event.summary.startsWith(checkFailurePrefix)) {
            const line = label("p", "workspace.explore.historicalCheckFailure");
            line.title = event.summary;
            item.append(line);
            const current = tree.nodes.flatMap(node => node.observations || [])
              .find(row => row.experiment === event.record_id);
            if (current) item.append(label("span", "workspace.explore.currentRecordStatus"), status(current.status));
          } else item.append(element("p", original(event.summary)));
        }
        list.append(item);
      }
      log.append(list);
      ui.append(log);
    }
    if (tree.delivery) delivery(ui, tree.delivery, nodes, selectNode, original, Boolean(outcome), open, key);
    if (originals.size && SimjectureI18n.getLanguage() !== "en") {
      const source = element("details", undefined, "exploration-original");
      source.dataset.key = key + "-source";
      source.open = open.has(source.dataset.key);
      source.append(label("summary", "workspace.explore.sourceText"));
      const list = element("ul");
      list.lang = "en";
      for (const value of originals) list.append(element("li", value));
      source.append(list);
      ui.append(source);
    }
    host.replaceChildren(ui);
    window.SimjectureViewState.restore(host, view);
    host.explorationSignature = sig;
  }

  function renderClaims(host, trees, options = {}) {
    const ids = Object.keys(trees || {});
    if (!ids.length) {
      host.replaceChildren();
      return;
    }
    const key = options.key || "explore";
    if (host.dataset.claimSelectionKey !== key || host.claimTreeHost?.parentNode !== host) {
      host.replaceChildren();
      host.classList.remove("exploration-tree");
      delete host.refreshExplorationLanguage;
      delete host.explorationSignature;
      delete host.dataset.treeKey;
      host.claimNodes = new Map();
      host.claimChoices = element("div", undefined, "claim-exploration-choices");
      host.claimChoices.setAttribute("role", "group");
      SimjectureI18n.attribute(host.claimChoices, "aria-label", () => SimjectureI18n.t("workspace.explore.chooseClaim"));
      host.claimTreeHost = element("section", undefined, "exploration-tree");
      host.append(label("h4", "workspace.explore.chooseClaim"), host.claimChoices,
        label("p", "workspace.explore.claimTreeHelp"), host.claimTreeHost);
      host.dataset.claimSelectionKey = key;
      delete host.dataset.selectedClaim;
    }
    const treeHost = host.claimTreeHost;
    const previous = options.selectedClaim || host.dataset.selectedClaim;
    let selected = ids.includes(previous) ? previous : ids.includes("root") ? "root" : ids[0];
    const choicesSignature = JSON.stringify(ids.map(id => [id, trees[id].claim?.statement]));
    if (host.claimChoicesSignature !== choicesSignature || !host.claimChoices.childElementCount) {
      host.claimChoices.replaceChildren(...ids.map(id => {
        const statement = trees[id].claim?.statement || id;
        const button = element("button", undefined, "secondary");
        button.append(element("span", statement, "claim-choice-statement"));
        button.title = statement;
        button.type = "button";
        button.dataset.claimChoice = id;
        button.dataset.key = key + "-claim-" + id;
        return button;
      }));
      host.claimChoicesSignature = choicesSignature;
    }
    const draw = id => {
      if (treeHost.dataset.selectedNode && host.dataset.selectedClaim) {
        host.claimNodes.set(host.dataset.selectedClaim, treeHost.dataset.selectedNode);
      }
      host.dataset.selectedClaim = id;
      for (const button of host.claimChoices.children) {
        button.setAttribute("aria-pressed", String(button.dataset.claimChoice === id));
      }
      const scopedKey = key + ":" + id;
      render(treeHost, trees[id], {...options, key: scopedKey,
        selectedNode: host.claimNodes.get(id) || options.selectedNodes?.get(scopedKey)});
    };
    for (const button of host.claimChoices.children) {
      button.onclick = () => {
        selected = button.dataset.claimChoice;
        draw(selected);
        options.onClaimSelect?.(selected);
      };
    }
    draw(selected);
  }

  window.addEventListener("simjecture-language", () => {
    for (const tree of document.querySelectorAll(".exploration-tree")) {
      tree.refreshExplorationLanguage?.();
    }
  });
  return {render, renderClaims, demoCopy};
})();
