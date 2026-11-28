"use strict";

window.ExplorationTree = (() => {
  const kinds = {
    proposed: "workspace.explore.eventProposed", selected: "workspace.explore.eventSelected", pivot: "workspace.explore.eventPivot",
    reflection: "workspace.explore.eventReflection", experiment: "workspace.explore.eventExperiment", review: "workspace.explore.eventReview",
    operator_steer: "workspace.explore.eventOperator", intervention_response: "workspace.explore.eventResponse", delivery: "workspace.explore.eventDelivery",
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

  function status(value) {
    const node = element("span", undefined, "exploration-state");
    const key = kinds[value] || "workspace.explore." + value;
    SimjectureI18n.bindText(node, () => {
      const translated = SimjectureI18n.t(key);
      return translated === key ? (value || "") : translated;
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

  function forecasts(host, node) {
    const outcomes = Object.entries(node.outcomes || {});
    if (!outcomes.length && !node.resolution && !node.discrimination_test) return;
    const section = element("section");
    section.dataset.forecasts = node.id;
    section.append(label("h5", "workspace.explore.forecasts"));
    if (node.resolution) {
      const {predicted_difference, measurement_resolution, unit} = node.resolution;
      field(section, "workspace.explore.predictedDifference", `${predicted_difference} ${unit}`);
      field(section, "workspace.explore.instrumentResolution", `${measurement_resolution} ${unit}`);
    }
    if (node.discrimination_test) {
      field(section, "workspace.explore.discriminatingParameter", node.discrimination_test.parameter);
      field(section, "workspace.explore.decisionThreshold", node.discrimination_test.threshold);
      field(section, "workspace.explore.oppositeDecisions", node.discrimination_test.opposite_decisions);
    }
    if (outcomes.length) {
      const list = element("ul");
      for (const [id, outcome] of outcomes) {
        const row = element("li");
        row.dataset.outcome = id;
        row.append(element("code", id));
        field(row, "workspace.explore.ifObserved", outcome.prediction);
        field(row, "workspace.explore.actionIfObserved", outcome.decision);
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
        item.append(element("output", typeof value === "object" ? JSON.stringify(value) : value));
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

  function records(host, title, rows, getID, selectors) {
    if (!rows?.length) return;
    host.append(label("h5", title));
    const list = element("ul");
    for (const row of rows) {
      const item = element("li");
      item.dataset.receipt = getID(row);
      item.append(element("code", getID(row)), status(row.status));
      observations(item, row, selectors);
      if (row.conclusion || row.reason) item.append(element("p", row.conclusion || row.reason));
      list.append(item);
    }
    host.append(list);
  }

  function delivery(host, row, nodes) {
    const panel = element("section", undefined, "exploration-delivery");
    panel.append(label("h4", "workspace.explore.treeDelivery"));
    if (row.status) panel.append(status(row.status));
    if (row.report_review?.status) {
      const review = element("div");
      review.append(label("strong", "workspace.explore.reportReview"), status(row.report_review.status));
      panel.append(review);
    }
    panel.append(element("p", row.summary));
    for (const result of row.results || []) {
      const entry = element("div", undefined, "exploration-field");
      entry.append(status(result.kind || result.type || result.status));
      const refs = [result.experiment, result.review, ...(result.evidence_refs || []),
        ...(result.experiments || [])].filter(Boolean);
      for (const ref of new Set(refs)) {
        const target = Array.from(host.querySelectorAll(".exploration-branch [data-receipt]"))
          .find(item => item.dataset.receipt === ref);
        if (!target) {
          entry.append(element("code", ref));
          continue;
        }
        const button = element("button", ref, "secondary");
        button.type = "button";
        button.onclick = () => {
          const details = target.closest("details");
          details.open = true;
          details.querySelector("summary").focus();
          target.scrollIntoView({block: "center"});
        };
        entry.append(button);
      }
      observations(entry, result, nodes.get(result.direction)?.metrics);
      if (result.conclusion || result.statement) entry.append(element("p", result.conclusion || result.statement));
      panel.append(entry);
    }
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
    entries(panel, "workspace.explore.limitations", row.limitations);
    entries(panel, "workspace.explore.treeOpen", row.open_questions);
    host.append(panel);
  }

  function render(host, tree, options = {}) {
    const key = options.key || "explore";
    const open = options.openDetails || new Set(
      Array.from(host.querySelectorAll("details[open]"), node => node.dataset.key)
    );
    const sig = JSON.stringify([key, Boolean(options.onGuide), tree.nodes, tree.edges, tree.active,
      tree.constraints, tree.events, tree.interventions, tree.delivery]);
    if (host.explorationSignature === sig && host.childElementCount) return;
    host.explorationSignature = sig;
    host.classList.add("exploration-tree");
    const ui = document.createDocumentFragment();
    ui.append(label("h3", "workspace.explore.tree"));
    const nodes = new Map((tree.nodes || []).map(node => [node.id, node]));
    const children = new Map();
    for (const edge of tree.edges || []) {
      if (!nodes.has(edge.source) || !nodes.has(edge.target)) continue;
      if (!children.has(edge.source)) children.set(edge.source, []);
      children.get(edge.source).push(edge.target);
    }
    const top = element("ul", undefined, "exploration-branches");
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
      details.open = open.has(details.dataset.key);
      const summary = element("summary");
      summary.append(element("strong", node.title), status(node.status));
      if (tree.active === id) summary.append(label("small", "workspace.explore.treeActive"));
      details.append(summary);
      if (id === tree.root) field(details, "workspace.explore.scope", tree.constraints?.operator_protocol);
      else {
        field(details, "workspace.explore.question", node.question);
        field(details, "workspace.explore.goalLink", node.goal_link);
        field(details, "workspace.explore.decisionTarget", node.decision_target);
        field(details, "workspace.explore.mechanism", node.mechanism);
        field(details, "workspace.explore.observable", node.observable);
        field(details, "workspace.explore.test", node.test);
        entries(details, "workspace.explore.controls", node.controls);
        entries(details, "workspace.explore.basis", node.basis_refs);
        forecasts(details, node);
        const evidence = node.observations || [];
        if (evidence.length) records(details, "workspace.explore.treeEvidence", evidence, r => r.experiment, node.metrics);
        else entries(details, "workspace.explore.treeEvidence", node.evidence_refs);
        const reviews = node.reviews || [];
        if (reviews.length) records(details, "workspace.explore.treeReview", reviews, r => r.review);
        else entries(details, "workspace.explore.treeReview", node.review_refs);
      }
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
      if (options.onGuide) {
        const button = label("button", "workspace.explore.treeFocus");
        button.className = "secondary";
        button.type = "button";
        button.onclick = () => options.onGuide(node, button);
        details.append(button);
      }
      item.append(details);
      parent.append(item);
      const descendants = children.get(id) || [];
      if (descendants.length) {
        const nested = element("ul");
        item.append(nested);
        for (let i = descendants.length - 1; i >= 0; i--) stack.push([descendants[i], nested]);
      }
    }
    ui.append(top);
    if (nodes.size <= 1) ui.append(label("p", "workspace.explore.treeEmpty"));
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
        const titles = [event.source, event.target].filter(Boolean).map(id => nodes.get(id)?.title || id);
        if (titles.length) item.append(element("strong", titles.join(" → ")));
        else if (nodes.has(event.node_id)) item.append(element("strong", nodes.get(event.node_id).title));
        if (event.record_id) item.append(element("code", event.record_id));
        if (event.summary) item.append(element("p", event.summary));
        list.append(item);
      }
      log.append(list);
      ui.append(log);
    }
    if (tree.delivery) delivery(ui, tree.delivery, nodes);
    host.replaceChildren(ui);
  }

  return {render};
})();
