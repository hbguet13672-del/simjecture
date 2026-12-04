"use strict";
window.GlobalGoalReview = {
  render(container, options) {
    container.replaceChildren();
    const review = options.status;
    if (!review) return;
    const i18n = window.SimjectureI18n;
    const node = (tag, text, className) => {
      const item = document.createElement(tag);
      if (className) item.className = className;
      if (text) item.textContent = text;
      return item;
    };
    const translated = (tag, key, className) => i18n.text(node(tag, "", className), key);
    const section = node("section", "", "research-director");
    section.dataset.globalGoalReview = "true";
    section.append(translated("h3", "globalReview.title"));
    const label = node("label", "", "research-director-option global-review-toggle");
    const enabled = node("input");
    enabled.type = "checkbox";
    enabled.checked = Boolean(review.enabled);
    enabled.disabled = Boolean(options.readonly || !options.submit);
    enabled.setAttribute("aria-label", i18n.t("globalReview.enabled"));
    label.append(enabled, translated("span", "globalReview.enabled"));
    section.append(label, translated("p", "globalReview.help", "field-help"));
    const schedule = node("p", "", "field-help");
    i18n.bindText(schedule, () => i18n.t("globalReview.schedule", {
      minutes: review.interval_seconds / 60,
      next: review.next_review_at ? new Date(review.next_review_at * 1000).toLocaleString()
        : i18n.t("globalReview.off"),
    }));
    section.append(schedule);
    section.append(translated("p", review.interventions_enabled === false
      ? "globalReview.authorityObserve" : "globalReview.authorityFull", "field-help"));
    if (review.require_full_read) {
      section.append(translated("p", "globalReview.readingRequired", "field-help"));
    }
    if (review.reading) {
      const progress = node("p", "", "field-help");
      i18n.bindText(progress, () => i18n.t("globalReview.readingProgress", {
        read: review.reading.read_and_interpreted ?? 0,
        total: review.reading.total ?? "?",
        remaining: review.reading.remaining ?? "?",
        blocked: review.reading.blocked_count ?? "?",
      }));
      section.append(progress);
      if (review.reading.error) section.append(node("p", review.reading.error, "warning-list"));
    }
    if (review.pending) section.append(translated("p", "globalReview.running", "field-help"));
    if (review.active_plan?.status === "applying") {
      section.append(translated("p", "globalReview.applying", "field-help"));
    }
    if (review.latest) {
      const latest = review.latest;
      if (latest.status === "observed") {
        section.append(translated("p", "globalReview.oldObservation", "field-help"));
      }
      section.append(node("p", latest.rationale));
      const details = node("details");
      details.append(translated("summary", "globalReview.details"));
      for (const goal of latest.goal_assessment || []) {
        details.append(node("p", goal.goal), node("p", goal.finding, "field-help"));
        for (const gap of goal.gaps || []) details.append(node("p", gap, "field-help"));
      }
      for (const resource of latest.resource_decisions || []) {
        if (resource.action === "abandon") details.append(node("p", `${resource.resource}: ${resource.reason}`));
      }
      details.append(node("p", latest.next_actions));
      section.append(details);
      if (latest.action_error) section.append(node("p", latest.action_error, "warning-list"));
    } else section.append(translated("p", "globalReview.awaiting", "field-help"));
    if (review.last_error) section.append(node("p", review.last_error, "warning-list"));
    if (review.active_control?.action_error && review.active_control.action_error !== review.latest?.action_error) {
      section.append(node("p", review.active_control.action_error, "warning-list"));
    }
    enabled.addEventListener("change", async () => {
      const previous = Boolean(review.enabled);
      enabled.disabled = true;
      try {
        await options.submit({campaign: options.campaign, config: {enabled: enabled.checked}});
        await options.onSaved?.();
      } catch (error) {
        enabled.checked = previous;
        section.append(node("p", error.message, "warning-list"));
      } finally {
        enabled.disabled = Boolean(options.readonly || !options.submit);
      }
    });
    container.append(section);
  },
};
