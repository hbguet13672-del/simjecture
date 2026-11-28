"use strict";

const ScientificHarness = (() => {
  const baseModules = ["ledger", "search"];
  const extensions = [
    "novelty", "repair", "oed", "progress", "stagnation", "strategy", "context",
    "isolation", "visibility", "experience", "value_feedback", "reactivation", "evaluation",
  ];

  function mount(root) {
    for (const name of [...baseModules, ...extensions]) {
      const row = document.createElement("div");
      row.className = "settings-row";
      const label = document.createElement("label");
      const select = document.createElement("select");
      select.id = "settings-harness-" + name;
      select.dataset.harnessModule = name;
      label.htmlFor = select.id;
      label.dataset.i18n = "harness." + name;
      const modes = baseModules.includes(name) ? ["inherit", "off", "shadow", "active"] : ["off", "shadow", "active"];
      for (const mode of modes) {
        const option = document.createElement("option");
        option.value = mode;
        option.dataset.i18n = mode === "inherit" ? "harness.inherit" : "taste." + mode;
        select.appendChild(option);
      }
      row.append(label, select);
      root.appendChild(row);
    }
    SimjectureI18n.apply(root);
  }

  function restore(saved, mode, selection, root) {
    mode.value = saved.mode ?? "off";
    const ledger = saved.ledger ?? true;
    const search = saved.search ?? true;
    selection.value = ledger ? (search ? "both" : "ledger") : (search ? "search" : "none");
    for (const select of root.querySelectorAll("[data-harness-module]")) {
      const name = select.dataset.harnessModule;
      select.value = baseModules.includes(name) ? (saved.legacy_modes?.[name] ?? "inherit")
        : (saved.extensions?.[name] ?? "off");
    }
  }

  function read(saved, mode, selection, root) {
    const legacy = {...saved.legacy_modes};
    const selected = {...saved.extensions};
    for (const select of root.querySelectorAll("[data-harness-module]")) {
      const name = select.dataset.harnessModule;
      if (baseModules.includes(name)) {
        if (select.value === "inherit") delete legacy[name];
        else legacy[name] = select.value;
      } else if (select.value === "off" && saved.extensions?.[name] !== "off") {
        delete selected[name];
      } else {
        selected[name] = select.value;
      }
    }
    return {
      ...saved,
      mode: mode.value,
      ledger: selection.value === "both" || selection.value === "ledger",
      search: selection.value === "both" || selection.value === "search",
      legacy_modes: legacy,
      extensions: selected,
    };
  }

  function needsBaseSelection(config) {
    return config.mode !== "off" && !config.ledger && !config.search &&
      !Object.keys(config.legacy_modes).length;
  }

  return {mount, restore, read, needsBaseSelection};
})();

for (const root of document.querySelectorAll("[data-scientific-harness]")) ScientificHarness.mount(root);
