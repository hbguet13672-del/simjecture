"use strict";

const ScientificHarness = (() => {
  const modules = ["novelty","repair","oed","progress","stagnation","strategy","context","isolation","visibility","experience","value_feedback","reactivation","evaluation"];

  function mount(root) {
    for (const module of ["ledger", "search", ...modules]) {
      const legacy = module === "ledger" || module === "search";
      const label = document.createElement("label");
      const text = document.createElement("span");
      text.dataset.i18n = "harness." + module;
      const select = document.createElement("select");
      select.dataset.harnessModule = module;
      for (const mode of legacy ? ["inherit", "off", "shadow", "active"] : ["off", "shadow", "active"]) {
        const option = document.createElement("option");
        option.value = mode;
        option.dataset.i18n = mode === "inherit" ? "harness.inherit" : "taste." + mode;
        select.appendChild(option);
      }
      label.append(text, select);
      root.appendChild(label);
    }
    SimjectureI18n.apply(root);
  }

  function settings(mode, selection, controls) {
    const extensions = {}, legacyModes = {};
    for (const item of controls) {
      const name = item.dataset.harnessModule;
      if (modules.includes(name)) {
        if (item.value !== "off") extensions[name] = item.value;
      } else if (item.value !== "inherit") {
        legacyModes[name] = item.value;
      }
    }
    const changed = Object.keys(extensions).length > 0;
    const overrides = Object.keys(legacyModes).length > 0;
    if (mode === "off" && !changed && !overrides) return {};
    return {scientific_taste: {
      mode, ledger: selection !== "search", search: selection !== "ledger",
      ...(changed ? {extensions} : {}),
      ...(overrides ? {legacy_modes: legacyModes} : {}),
    }};
  }

  return {mount, settings};
})();

for (const root of document.querySelectorAll("[data-scientific-harness]")) ScientificHarness.mount(root);
