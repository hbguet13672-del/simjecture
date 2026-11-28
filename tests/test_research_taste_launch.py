"""Contracts for global scientific settings and native launch surfaces."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src/conjecture_solver/web/static"


def node_binary():
    node = shutil.which("node")
    if node:
        return node
    playwright = pytest.importorskip("playwright")
    candidate = Path(playwright.__file__).parent / "driver/node"
    if not candidate.is_file():
        pytest.skip("Node/Playwright's bundled Node is unavailable")
    return str(candidate)


@pytest.mark.parametrize("name", ["workspace.js", "app.js", "scientific-harness.js"])
def test_launch_javascript_syntax(name):
    result = subprocess.run(
        [node_binary(), "--check", str(STATIC / name)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_settings_roundtrip_restores_and_updates_the_native_contract():
    from conjecture_solver.research_taste import TasteConfig

    script = r"""
const vm = require("node:vm");
const context = {document:{querySelectorAll:()=>[]}};
vm.createContext(context);
vm.runInContext(process.argv[1],context);
const output = vm.runInContext('globalThis.api=ScientificHarness',context);
const selected = ["ledger","search","oed","isolation"].map(name=>({dataset:{harnessModule:name}}));
const root = {querySelectorAll:()=>selected};
const mode={}, modules={};
const saved=Object.freeze({
  mode:"shadow",ledger:false,search:true,max_cost:13,
  legacy_modes:{ledger:"off"},extensions:{oed:"shadow",repair:"active"}
});
output.restore(saved,mode,modules,root);
const restored=[mode.value,modules.value,...selected.map(x=>x.value)];
mode.value="active";modules.value="both";
for(const [i,value] of ["active","shadow","off","active"].entries())selected[i].value=value;
const changed=output.read(saved,mode,modules,root);
process.stdout.write(JSON.stringify({restored,changed,saved}));
"""
    result = subprocess.run(
        [node_binary(), "-e", script, (STATIC / "scientific-harness.js").read_text()],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(result.stdout)
    assert data["restored"] == ["shadow", "search", "off", "inherit", "shadow", "off"]
    assert data["saved"]["legacy_modes"] == {"ledger": "off"}
    assert data["saved"]["extensions"] == {"oed": "shadow", "repair": "active"}
    changed = TasteConfig.model_validate(data["changed"])
    assert changed.mode == "active" and changed.max_cost == 13
    assert changed.for_lane("active").ledger and not changed.for_lane("active").search
    assert changed.for_lane("shadow").search
    assert changed.extensions.get("oed", "off") == "off"
    assert changed.extensions["isolation"] == "active" and changed.extensions["repair"] == "active"
