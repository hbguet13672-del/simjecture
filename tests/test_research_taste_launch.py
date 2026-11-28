"""Launch contract checks that need neither network sockets nor real model providers."""

import json
import re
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
    try:
        import playwright
    except ImportError:
        pytest.skip("Node/Playwright's bundled Node is unavailable")
    candidate = Path(playwright.__file__).parent / "driver/node"
    if not candidate.is_file():
        pytest.skip("Bundled Node unavailable")
    return str(candidate)


@pytest.mark.parametrize("name", ["workspace.js", "app.js"])
def test_launch_javascript_syntax(name):
    result = subprocess.run(
        [node_binary(), "--check", str(STATIC / name)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "mode,modules,hosted,expected",
    [
        ("off", "both", False, None),
        ("active", "ledger", False, {"mode": "active", "ledger": True, "search": False}),
        ("shadow", "search", False, {"mode": "shadow", "ledger": False, "search": True}),
        ("active", "both", True, None),
    ],
)
def test_workspace_payload_preserves_baseline_and_managed_host_boundary(
    mode, modules, hosted, expected
):
    source = (STATIC / "workspace.js").read_text()
    function = source[
        source.index("async function launchStudy() {") : source.index('$("brief-form").onsubmit')
    ]
    script = r"""
const vm = require('vm');
const input = JSON.parse(process.argv[1]);
let request;
const context = {
  document:{querySelectorAll:()=>[]},
  hosted: input.hosted,
  state: {project:{id:'p',brief:{}},projectRequest:1,launchKey:'stable'},
  location:{hash:'#p'}, crypto:{randomUUID:()=> 'stable'},
  $:id=> ({querySelectorAll:()=>[],
           value: ({'study-taste-mode':input.mode,'study-taste-modules':input.modules,
                   'study-tools':'auto','execution-backend':'bubblewrap'})[id] || '',checked:true}),
  saveConversationAgent: async()=>{}, saveBrief:async()=>{},
  api:async(name,body)=> {if(name==='launch'){request=body;return {campaign:'c'};}
                        return {studies:[{campaign:'c'}]};},
  mode:()=>{},renderProject:()=>{},renderStudies:async()=>{},toast:()=>{},
  SimjectureI18n:{live:()=>'',t:()=>''},
};
vm.createContext(context);
vm.runInContext(input.source,context);
context.launchStudy().then(()=>process.stdout.write(JSON.stringify(request)));
"""
    result = subprocess.run(
        [
            node_binary(),
            "-e",
            script,
            json.dumps(
                dict(
                    source=(STATIC / "scientific-harness.js").read_text() + "\n" + function,
                    mode=mode,
                    modules=modules,
                    hosted=hosted,
                )
            ),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload.get("scientific_taste") == expected
    if expected is None:
        assert "scientific_taste" not in payload
    assert payload["request_key"] == "stable"


def test_independent_extension_and_legacy_modes_reach_native_launch():
    from conjecture_solver.study_launch import NativeStudyRequest

    script = r"""
const vm = require('vm');
const context = {document:{querySelectorAll:()=>[]}};
vm.createContext(context);
vm.runInContext(process.argv[1], context);
const output = vm.runInContext(`ScientificHarness.settings("off", "both", [
  {dataset:{harnessModule:"ledger"},value:"active"},
  {dataset:{harnessModule:"search"},value:"shadow"},
  {dataset:{harnessModule:"oed"},value:"active"},
  {dataset:{harnessModule:"isolation"},value:"off"}])`, context);
process.stdout.write(JSON.stringify(output));
"""
    result = subprocess.run(
        [node_binary(), "-e", script, (STATIC / "scientific-harness.js").read_text()],
        check=True, capture_output=True, text=True,
    )
    config = NativeStudyRequest.model_fields["scientific_taste"].annotation
    from pydantic import TypeAdapter

    saved = TypeAdapter(config).validate_python(json.loads(result.stdout)["scientific_taste"])
    assert saved.for_lane("active").ledger
    assert not saved.for_lane("active").search
    assert saved.for_lane("shadow").search
    assert saved.extensions == {"oed": "active"}


def test_new_browser_controls_have_matching_translation_keys_and_default_off():
    en = json.loads((STATIC / "language/en.json").read_text())
    zh = json.loads((STATIC / "language/zh-CN.json").read_text())
    for page, prefix in [("workspace.html", "study"), ("index.html", "launch")]:
        html = (STATIC / page).read_text()
        mode = re.search(rf'<select id="{prefix}-taste-mode">(.*?)</select>', html, re.S)[1]
        assert re.findall(r'<option value="([^"]+)"', mode) == ["off", "shadow", "active"]
        for key in re.findall(r'data-i18n="(taste\.[^"]+)"', html):
            assert en[key] and zh[key]
    assert '$("study-taste-settings").hidden = hosted;' in (STATIC / "workspace.js").read_text()
