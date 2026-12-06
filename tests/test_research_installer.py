"""Research installations resolve the group repository and switch revisions safely."""

import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from tests.test_workspace_installer import fixture

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "install.sh"


def research_fixture(tmp_path):
    env, log, target = fixture(tmp_path)
    source = Path(env["SIMJECTURE_SOURCE_DIR"])
    shutil.copyfile(ROOT / "scripts/install-workspace.sh", source / "scripts/install-workspace.sh")
    packaging = source / "packaging/local-advisor"
    packaging.mkdir(parents=True)
    (packaging / "download.json").write_text('{"parts_manifest_url": null}')
    env["SIMJECTURE_SOURCE_REVISION"] = "a" * 40
    return env, log, target, source


def run(env, *args):
    return subprocess.run(
        ["bash", str(SCRIPT), "--no-start", "--no-system-packages", *args],
        env=env, capture_output=True, text=True,
    )


def test_research_upgrade_gets_new_source_and_preserves_project_files(tmp_path):
    env, log, target, source = research_fixture(tmp_path)
    first = run(env, "--without-9b")
    assert first.returncode == 0, first.stderr
    original = target / ("app/research-" + "a" * 40)
    assert (original / "src/module.py").is_file()
    assert (original / "packaging/local-advisor/download.json").is_file()
    assert (target / "install-9b").is_file()
    (target / "artifacts/keep.txt").write_text("existing research")
    (source / "src/module.py").write_text("updated source")
    env["SIMJECTURE_SOURCE_REVISION"] = "b" * 40
    newer = run(env, "--without-9b")
    assert newer.returncode == 0, newer.stderr
    assert (target / ".current-version").read_text().strip() == "research-" + "b" * 40
    assert (target / ("app/research-" + "b" * 40) / "src/module.py").read_text() == "updated source"
    assert (original / "src/module.py").read_text() != "updated source"
    assert (target / "artifacts/keep.txt").read_text() == "existing research"
    assert log.read_text().count("--frozen --extra workspace --no-dev") == 2


def test_unpublished_9b_option_stops_before_changing_the_installation(tmp_path):
    env, log, target, _ = research_fixture(tmp_path)
    result = run(env, "--with-9b")
    assert result.returncode == 2 and "not been published" in result.stderr
    assert not target.exists() and not log.exists()


def test_pipe_installer_fetches_the_group_branch_at_its_resolved_commit(tmp_path):
    env, log, target, source = research_fixture(tmp_path)
    archive = tmp_path / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source, arcname="simjecture-source")
    calls = tmp_path / "fetches.jsonl"
    curl = tmp_path / "bin/curl"
    curl.write_text(
        f"#!{sys.executable}\n"
        "import json,pathlib,shutil,sys\n"
        "args=sys.argv[1:]\n"
        "url=next(a for a in args if a.startswith('https://'))\n"
        "target=pathlib.Path(args[args.index('-o')+1])\n"
        f"with pathlib.Path({str(calls)!r}).open('a') as log:log.write(json.dumps(url)+'\\n')\n"
        "if url.startswith('https://api.github.com/repos/hbguet13672-del/simjecture/commits/'):\n"
        " target.write_text('c'*40+'\\n')\n"
        "elif url=='https://codeload.github.com/hbguet13672-del/simjecture/tar.gz/'+'c'*40:\n"
        f" shutil.copyfile({str(archive)!r},target)\n"
        "else:raise SystemExit('Unexpected installation source')\n"
    )
    curl.chmod(0o755)
    # Exercise the no-Git fallback without contacting a real network service.
    git = tmp_path / "bin/git"
    git.write_text("#!/bin/sh\nexit 1\n")
    git.chmod(0o755)
    env.pop("SIMJECTURE_SOURCE_DIR")
    env.pop("SIMJECTURE_SOURCE_REVISION")
    result = subprocess.run(
        ["bash", "-s", "--", "--without-9b", "--no-start", "--no-system-packages"],
        input=SCRIPT.read_text(), env=env, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    fetched = [json.loads(line) for line in calls.read_text().splitlines()]
    assert len(fetched) == 2 and "feat/research-workflow-versions" in fetched[0]
    assert fetched[1].endswith("c" * 40)
    assert (target / ".current-version").read_text().strip() == "research-" + "c" * 40
    assert "python install 3.12" in log.read_text()
