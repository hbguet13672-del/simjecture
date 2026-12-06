"""Install the optional advisor from a verified local bundle or a published release."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import runpy
import shutil
import stat
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
CONTRACT = PROJECT / "packaging/local-advisor/manifest.json"
DOWNLOAD = PROJECT / "packaging/local-advisor/download.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_names(contract):
    for name in contract["files"]:
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name or not name:
            raise ValueError(f"Invalid advisor file identity: {name}")
    return contract["files"]


def copy_bundle(bundle, target, contract):
    names = checked_names(contract)
    if bundle.is_dir():
        source = bundle if (bundle / "manifest.json").is_file() else bundle / "local-advisor"
        if json.loads((source / "manifest.json").read_text()) != contract:
            raise ValueError("The local bundle differs from the committed advisor manifest")
        for name in names:
            path = source / name
            if path.is_symlink() or not path.resolve().is_relative_to(source.resolve()):
                raise ValueError(f"Invalid local advisor file: {name}")
            output = target / name
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, output)
    else:
        with zipfile.ZipFile(bundle) as zipped:
            available = set(zipped.namelist())
            candidates = [info for info in zipped.infolist() if info.filename == "manifest.json"
                          or info.filename.endswith("/local-advisor/manifest.json")
                          or info.filename == "local-advisor/manifest.json"]
            matching = [info for info in candidates if info.file_size <= 1024**2
                        and json.loads(zipped.read(info)) == contract
                        and all(info.filename.removesuffix("manifest.json") + name in available
                                for name in names)]
            if len(matching) != 1:
                raise ValueError("The ZIP has no unique matching advisor manifest")
            prefix = matching[0].filename.removesuffix("manifest.json")
            for name, identity in names.items():
                info = zipped.getinfo(prefix + name)
                if info.file_size != identity["bytes"] or stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError(f"Invalid archived advisor file: {name}")
                output = target / name
                output.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(info) as source, output.open("wb") as destination:
                    shutil.copyfileobj(source, destination, length=1024**2)
    (target / "manifest.json").write_text(json.dumps(contract, indent=2) + "\n")


def install_bundle(installation, bundle):
    installation = installation.resolve()
    if not (installation / ".simjecture-bootstrap").is_file():
        raise ValueError("Choose an installation made by install.sh")
    contract = json.loads(CONTRACT.read_text())
    verify = runpy.run_path(str(PROJECT / "scripts/local_advisor/verify_bundle.py"))["verify"]
    parent = installation / "local-advisor"
    if parent.is_symlink():
        raise ValueError("The advisor installation directory cannot be a symbolic link")
    parent.mkdir(exist_ok=True)
    target = parent / contract["model_sha256"][:16]
    if target.exists():
        if target.is_symlink():
            raise ValueError("The installed advisor cannot be a symbolic link")
        if json.loads((target / "manifest.json").read_text()) != contract:
            raise ValueError("The existing advisor manifest changed; use another installation")
        verify(target)
    else:
        required = sum(item["bytes"] for item in contract["files"].values())
        if shutil.disk_usage(parent).free < required:
            raise ValueError(f"The advisor needs at least {required:,} free bytes at {parent}")
        with tempfile.TemporaryDirectory(dir=parent, prefix=".install-") as temporary:
            staging = Path(temporary)
            print("Copying and verifying the 9B model and inference runtime…", flush=True)
            copy_bundle(bundle, staging, contract)
            verify(staging)
            for path in (staging / "linux").glob("*"):
                path.chmod(0o755)
            staging.rename(target)
    binary = target / "linux/llama-server"
    environment = os.environ | {"LD_LIBRARY_PATH": str(target / "linux")
                               + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")}
    probe = subprocess.run([str(binary), "--version"], env=environment,
                           capture_output=True, text=True, timeout=30)
    if probe.returncode:
        raise ValueError("The bundled Linux runtime needs attention: " + probe.stderr[-1200:])
    launcher = '''#!/usr/bin/env bash
set -euo pipefail
advisor_install="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
advisor_build="$(cat "$advisor_install/.current-version")"
advisor_identity="$(cat "$advisor_install/.current-advisor")"
export SIMJECTURE_ADVISOR_ROOT="$advisor_install/local-advisor/$advisor_identity"
export SIMJECTURE_ADVISOR_CONTEXT="${SIMJECTURE_ADVISOR_CONTEXT:-16384}"
exec bash "$advisor_install/app/$advisor_build/scripts/local_advisor/start.sh" "$@"
'''
    checker = '''#!/usr/bin/env bash
set -euo pipefail
advisor_install="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
advisor_build="$(cat "$advisor_install/.current-version")"
advisor_identity="$(cat "$advisor_install/.current-advisor")"
advisor_app="$advisor_install/app/$advisor_build"
exec "$advisor_app/.venv/bin/python" "$advisor_app/scripts/local_advisor/verify_bundle.py" \\
  --root "$advisor_install/local-advisor/$advisor_identity"
'''
    for name, body in {"start-9b": launcher, "check-9b": checker}.items():
        path = installation / name
        path.write_text(body)
        path.chmod(0o755)
    (installation / ".current-advisor").write_text(target.name + "\n")
    result = {"installed": True, "model": contract["model"], "path": str(target),
              "model_sha256": contract["model_sha256"], "verified_files": len(contract["files"])}
    (installation / "ADVISOR_INSTALLATION.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def download_and_install(installation):
    config = json.loads(DOWNLOAD.read_text())
    url = config.get("parts_manifest_url")
    if not url:
        raise ValueError("9B online downloads have not been published. "
                         "Use install-9b --bundle /path/to/the/existing/full.zip instead.")
    if not url.startswith("https://github.com/") or not all(
        isinstance(config.get(key), str) and len(config[key]) == 64
        for key in ("parts_manifest_sha256", "archive_sha256")
    ):
        raise ValueError("The published advisor needs a GitHub URL and pinned SHA-256 identities")
    spec = importlib.util.spec_from_file_location(
        "release_parts", PROJECT / "scripts/release_parts.py"
    )
    parts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parts)
    installation = installation.resolve()
    if not (installation / ".simjecture-bootstrap").is_file():
        raise ValueError("Choose an installation made by install.sh")
    # A complete ZIP and its parts exceed many /tmp partitions. Stage on the
    # installation filesystem, where the model will also be retained.
    with tempfile.TemporaryDirectory(dir=installation, prefix=".9b-download-") as temporary:
        manifest = Path(temporary) / "advisor.parts.json"
        with urllib.request.urlopen(url, timeout=60) as source, manifest.open("wb") as destination:
            shutil.copyfileobj(source, destination)
        if digest(manifest) != config["parts_manifest_sha256"]:
            raise ValueError("Downloaded advisor part manifest checksum mismatch")
        record = json.loads(manifest.read_text())
        if record.get("sha256") != config["archive_sha256"]:
            raise ValueError("The advisor archive differs from the pinned source contract")
        contract = json.loads(CONTRACT.read_text())
        required = 2 * record["bytes"] + sum(
            item["bytes"] for item in contract["files"].values()
        )
        if shutil.disk_usage(installation).free < required:
            raise ValueError(
                f"Online 9B installation needs at least {required:,} free bytes at {installation} "
                "for the parts, assembled ZIP and verified model. "
                "Use --bundle with an existing full ZIP to avoid the download staging space."
            )
        print("Downloading and verifying the 9B release parts…", flush=True)
        return install_bundle(installation, parts.join(manifest, download=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installation", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--bundle", type=Path, help="A full local ZIP or extracted advisor directory"
    )
    source.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        parser.error("The supplied advisor runtime requires Linux x64 or WSL2 x64")
    try:
        result = (install_bundle(args.installation, args.bundle.resolve()) if args.bundle
                  else download_and_install(args.installation))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        parser.exit(2, f"9B installation failed: {error}\n")
    print(json.dumps(result, indent=2))
    print(f"Start the advisor in another terminal: {args.installation}/start-9b")
    print("In the workspace, choose Enhanced and enable the local advisor under Research settings.")


if __name__ == "__main__":
    main()
