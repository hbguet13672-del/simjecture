"""Build a source-and-wheel ZIP with official and group examples from one clean commit."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = {".git", ".venv", ".runtime", ".private", "__pycache__", "node_modules",
             ".pytest_cache", ".ruff_cache", ".hypothesis", ".env"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(output, label, distributions, advisor_root=None):
    if not label or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-." for c in label):
        raise ValueError(
            "Use a lowercase release label containing letters, digits, dots or hyphens"
        )
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).strip():
        raise ValueError("Commit the reviewed source before packaging")
    subprocess.run([sys.executable, str(ROOT / "scripts/check_example_scope.py")],
                   cwd=ROOT, check=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    epoch = int(subprocess.check_output(["git", "show", "-s", "--format=%ct", "HEAD"], cwd=ROOT))
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    files = {}
    for name in filter(None, tracked):
        path = ROOT / name
        if FORBIDDEN.intersection(Path(name).parts) or name.endswith((".pyc", ".pyo")):
            raise ValueError(f"Generated or private file in tracked source: {name}")
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular release source file: {name}")
        files[name] = path
    for part in ("record", "report"):
        base = f"demos/xpinch_radial_protons/{part}"
        manifest = json.loads((ROOT / base / "manifest.json").read_text())
        for relative, expected in manifest["files"].items():
            name = f"{base}/{relative}"
            if name not in files or sha(files[name]) != expected:
                raise ValueError(f"Missing or changed X-pinch example payload: {name}")
    for name in ("setup.sh", "launch.sh"):
        files[name] = ROOT / "packaging/launch" / name
    output.mkdir(parents=True, exist_ok=True)
    archive = output / f"simjecture-{version}-{label}.zip"
    if archive.exists():
        raise ValueError(f"Release already exists: {archive}")
    prefix = archive.stem
    required = [distributions / f"simjecture-{version}-py3-none-any.whl",
                distributions / f"simjecture-{version}.tar.gz"]
    if not all(path.is_file() for path in required):
        raise ValueError("Build the wheel and source distribution before packaging")
    # Bind both distributions to committed source rather than trusting their filenames.
    with tarfile.open(required[1]) as source:
        for name in files:
            if not name.startswith("src/"):
                continue
            member = source.extractfile(f"simjecture-{version}/{name}")
            if member is None or hashlib.sha256(member.read()).hexdigest() != sha(files[name]):
                raise ValueError(f"Source distribution differs from the commit: {name}")
    with zipfile.ZipFile(required[0]) as wheel:
        for name in files:
            if not name.startswith("src/conjecture_solver/"):
                continue
            member = name.removeprefix("src/")
            if member not in wheel.namelist() or hashlib.sha256(
                wheel.read(member)
            ).hexdigest() != sha(files[name]):
                raise ValueError(f"Wheel differs from the commit: {name}")
    for path in required:
        files["packages/" + path.name] = path
    advisor = None
    if advisor_root is not None:
        contract_path = ROOT / "packaging/local-advisor/manifest.json"
        contract = json.loads(contract_path.read_text())
        if (advisor_root / "manifest.json").read_bytes() != contract_path.read_bytes():
            raise ValueError("Advisor payload manifest differs from the committed contract")
        files["local-advisor/manifest.json"] = advisor_root / "manifest.json"
        for name, expected in contract["files"].items():
            path = advisor_root / name
            if path.is_symlink() or not path.resolve().is_relative_to(advisor_root):
                raise ValueError(f"Invalid advisor payload path: {name}")
            if path.stat().st_size != expected["bytes"] or sha(path) != expected["sha256"]:
                raise ValueError(f"Advisor payload differs from the committed contract: {name}")
            files["local-advisor/" + name] = path
        advisor = {"model": contract["model"], "model_sha256": contract["model_sha256"],
                   "runtime_included": True, "files": len(contract["files"])}
    information = dict(schema_version=1, version=version, label=label, commit=commit,
                       repository="https://github.com/hbguet13672-del/simjecture",
                       example_policy="Official examples plus the group's X-pinch excerpt",
                       excludes="Environments, credentials, build caches and live campaigns")
    information["local_advisor"] = advisor
    generated = {"BUILD_INFO.json": (json.dumps(information, indent=2) + "\n").encode(),
                 "VERSION": (version + "\n").encode()}
    hashes = {name: sha(path) for name, path in files.items()}
    hashes.update({name: hashlib.sha256(body).hexdigest() for name, body in generated.items()})
    generated["SHA256SUMS"] = "".join(
        f"{digest}  {name}\n" for name, digest in sorted(hashes.items())
    ).encode()
    stamp = datetime.fromtimestamp(epoch, UTC).timetuple()[:6]
    with tempfile.NamedTemporaryFile(dir=output, suffix=".zip", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with zipfile.ZipFile(temporary_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zipped:
            for name in sorted(set(files) | set(generated)):
                info = zipfile.ZipInfo(f"{prefix}/{name}", stamp)
                info.compress_type = (
                    zipfile.ZIP_STORED if name.endswith(".gguf") else zipfile.ZIP_DEFLATED
                )
                executable = (
                    name.endswith((".sh", ".py")) or name == "local-advisor/linux/llama-server"
                )
                info.external_attr = (0o100755 if executable else 0o100644) << 16
                with zipped.open(info, "w", force_zip64=True) as destination:
                    source = (
                        io.BytesIO(generated[name])
                        if name in generated else files[name].open("rb")
                    )
                    with source:
                        for block in iter(lambda source=source: source.read(1024 * 1024), b""):
                            destination.write(block)
        with zipfile.ZipFile(temporary_path) as zipped:
            for name, expected in hashes.items():
                with zipped.open(f"{prefix}/{name}") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                        raise ValueError(f"Release payload verification failed: {name}")
        temporary_path.replace(archive)
    finally:
        temporary_path.unlink(missing_ok=True)
    digest = sha(archive)
    archive.with_suffix(".zip.sha256").write_text(f"{digest}  {archive.name}\n")
    receipt = information | dict(archive=str(archive), bytes=archive.stat().st_size,
                                 sha256=digest, verified_payloads=len(hashes))
    archive.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--distributions", type=Path, required=True)
    parser.add_argument("--label", default="research-20261206")
    parser.add_argument("--advisor-root", type=Path)
    args = parser.parse_args()
    build(args.output.resolve(), args.label, args.distributions.resolve(),
          args.advisor_root.resolve() if args.advisor_root else None)
