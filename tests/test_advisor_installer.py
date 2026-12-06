"""Optional model imports verify every payload before activating the model."""

import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "advisor_install", ROOT / "scripts/local_advisor/install.py"
)
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


def payload(tmp_path, monkeypatch, *, corrupt=False):
    bodies = {"models/fixture.gguf": b"recorded model bytes",
              "linux/llama-server": b"#!/bin/sh\nprintf 'fixture runtime\\n'\n"}
    model_hash = hashlib.sha256(bodies["models/fixture.gguf"]).hexdigest()
    contract = {"model": "fixture-9b", "model_sha256": model_hash,
                "files": {name: {"bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}
                          for name, body in bodies.items()}}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(contract))
    monkeypatch.setattr(installer, "CONTRACT", manifest)
    archive = tmp_path / "full.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        prefix = "simjecture-fixture/local-advisor/"
        # Full releases also carry the same contract in the source packaging folder.
        zipped.writestr("simjecture-fixture/packaging/local-advisor/manifest.json",
                        json.dumps(contract))
        zipped.writestr(prefix + "manifest.json", json.dumps(contract))
        for name, body in bodies.items():
            if corrupt and name.endswith(".gguf"):
                body = b"untrusted model data"
                body = body.ljust(len(bodies[name]), b"!")[:len(bodies[name])]
            zipped.writestr(prefix + name, body)
    installation = tmp_path / "installed"
    installation.mkdir()
    (installation / ".simjecture-bootstrap").write_text("managed")
    return installation, archive, model_hash


def test_verified_model_is_activated_and_repeated_import_reuses_it(tmp_path, monkeypatch):
    installation, archive, model_hash = payload(tmp_path, monkeypatch)
    result = installer.install_bundle(installation, archive)
    assert result["installed"] and result["verified_files"] == 2
    assert (installation / ".current-advisor").read_text().strip() == model_hash[:16]
    assert (installation / "start-9b").stat().st_mode & 0o111
    assert (installation / "check-9b").is_file()
    assert installer.install_bundle(installation, archive) == result


def test_corrupt_payload_preserves_existing_model_selection(tmp_path, monkeypatch):
    installation, archive, _ = payload(tmp_path, monkeypatch, corrupt=True)
    marker = installation / ".current-advisor"
    marker.write_text("previous-model\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        installer.install_bundle(installation, archive)
    assert marker.read_text() == "previous-model\n"
    assert list((installation / "local-advisor").iterdir()) == []


def test_empty_online_download_slot_never_contacts_a_remote_service(tmp_path, monkeypatch):
    config = tmp_path / "download.json"
    config.write_text('{"parts_manifest_url": null}')
    monkeypatch.setattr(installer, "DOWNLOAD", config)
    monkeypatch.setattr(installer.urllib.request, "urlopen",
                        lambda *a, **kw: pytest.fail("No unpublished model should be downloaded"))
    with pytest.raises(ValueError, match="not been published"):
        installer.download_and_install(tmp_path / "unused")
    assert not (tmp_path / "unused").exists()


def published_payload(tmp_path, monkeypatch):
    installation, archive, model_hash = payload(tmp_path, monkeypatch)
    spec = importlib.util.spec_from_file_location(
        "release_parts", ROOT / "scripts/release_parts.py"
    )
    parts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parts)
    base = "https://github.com/example/research/releases/download/model"
    manifest = parts.split(archive, part_bytes=128, download_base=base)
    record = json.loads(manifest.read_text())
    config = tmp_path / "download.json"
    config.write_text(json.dumps({
        "parts_manifest_url": base + "/" + manifest.name,
        "parts_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "archive_sha256": record["sha256"],
    }))
    monkeypatch.setattr(installer, "DOWNLOAD", config)
    requested = []

    def fetch(url, **kwargs):
        assert url.startswith(base + "/")
        name = url.removeprefix(base + "/")
        assert name in {manifest.name, *(p["name"] for p in record["parts"])}
        requested.append(name)
        return (tmp_path / name).open("rb")

    monkeypatch.setattr(installer.urllib.request, "urlopen", fetch)
    temporary_directory = installer.tempfile.TemporaryDirectory

    def stage(*args, **kwargs):
        # Downloads must work even when the system /tmp is smaller than the ZIP.
        assert kwargs.get("dir") is not None
        assert Path(kwargs["dir"]).is_relative_to(installation)
        return temporary_directory(*args, **kwargs)

    monkeypatch.setattr(installer.tempfile, "TemporaryDirectory", stage)
    return installation, model_hash, requested, manifest, record


def test_online_install_downloads_verified_parts_on_the_installation_disk(tmp_path, monkeypatch):
    installation, model_hash, requested, manifest, record = published_payload(tmp_path, monkeypatch)
    result = installer.download_and_install(installation)
    assert result["installed"] and result["verified_files"] == 2
    assert (installation / ".current-advisor").read_text().strip() == model_hash[:16]
    assert set(requested) == {manifest.name, *(p["name"] for p in record["parts"])}
    assert not list(installation.glob(".9b-download-*"))


def test_online_install_checks_peak_disk_space_before_downloading_parts(tmp_path, monkeypatch):
    installation, _, requested, manifest, _ = published_payload(tmp_path, monkeypatch)
    monkeypatch.setattr(installer.shutil, "disk_usage", lambda path: SimpleNamespace(free=0))
    with pytest.raises(ValueError, match="parts, assembled ZIP and verified model"):
        installer.download_and_install(installation)
    assert requested == [manifest.name]
    assert not (installation / ".current-advisor").exists()
    assert not list(installation.glob(".9b-download-*"))
