"""Large release transport preserves the exact archive and rejects corrupt parts."""

import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "release_parts", Path(__file__).resolve().parents[1] / "scripts/release_parts.py"
)
parts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parts)


def test_release_parts_round_trip_and_corruption_keeps_output_unpublished(tmp_path):
    archive = tmp_path / "release.zip"
    body = bytes(range(256)) * 3
    archive.write_bytes(body)
    manifest = parts.split(archive, part_bytes=113)
    assert len(json.loads(manifest.read_text())["parts"]) == 7
    archive.unlink()
    assert parts.join(manifest).read_bytes() == body
    archive.unlink()
    (tmp_path / "release.zip.part003").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        parts.join(manifest)
    assert not archive.exists()
    assert not (tmp_path / "release.zip.assembling").exists()


def test_release_manifest_cannot_escape_its_download_directory(tmp_path):
    manifest = tmp_path / "release.parts.json"
    manifest.write_text(json.dumps({"archive": "../outside.zip", "parts": []}))
    with pytest.raises(ValueError, match="within the manifest directory"):
        parts.join(manifest)
