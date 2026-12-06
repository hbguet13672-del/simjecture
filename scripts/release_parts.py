"""Split large releases for GitHub assets, or download and join their verified parts."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def split(archive, *, part_bytes=1536 * 1024**2, download_base=None):
    if not 0 < part_bytes < 2 * 1024**3:
        raise ValueError("Choose parts smaller than GitHub's 2 GiB asset limit")
    parts, whole = [], hashlib.sha256()
    with archive.open("rb") as source:
        while True:
            block = source.read(min(1024**2, part_bytes))
            if not block:
                break
            target = archive.with_name(f"{archive.name}.part{len(parts) + 1:03d}")
            part_hash, size = hashlib.sha256(), 0
            with target.open("xb") as output:
                while block:
                    output.write(block)
                    part_hash.update(block)
                    whole.update(block)
                    size += len(block)
                    block = (
                        source.read(min(1024**2, part_bytes - size)) if size < part_bytes else b""
                    )
            parts.append({"name": target.name, "bytes": size, "sha256": part_hash.hexdigest()})
    result = {"schema_version": 1, "archive": archive.name, "bytes": archive.stat().st_size,
              "sha256": whole.hexdigest(), "download_base": download_base, "parts": parts}
    manifest = archive.with_suffix(".parts.json")
    manifest.write_text(json.dumps(result, indent=2) + "\n")
    return manifest


def join(manifest, *, download=False):
    record = json.loads(manifest.read_text())
    folder = manifest.resolve().parent
    names = [record["archive"], *(p["name"] for p in record["parts"])]
    if any(name in {"", ".", ".."} or Path(name).name != name or "/" in name or "\\" in name
           for name in names):
        raise ValueError("Release filenames must stay within the manifest directory")
    if len({p["name"] for p in record["parts"]}) != len(record["parts"]):
        raise ValueError("Duplicate release parts")
    target = folder / record["archive"]
    if target.exists():
        if target.stat().st_size == record["bytes"] and digest(target) == record["sha256"]:
            return target
        raise ValueError("An existing output differs from the release; choose a new directory")
    temporary = target.with_name(target.name + ".assembling")
    if temporary.exists():
        raise ValueError(f"Previous assembly file already exists: {temporary}")
    try:
        with temporary.open("xb") as output:
            for part in record["parts"]:
                path = folder / part["name"]
                if not path.exists() and download:
                    url = (record.get("download_base") or "").rstrip("/")
                    if not url.startswith("https://github.com/"):
                        raise ValueError("Missing GitHub release download URL")
                    partial = path.with_name(path.name + ".downloading")
                    if partial.exists():
                        raise ValueError(f"Previous download file already exists: {partial}")
                    try:
                        with (
                            urllib.request.urlopen(url + "/" + part["name"], timeout=60) as src,
                            partial.open("xb") as dst,
                        ):
                            shutil.copyfileobj(src, dst, length=1024**2)
                        if (partial.stat().st_size != part["bytes"]
                                or digest(partial) != part["sha256"]):
                            raise ValueError(f"Downloaded part checksum mismatch: {path.name}")
                        partial.replace(path)
                    finally:
                        partial.unlink(missing_ok=True)
                if path.stat().st_size != part["bytes"] or digest(path) != part["sha256"]:
                    raise ValueError(f"Release part checksum mismatch: {path.name}")
                with path.open("rb") as source:
                    shutil.copyfileobj(source, output, length=1024**2)
        if temporary.stat().st_size != record["bytes"] or digest(temporary) != record["sha256"]:
            raise ValueError("Assembled release checksum mismatch")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    splitter = commands.add_parser("split")
    splitter.add_argument("archive", type=Path)
    splitter.add_argument("--download-base")
    merger = commands.add_parser("join")
    merger.add_argument("manifest", type=Path)
    merger.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.command == "split":
        print(split(args.archive.resolve(), download_base=args.download_base))
    else:
        print(join(args.manifest.resolve(), download=args.download))
