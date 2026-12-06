"""Bounded, receipt-bound previews and a portable gallery for minimal studies.

Derived pictures live outside experiment workspaces. Neither rendering nor a
gallery refresh changes receipts, source arrays, reports or scientific verdicts.
The renderer runs in a disposable process so plotting cannot hold up research.
"""

from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import html
import json
import mimetypes
import os
import re
import subprocess
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

VERSION = 1
TERMINAL = {"succeeded", "failed", "cancelled"}
IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
DATA = {".npz", ".npy", ".h5", ".hdf5", ".csv", ".tsv", ".txt", ".json"}
MAX_SOURCE_BYTES = 128 * 1024**2
MAX_TOTAL_BYTES = 256 * 1024**2


def _read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(text)
    temporary.replace(path)


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=1)
def _renderer_identity():
    return [_sha(Path(__file__)), _sha(Path(__file__).with_name("visualization_renderer.py"))]


def _contained(root, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError("Artifact path must stay within its recorded directory")
    current = root
    if current.is_symlink():
        raise ValueError("Artifact directory is a symlink")
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise ValueError("Artifact path contains a symlink")
    return current


def _candidates(record):
    inputs = record.get("binding", {}).get("inputs", {})
    candidates = []
    for name, meta in sorted(record.get("artifacts", {}).items()):
        suffix = Path(name).suffix.lower()
        if name in inputs or suffix not in IMAGES | DATA:
            continue
        if not isinstance(meta, dict) or not re.fullmatch(r"[a-f0-9]{64}", meta.get("sha256", "")):
            continue
        candidates.append(dict(name=name, **{k: meta[k] for k in ("sha256", "bytes") if k in meta}))
    return candidates


def _signature(root, record):
    workspace = root / "experiments" / record["id"] / "workspace"
    sources = []
    for source in _candidates(record):
        source = source.copy()
        try:
            stat = _contained(workspace, source["name"]).stat()
            source["local"] = [stat.st_size, stat.st_mtime_ns]
        except (OSError, ValueError):
            source["local"] = None
        sources.append(source)
    identity = dict(
        version=VERSION, renderer=_renderer_identity(), status=record["status"], sources=sources
    )
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _records(root):
    records = []
    for path in sorted((root / "experiments").glob("*.json")):
        if path.is_symlink():
            continue
        row = _read(path)
        if row.get("id") == path.stem and re.fullmatch(r"exp_[a-zA-Z0-9_]+", path.stem):
            records.append(row)
    return sorted(records, key=lambda row: (row.get("created_at", 0), row["id"]))


def _cached(root, record):
    entry = _read(root / "visualizations" / record["id"] / "manifest.json")
    if entry.get("signature") != _signature(root, record):
        return None
    for figure in entry.get("figures", []):
        try:
            path = _contained(root, figure["image"])
            if not path.is_file() or _sha(path) != figure["sha256"]:
                return None
        except (OSError, ValueError, KeyError):
            return None
    return entry


def render_experiment(root, identifier):
    """Subprocess entry point; source selection and limits are host controlled."""
    from .visualization_renderer import render_sources

    root = Path(root).resolve(strict=True)
    if not re.fullmatch(r"exp_[a-zA-Z0-9_]+", identifier):
        raise ValueError("Invalid experiment identifier")
    record = _read(root / "experiments" / (identifier + ".json"))
    if record.get("id") != identifier or record.get("status") not in TERMINAL:
        raise ValueError("Render only recorded terminal experiments")
    signature = _signature(root, record)
    folder = root / "visualizations" / identifier
    folder.mkdir(parents=True, exist_ok=True)
    workspace = root / "experiments" / identifier / "workspace"
    verified, issues, retained_bytes = [], [], 0
    candidates = _candidates(record)
    # Prefer images, first/last field dumps, arrays, then diagnostic tables.
    hdf = {}
    other = []
    for source in candidates:
        name = Path(source["name"])
        if name.suffix.lower() in {".h5", ".hdf5"}:
            hdf.setdefault(str(name.parent), []).append(source)
        else:
            other.append(source)
    selected = [s for s in other if Path(s["name"]).suffix.lower() in IMAGES][:6]
    for group in list(hdf.values())[:2]:
        selected.extend(group[:1] + (group[-1:] if len(group) > 1 else []))
    selected += sorted(
        [s for s in other if Path(s["name"]).suffix.lower() not in IMAGES],
        key=lambda s: (Path(s["name"]).suffix.lower() not in {".npz", ".npy"}, s["name"]),
    )[:12]
    for source in selected:
        try:
            path = _contained(workspace, source["name"])
            size = path.stat().st_size
            if size > MAX_SOURCE_BYTES or retained_bytes + size > MAX_TOTAL_BYTES:
                issues.append(f"{source['name']}: preview byte limit exceeded")
                continue
            if size != source.get("bytes", size) or _sha(path) != source["sha256"]:
                raise ValueError("Recorded artifact changed; preview withheld")
            verified.append(source)
            retained_bytes += size
        except (OSError, ValueError) as error:
            issues.append(f"{source['name']}: {error}")
    figures, findings = render_sources(workspace, folder, verified)
    issues.extend(findings)
    for figure in figures:
        # The renderer returns a path relative to either its output directory or workspace.
        base = workspace if figure.pop("existing", False) else folder
        image = _contained(base, figure.pop("file"))
        figure.update(image=image.relative_to(root).as_posix(), sha256=_sha(image))
    entry = dict(
        version=VERSION,
        experiment=identifier,
        signature=signature,
        status="rendered" if figures else "no_preview",
        figures=figures,
        issues=issues,
        source_count=len(candidates),
        selected_source_count=len(verified),
        scope="Derived visualization; original experiment stage and claim status still apply",
    )
    if not figures and not issues:
        entry["reason"] = (
            "No supported local numeric arrays or images; scalar summaries need a domain plot. "
            "Worker-resident data must be plotted on that worker and compact figures collected."
        )
    _write(folder / "manifest.json", json.dumps(entry, indent=2, ensure_ascii=False) + "\n")
    return entry


def _gallery(root, records):
    from .artifact_groups import ArtifactGroups

    ownership = ArtifactGroups(root)
    entries, pending = [], []
    for record in records:
        if record.get("status") not in TERMINAL:
            continue
        entry = _cached(root, record)
        if entry is None:
            pending.append(record["id"])
        else:
            entries.append(
                dict(
                    entry,
                    execution=record["status"],
                    stage=record.get("stage", "evidence"),
                    research_group=ownership.experiment(record["id"]),
                )
            )
    count = sum(len(e["figures"]) for e in entries)
    intro = (
        "图片来自已登记的实验输出。通用数组预览使用图中注明的坐标与单位；"
        "物理解释及结论以科学报告为准。"
    )
    md = ["# 仿真结果图册", "", intro, "", f"共 {count} 张图；{len(pending)} 项等待处理。", ""]
    cards = []
    embedded_bytes = 0
    entries.sort(key=lambda e: (e["research_group"]["id"], e["experiment"]))
    previous_group = None
    for entry in entries:
        group = entry["research_group"]
        if group["id"] != previous_group:
            title = " / ".join(n["label"] for n in group["path"]) or "尚未关联方向"
            md += [f"## {title}", ""]
            cards.append(f'<h2 class="direction-title">{html.escape(title)}</h2>')
            previous_group = group["id"]
        identifier = entry["experiment"]
        md += [f"### {identifier}", "", f"运行：{entry['execution']}；阶段：{entry['stage']}。", ""]
        items = []
        for figure in entry["figures"]:
            caption = figure["caption"]
            url = quote(figure["image"], safe="/")
            # Escape Markdown labels as well as HTML: filenames are untrusted data.
            label = caption.replace("[", "\\[").replace("]", "\\]").replace("\n", " ")
            md += [f"![{label}]({url})", "", caption, ""]
            image_url = url
            local_image = _contained(root, figure["image"])
            size = local_image.stat().st_size
            if size <= 4 * 1024**2 and embedded_bytes + size <= 24 * 1024**2:
                media_type = mimetypes.guess_type(local_image.name)[0] or "image/png"
                image_url = f"data:{media_type};base64," + base64.b64encode(
                    local_image.read_bytes()
                ).decode("ascii")
                embedded_bytes += size
            items.append(
                f'<figure><img loading="lazy" src="{html.escape(image_url, quote=True)}" '
                f'alt="{html.escape(caption, quote=True)}">'
                f"<figcaption>{html.escape(caption)}</figcaption></figure>"
            )
        for issue in entry.get("issues", []):
            md += [f"- {issue}"]
        if not entry["figures"]:
            reason = entry.get("reason") or "; ".join(entry.get("issues", []))
            items.append(f"<p>{html.escape(reason)}</p>")
        cards.append(
            f'<section id="{identifier}"><h2>{identifier}</h2>'
            f"<p>{html.escape(entry['execution'])} · {html.escape(entry['stage'])}</p>"
            + "".join(items)
            + "</section>"
        )
    manifest = dict(version=VERSION, figure_count=count, entries=entries, pending=pending)
    _write(
        root / "visualizations" / "manifest.json", json.dumps(manifest, ensure_ascii=False) + "\n"
    )
    _write(root / "VISUALIZATIONS.md", "\n".join(md) + "\n")
    page = (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>仿真结果图册</title><style>"
        "body{font:16px/1.6 system-ui,sans-serif;color:#17212b;background:#f8fafc;"
        "max-width:1200px;margin:auto;padding:28px}section{background:white;padding:24px;"
        "margin:24px 0;border:1px solid #dbe1e7;border-radius:8px}h2{font-size:18px;"
        "overflow-wrap:anywhere}figure{margin:20px 0}img{max-width:100%;height:auto}"
        "figcaption{font-size:14px;overflow-wrap:anywhere;color:#465563}"
        "</style><h1>仿真结果图册</h1>"
        f"<p>{intro}</p><p>共 {count} 张图；{len(pending)} 项等待处理。</p>"
        + "".join(cards)
        + "</html>"
    )
    _write(root / "VISUALIZATIONS.html", page)
    # Older supervisors can keep writing their ordinary index while a companion
    # supplies previews. Keep this small navigation block fresh without touching
    # their scientific narrative or any frozen report.
    navigation = root / "RESULTS_INDEX.md"
    if navigation.is_file():
        content = navigation.read_text()
        start, end = "<!-- simulation-figures:start -->", "<!-- simulation-figures:end -->"
        block = (
            f"{start}\n\n- [Simulation figures](VISUALIZATIONS.md)\n"
            "- [Figure gallery](VISUALIZATIONS.html)\n\n"
            f"{end}\n"
        )
        if "(VISUALIZATIONS.md)" not in content or start in content:
            if start in content and end in content:
                before, rest = content.split(start, 1)
                content = before + rest.split(end, 1)[1].lstrip("\n")
            heading, separator, rest = content.partition("\n")
            _write(navigation, heading + separator + "\n" + block + "\n" + rest)
    return dict(
        index="VISUALIZATIONS.md",
        gallery="VISUALIZATIONS.html",
        figure_count=count,
        pending=len(pending),
        experiments=len(entries),
    )


def sync_visualizations(root, *, max_new=2, timeout_seconds=12):
    """Refresh a few new terminal receipts per pass; cache all completed work."""
    root = Path(root).resolve(strict=True)
    folder = root / "visualizations"
    folder.mkdir(exist_ok=True)
    with (folder / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            current = _read(folder / "manifest.json")
            return dict(
                index="VISUALIZATIONS.md",
                gallery="VISUALIZATIONS.html",
                figure_count=current.get("figure_count", 0),
                busy=True,
            )
        records = _records(root)
        fresh = [r for r in records if r.get("status") in TERMINAL and _cached(root, r) is None]
        for record in fresh[:max_new]:
            try:
                env = dict(
                    os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
                )
                env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "conjecture_solver.research_visualizations",
                        str(root),
                        "--experiment",
                        record["id"],
                    ],
                    check=True,
                    timeout=timeout_seconds,
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
            except (OSError, subprocess.SubprocessError) as error:
                entry = dict(
                    experiment=record["id"],
                    signature=_signature(root, record),
                    figures=[],
                    status="error",
                    issues=[f"Preview unavailable: {type(error).__name__}"],
                )
                _write(folder / record["id"] / "manifest.json", json.dumps(entry) + "\n")
        return _gallery(root, records)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--experiment")
    parser.add_argument("--max-new", type=int, default=1000)
    parser.add_argument("--watch-pid", type=int)
    args = parser.parse_args(argv)
    if args.experiment:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
        render_experiment(args.root, args.experiment)
        return
    if args.watch_pid:
        # Companion for an already-running controller; no restart of its numerical jobs.
        initial = Path(f"/proc/{args.watch_pid}/stat").read_text().split()[21]
        while True:
            try:
                if Path(f"/proc/{args.watch_pid}/stat").read_text().split()[21] != initial:
                    break
            except OSError:
                break
            sync_visualizations(args.root, max_new=2)
            time.sleep(20)
        sync_visualizations(args.root, max_new=args.max_new)
    else:
        print(json.dumps(sync_visualizations(args.root, max_new=args.max_new), ensure_ascii=False))


if __name__ == "__main__":
    main()
