"""Complete material inventories and a fail-closed reading gate for global reviews.

Coverage records delivered bytes and per-source interpretation, not comprehension.
It never treats hashes, binary metadata or a partial JSON selection as a full read.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import sqlite3
import subprocess
import tarfile
import time
import zipfile
from contextlib import closing
from pathlib import Path

from .review_assets import freeze_file, freeze_json, read_asset

MANIFEST = "required-reading.json"
PROGRESS = "reading-progress.json"
RUNTIME_DIRS = {".git", ".venv", "__pycache__", ".cache", "node_modules"}
PRIVATE_NAMES = {"provider.json", "api-connection.json", "credentials.json", ".env"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".tif", ".tiff"}
ATHENA_SNAPSHOT_ADAPTER = "athena-cell-state-f64-v1"
ATHENA_COLUMNS = ["density", "M1", "M2", "M3", "B1", "B2", "B3", "energy", "pressure", "reserved"]
ESCAPED_CONTEXT_ADAPTER = "utf8-control-escaped-context-v1"
NUMERIC_CSV_ADAPTER = "numeric-csv-full-scan-v1"


def _numeric_csv_view(frozen, reference):
    """Read every numeric row and retain exact distributions plus bounded trend/spatial maps."""
    import csv

    import numpy as np

    try:
        with frozen.open("r", encoding="utf-8-sig", errors="strict", newline="") as stream:
            rows = csv.reader(stream)
            header = next(rows)
            if len(header) < 2 or not any(any(ch.isalpha() for ch in field) for field in header):
                return None
            values = []
            for row in rows:
                if not row:
                    continue
                if len(row) != len(header):
                    return None
                values.append([float(value) if value.strip() else float("nan") for value in row])
    except (OSError, UnicodeError, csv.Error, ValueError, StopIteration):
        return None
    if not values:
        return None
    matrix = np.asarray(values, dtype=float)
    names = [field.strip() or f"column_{i}" for i, field in enumerate(header)]
    time_index = next(
        (i for i, name in enumerate(names) if name.casefold().startswith("time")), None
    )
    x_index = next((i for i, name in enumerate(names)
                    if name.casefold() in {"x", "x_mm", "x_m", "x1", "x1_mm"}), None)
    y_index = next((i for i, name in enumerate(names)
                    if name.casefold() in {"y", "y_mm", "y_m", "x2", "x2_mm"}), None)
    fields = {}
    for index, name in enumerate(names):
        column = matrix[:, index]
        finite = column[np.isfinite(column)]
        if finite.size:
            q01, q50, q99 = np.quantile(finite, [0.01, 0.5, 0.99])
            distribution = dict(
                finite_rows=int(finite.size),
                minimum=float(finite.min()),
                maximum=float(finite.max()),
                mean=float(finite.mean()), standard_deviation=float(finite.std()),
                p01=float(q01), p50=float(q50), p99=float(q99),
            )
        else:
            distribution = dict(finite_rows=0, minimum=None, maximum=None, mean=None,
                                standard_deviation=None, p01=None, p50=None, p99=None)
        trace = []
        for start, block in zip(
            np.array_split(np.arange(len(column)), min(32, len(column))),
            np.array_split(column, min(32, len(column))), strict=True,
        ):
            observed = block[np.isfinite(block)]
            if len(start):
                trace.append(dict(
                    first_row=int(start[0]), last_row=int(start[-1]),
                    minimum=float(observed.min()) if observed.size else None,
                    mean=float(observed.mean()) if observed.size else None,
                    maximum=float(observed.max()) if observed.size else None,
                ))
        fields[name] = distribution | {"row_order_trace": trace}

    spatial_names = [
        name for i, name in enumerate(names) if i not in {time_index, x_index, y_index}
    ]
    spatial = None
    if x_index is not None and y_index is not None:
        x_values, x_inverse = np.unique(matrix[:, x_index], return_inverse=True)
        y_values, y_inverse = np.unique(matrix[:, y_index], return_inverse=True)
        tile_count = 8
        x_bins = np.minimum(x_inverse * tile_count // max(1, len(x_values)), tile_count - 1)
        y_bins = np.minimum(y_inverse * tile_count // max(1, len(y_values)), tile_count - 1)
        group_values = (
            np.unique(matrix[:, time_index]) if time_index is not None else np.asarray([None])
        )
        groups = np.array_split(group_values, min(16, len(group_values)))
        spatial = []
        for group in groups:
            mask = (
                np.ones(len(matrix), dtype=bool)
                if time_index is None else np.isin(matrix[:, time_index], group)
            )
            frame = dict(
                time_min=float(group[0]) if time_index is not None else None,
                time_max=float(group[-1]) if time_index is not None else None,
                fields={},
            )
            bins = y_bins[mask] * tile_count + x_bins[mask]
            counts = np.bincount(bins, minlength=tile_count * tile_count)
            for name in spatial_names:
                index = names.index(name)
                column = matrix[mask, index]
                finite = np.isfinite(column)
                sums = np.bincount(
                    bins[finite], weights=column[finite], minlength=tile_count * tile_count
                )
                mean = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
                grid = mean.reshape(tile_count, tile_count)
                frame["fields"][name] = [
                    [float(value) if np.isfinite(value) else None for value in row]
                    for row in grid
                ]
            spatial.append(frame)
    return dict(
        adapter=NUMERIC_CSV_ADAPTER,
        source_sha256=reference["sha256"],
        source_bytes=reference["bytes"],
        columns=names,
        rows=int(matrix.shape[0]),
        fields=fields,
        spatial_time_grids=spatial,
        audit=dict(
            all_source_bytes_scanned=reference["bytes"],
            all_rows_scanned=int(matrix.shape[0]),
            all_cells_scanned=int(matrix.size),
            nonfinite_values=int(matrix.size - np.isfinite(matrix).sum()),
            interpretation=(
                "Exact full-column distributions plus an ordered row trace and, when "
                "coordinates are present, up to 16 time groups of complete 8x8 spatial "
                "tile means. Original rows remain hash-bound; the reviewer sees this "
                "bounded numerical view, not every raw row."
            ),
        ),
    )


def _escaped_context_view(frozen, reference):
    raw = frozen.read_bytes()
    return dict(
        adapter=ESCAPED_CONTEXT_ADAPTER,
        source_sha256=reference["sha256"],
        source_bytes=len(raw),
        content=raw.decode("utf-8", errors="backslashreplace"),
        audit=dict(
            all_source_bytes_scanned=len(raw),
            interpretation=(
                "UTF-8 context text with invalid bytes escaped and control characters "
                "serialized safely."
            ),
        ),
    )


def _athena_complete_values(frozen, reference):
    """Lossless scientific-value view: every native double, in cell and field order."""
    import numpy as np

    raw = frozen.read_bytes()
    values = np.frombuffer(raw, dtype="<f8").reshape(-1, len(ATHENA_COLUMNS))
    lines = [json.dumps(dict(
        source_sha256=reference["sha256"], source_bytes=len(raw),
        dtype="little-endian float64", columns=ATHENA_COLUMNS,
        row_order="Cell rows in C order; values round-trip to the original finite float64 bits.",
        run_length_encoding=(
            "Consecutive identical cell rows are encoded as repeat count plus values."
        ),
        nonfinite_encoding="Nonfinite payloads retain exact native bits as IEEE754_HEX.",
    ), ensure_ascii=False)]
    previous, repeats = None, 0
    for row in values:
        cells = []
        for value in row:
            if np.isfinite(value):
                cells.append(float(value))
            else:
                cells.append("IEEE754_HEX:" + value.tobytes().hex())
        encoded = json.dumps(cells, separators=(",", ":"), allow_nan=False)
        if encoded == previous:
            repeats += 1
            continue
        if previous is not None:
            lines.append(previous if repeats == 1 else '{"repeat":' + str(repeats)
                         + ',"values":' + previous + '}')
        previous, repeats = encoded, 1
    if previous is not None:
        lines.append(previous if repeats == 1 else '{"repeat":' + str(repeats)
                     + ',"values":' + previous + '}')
    data = ("\n".join(lines) + "\n").encode()
    return data


def _athena_snapshot_view(frozen, reference):
    """Scan a known native cell-state dump and retain a bounded, spatially resolved view."""
    import math
    import re

    import numpy as np

    if not re.fullmatch(r"state_\d{4}\.bin", Path(reference.get("source_name", "")).name):
        return None
    raw = frozen.read_bytes()
    if len(raw) % (8 * len(ATHENA_COLUMNS)):
        return None
    cells = len(raw) // (8 * len(ATHENA_COLUMNS))
    side = math.isqrt(cells)
    if side * side != cells or not 40 <= side <= 512:
        return None
    values = np.frombuffer(raw, dtype="<f8")
    grid = values.reshape(side, side, len(ATHENA_COLUMNS))
    fields = {}
    for index, name in enumerate(ATHENA_COLUMNS):
        plane = grid[:, :, index]
        finite = plane[np.isfinite(plane)]
        if finite.size:
            quantiles = np.quantile(finite, [0.01, 0.5, 0.99])
            stats = dict(
                finite_cells=int(finite.size),
                minimum=float(finite.min()),
                maximum=float(finite.max()),
                mean=float(finite.mean()),
                standard_deviation=float(finite.std()),
                p01=float(quantiles[0]),
                p50=float(quantiles[1]),
                p99=float(quantiles[2]),
            )
        else:
            stats = dict(finite_cells=0, minimum=None, maximum=None, mean=None,
                         standard_deviation=None, p01=None, p50=None, p99=None)
        bins = []
        for row in np.array_split(plane, min(16, side), axis=0):
            bin_row = []
            for block in np.array_split(row, min(16, side), axis=1):
                local = block[np.isfinite(block)]
                bin_row.append(float(local.mean()) if local.size else None)
            bins.append(bin_row)
        fields[name] = stats | {"spatial_mean_grid": bins}
    return dict(
        adapter=ATHENA_SNAPSHOT_ADAPTER,
        source_sha256=reference["sha256"],
        source_bytes=len(raw),
        source_dtype="little-endian float64",
        shape=[side, side, len(ATHENA_COLUMNS)],
        row_order="C row-major; each cell stores the 10 named fields in order",
        fields=fields,
        audit=dict(
            all_source_bytes_scanned=len(raw),
            all_cells_scanned=int(cells),
            all_fields_scanned=int(cells * len(ATHENA_COLUMNS)),
            nonfinite_values=int(values.size - np.isfinite(values).sum()),
            interpretation=(
                "Statistics cover every cell. Each spatial_mean_grid partitions the full "
                "field into at most 16x16 tiles. Raw floating-point values remain available "
                "by the hash-bound source; the reviewer sees this bounded numerical view."
            ),
        ),
    )


def _read(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else default


def _write(path, value):
    from .research_service import put

    put(Path(path), value)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def build_inventory(root, invocation, tracks, body):
    """Freeze every scientific file, including large and previously omitted inputs.

    Runtime/cache/credential exclusions and unavailable formats are explicit. Archives
    expand without filesystem extraction. Unknown binary material blocks completion.
    """
    root, invocation = Path(root), Path(invocation)
    entries, exclusions, processed = {}, [], {}

    def add(reference, label, mode="text", original=None):
        key = reference["sha256"]
        entry = entries.setdefault(key, dict(
            sha256=key, reference=reference, mode=mode, aliases=[], original=original,
        ))
        if label not in entry["aliases"]:
            entry["aliases"].append(label)
        return entry

    def block(reference, label, reason):
        entry = add(reference, label, mode="blocked")
        entry["blocker"] = reason

    def content(path, label, depth=0):
        if any(part in PRIVATE_NAMES or part.startswith(".env")
               for part in Path(label.replace("!", "/")).parts):
            exclusions.append(dict(path=label, reason="Private connection configuration"))
            return
        reference = freeze_file(root, path)
        prior = processed.get(reference["sha256"])
        if prior is not None:
            for key in prior:
                if label not in entries[key]["aliases"]:
                    entries[key]["aliases"].append(label)
            return
        keys_before = set(entries)
        processed[reference["sha256"]] = []
        try:
            decode_content(reference, label, depth)
        finally:
            processed[reference["sha256"]] = list(set(entries) - keys_before)

    def decode_content(reference, label, depth):
        frozen = root / reference["path"]
        with frozen.open("rb") as stream:
            header = stream.read(1024)
        suffix = Path(label.split("!")[-1]).suffix.lower()
        source_name = label.split("!")[-1]
        if suffix == ".bin" and Path(source_name).name.startswith("state_"):
            view = _athena_snapshot_view(frozen, reference | {"source_name": source_name})
            if view is not None:
                entry = add(reference, label, mode="structured")
                entry["adapter"] = view["adapter"]
                entry["structured_view"] = freeze_json(root, view)
                data = _athena_complete_values(frozen, reference)
                target = invocation / "complete-numeric-view.jsonl"
                target.write_bytes(data)
                entry["complete_view"] = freeze_file(root, target)
                target.unlink()
                return
        if (suffix == ".txt" and "/tool_logs/context-pages/" in label.replace("\\", "/")
                and b"\x00" in header):
            view = _escaped_context_view(frozen, reference)
            entry = add(reference, label, mode="structured")
            entry["adapter"] = view["adapter"]
            entry["structured_view"] = freeze_json(root, view)
            entry["complete_view"] = entry["structured_view"]
            return
        if suffix == ".csv" and reference["bytes"] >= 512 * 1024:
            view = _numeric_csv_view(frozen, reference)
            if view is not None:
                entry = add(reference, label)
                entry["navigation_view"] = freeze_json(root, view)
                return
        if header.startswith(b"\x7fELF") or suffix in {
            ".o", ".so", ".deb", ".ttf", ".traineddata",
        }:
            exclusions.append(dict(path=label, reason="Executable or installed runtime dependency",
                                   sha256=reference["sha256"]))
            return
        if suffix in IMAGE_SUFFIXES or header.startswith((b"\x89PNG", b"\xff\xd8\xff", b"GIF8")):
            try:
                from PIL import Image

                with Image.open(frozen) as picture:
                    if getattr(picture, "n_frames", 1) > 1:
                        frames = []
                        for index in range(picture.n_frames):
                            picture.seek(index)
                            target = invocation / (reference["sha256"] + f"-{index}.png")
                            picture.convert("RGB").save(target)
                            frames.append(dict(frame=index, duration=picture.info.get("duration")))
                            content(target, label + f"!frame-{index}.png", depth)
                        add(freeze_json(root, dict(original=reference, frames=frames)), label,
                            original=reference)
                        return
            except (OSError, ValueError) as error:
                block(reference, label, "Image could not be fully decoded: " + str(error)[:300])
                return
            add(reference, label, mode="image")
            return
        if header.startswith(b"%PDF-"):
            try:
                from pypdf import PdfReader

                reader = PdfReader(frozen)
                pages = []
                for index, page in enumerate(reader.pages):
                    text = page.extract_text() or ""
                    pages.append(dict(page=index + 1, text=text))
                # All pages are retained. The original PDF is still separately hash-bound.
                add(freeze_json(root, dict(original=reference, pages=pages)), label,
                    original=reference)
                renderer = shutil.which("pdftoppm")
                prefix = invocation / ("pdf-" + reference["sha256"])
                if renderer is not None:
                    subprocess.run([renderer, "-r", "100", "-png", str(frozen), str(prefix)],
                                   check=True, capture_output=True, timeout=180)
                else:
                    import pypdfium2 as pdfium

                    document = pdfium.PdfDocument(frozen)
                    try:
                        for index in range(len(document)):
                            page = document[index]
                            try:
                                bitmap = page.render(scale=1.5)
                                try:
                                    bitmap.to_pil().save(str(prefix) + f"-{index + 1}.png")
                                finally:
                                    bitmap.close()
                            finally:
                                page.close()
                    finally:
                        document.close()
                for page in sorted(invocation.glob(prefix.name + "-*.png")):
                    content(page, label + "!" + page.name)
            except Exception as error:
                block(reference, label, "PDF could not be fully decoded: " + str(error)[:300])
            return
        npz = False
        if zipfile.is_zipfile(frozen):
            with zipfile.ZipFile(frozen) as package:
                npz = bool(package.namelist()) and all(
                    name.endswith(".npy") for name in package.namelist()
                )
        if suffix in {".npz", ".npy"} or header.startswith(b"\x93NUMPY") or npz:
            try:
                import numpy as np

                def values(array):
                    if np.iscomplexobj(array):
                        return dict(real=values(array.real), imaginary=values(array.imag))
                    if array.dtype.kind in {"f", "c"} and not np.isfinite(array).all():
                        # Preserve every cell, including explicit non-finite observations.
                        return np.where(np.isfinite(array), array.astype(str),
                                        np.where(np.isnan(array), "NaN",
                                                 np.where(array > 0, "+Inf", "-Inf"))).tolist()
                    return array.tolist()

                def field(array):
                    return dict(dtype=str(array.dtype), shape=list(array.shape),
                                values=values(array))

                if npz:
                    with np.load(frozen, allow_pickle=False) as arrays:
                        decoded = {key: field(arrays[key]) for key in arrays.files}
                else:
                    decoded = field(np.load(frozen, allow_pickle=False))
                add(freeze_json(root, dict(original=reference, arrays=decoded)), label,
                    original=reference)
            except Exception as error:
                block(reference, label, "Numerical arrays not fully decoded: " + str(error)[:300])
            return
        if header.startswith(b"SQLite format 3"):
            try:
                with closing(sqlite3.connect(frozen.as_uri() + "?mode=ro", uri=True)) as db:
                    tables = [r[0] for r in db.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
                    )]
                    decoded = {}
                    for table in tables:
                        quoted = '"' + table.replace('"', '""') + '"'
                        cursor = db.execute("SELECT * FROM " + quoted)
                        decoded[table] = dict(columns=[c[0] for c in cursor.description], rows=[
                            [dict(bytes_hex=v.hex()) if isinstance(v, bytes) else v for v in row]
                            for row in cursor
                        ])
                add(freeze_json(root, dict(original=reference, tables=decoded)), label,
                    original=reference)
            except (OSError, sqlite3.Error, ValueError) as error:
                block(reference, label, "Database read failed: " + str(error)[:300])
            return
        archive = (suffix in {".gz", ".tgz", ".zip", ".tar"}
                   or header.startswith((b"PK\x03\x04", b"\x1f\x8b")))
        if archive:
            if depth >= 8:
                block(reference, label, "Nested archive needs another reader; approval is blocked")
                return
            members = []
            try:
                if zipfile.is_zipfile(frozen):
                    with zipfile.ZipFile(frozen) as package:
                        for item in package.infolist():
                            if item.is_dir():
                                continue
                            data = package.read(item)
                            digest = hashlib.sha256(data).hexdigest()
                            target = root / "review_objects" / digest
                            if not target.exists():
                                target.write_bytes(data)
                            members.append(dict(name=item.filename, sha256=digest, bytes=len(data)))
                            content(target, label + "!" + item.filename, depth + 1)
                elif header.startswith(b"\x1f\x8b") and not tarfile.is_tarfile(frozen):
                    with gzip.open(frozen, "rb") as source:
                        raw = source.read()
                    digest = hashlib.sha256(raw).hexdigest()
                    target = root / "review_objects" / digest
                    if not target.exists():
                        target.write_bytes(raw)
                    name = label.removesuffix(".gz")
                    members.append(dict(name=name, sha256=digest, bytes=len(raw)))
                    content(target, name, depth + 1)
                else:
                    with tarfile.open(frozen) as package:
                        for item in package:
                            if item.isdir():
                                continue
                            if not item.isfile():
                                members.append(dict(name=item.name, link=item.linkname,
                                                    kind="archive_link"))
                                continue
                            with package.extractfile(item) as source:
                                digest = hashlib.sha256()
                                temporary = invocation / "archive-member.tmp"
                                with temporary.open("wb") as target:
                                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                                        digest.update(chunk)
                                        target.write(chunk)
                            target = root / "review_objects" / digest.hexdigest()
                            if target.exists():
                                temporary.unlink()
                            else:
                                temporary.replace(target)
                            members.append(dict(name=item.name, sha256=digest.hexdigest(),
                                                bytes=item.size))
                            content(target, label + "!" + item.name, depth + 1)
                add(freeze_json(root, dict(original=reference, members=members)), label,
                    original=reference)
            except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as error:
                block(reference, label, "Archive not fully readable: " + str(error)[:300])
            return
        try:
            if b"\x00" in header:
                raise UnicodeError("Binary format requires a format-aware reader")
            # Validate the entire text, not only its header; no arbitrary size cutoff.
            with frozen.open(encoding="utf-8-sig", errors="strict") as source:
                for _ in source:
                    pass
        except UnicodeError as error:
            try:
                from .scientific_data import selected_data

                value, info = selected_data(frozen)
                add(freeze_json(root, dict(original=reference, data=value, decoding=info)), label,
                    original=reference)
                return
            except (ValueError, OSError, ImportError):
                pass
            if suffix in {".log", ".stderr", ".stdout"}:
                text = frozen.read_bytes().decode("utf-8", errors="backslashreplace")
                add(freeze_json(root, dict(original=reference, text=text,
                                           encoding="UTF-8; invalid bytes retained as escapes")),
                    label, original=reference)
                return
            block(reference, label, str(error)[:300])
            return
        add(reference, label)

    def visit(directory, prefix):
        if not directory.is_dir():
            return
        for path in sorted(directory.rglob("*")):
            relative = path.relative_to(directory)
            label = prefix + "/" + relative.as_posix()
            if any(part in RUNTIME_DIRS for part in relative.parts):
                continue
            if path.name in PRIVATE_NAMES or path.name.startswith(".env"):
                exclusions.append(dict(path=label, reason="Private connection configuration"))
                continue
            if path.is_symlink():
                # Installed command/library links are infrastructure. A scientific
                # source link must never disappear silently from the reading gate.
                if (path.name.startswith("lib") and ".so" in path.name
                        or relative.parts[-2:] == ("bin", "python")
                        or "/usr/share/doc/" in label):
                    exclusions.append(dict(path=label, reason="Installed runtime dependency link"))
                else:
                    reference = freeze_json(root, dict(source=label, target=str(path.readlink())))
                    block(reference, label, "Scientific source link requires a frozen local copy")
                continue
            if path.is_file():
                content(path, label)

    for name, service in tracks.items():
        visit(service.work, name + ":research")
        for kind in ("commitments", "reviews", "methods", "notebook", "director",
                     "report_reviews", "operator_steering", "operator_resumptions"):
            visit(service.root / kind, name + ":" + kind)
        for path in sorted(service.root.glob("*.json")):
            if path.name == "study-launch.json":
                # No credentials are embedded in launch contracts, only private file paths.
                content(path, name + ":" + path.name)
            elif not path.name.startswith("."):
                content(path, name + ":" + path.name)
        for experiment in service._all("experiments"):
            identifier = experiment["id"]
            receipt = service.root / "experiments" / (identifier + ".json")
            content(receipt, name + ":" + identifier)
            workspace = service.root / "experiments" / identifier / "workspace"
            if experiment["status"] in {"queued", "running"}:
                exclusions.append(dict(path=name + ":" + identifier + "/live_outputs",
                                       reason="Incomplete live outputs are not completed evidence"))
                continue
            inputs = (experiment.get("binding") or {}).get("inputs", {})
            for item in dict.fromkeys([
                *inputs,
                *experiment.get("outputs", []),
            ]):
                source = workspace / item
                if source.is_file() and not source.is_symlink():
                    expected = inputs.get(item) or (experiment.get("artifacts") or {}).get(
                        item, {}
                    ).get("sha256")
                    if expected:
                        from .research_service import sha

                        if sha(source) != expected:
                            missing = freeze_json(root, dict(experiment=identifier, source=item,
                                                             expected_sha256=expected))
                            block(missing, name + ":" + identifier + "/" + item,
                                  "Recorded scientific artifact identity changed")
                    content(source, name + ":" + identifier + "/" + item)
                elif item in inputs or item in (experiment.get("artifacts") or {}):
                    missing = freeze_json(root, dict(experiment=identifier, unavailable=item,
                                                     metadata=inputs.get(item) or experiment[
                                                         "artifacts"
                                                     ][item]))
                    block(missing, name + ":" + identifier + "/" + item,
                          "Recorded scientific artifact is unavailable locally")
        for journal in (service.root / "scientific_harness").glob("*.sqlite"):
            content(journal, name + ":scientific_harness/" + journal.name)
    add(freeze_json(root, body), "campaign:frozen_review_packet")
    result = dict(
        schema=1, created_at=time.time(), review_root=str(root), invocation=str(invocation),
        entries=sorted(entries.values(), key=lambda entry: (entry["aliases"][0], entry["sha256"])),
        exclusions=exclusions,
        authority="All inventoried scientific materials must be read before any global decision",
        limitations="Recorded delivery plus interpretation does not prove model comprehension",
    )
    _write(invocation / MANIFEST, result)
    return result


class ReadingGate:
    def __init__(self, root, invocation, expected_sha256=None):
        self.root, self.invocation = Path(root), Path(invocation)
        path = self.invocation / MANIFEST
        if expected_sha256 and hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
            raise ValueError("Required-reading manifest identity changed")
        self.manifest = _read(path)
        if self.manifest["review_root"] != str(self.root):
            raise ValueError("Reading manifest belongs to a different campaign")
        self.entries = {e["sha256"]: e for e in self.manifest["entries"]}
        self.identity = hashlib.sha256(path.read_bytes()).hexdigest()
        self.path = self.invocation / PROGRESS
        self.progress = _read(self.path, dict(manifest_sha256=self.identity, sources={}))
        if self.progress["manifest_sha256"] != self.identity:
            raise ValueError("Reading progress belongs to a different material snapshot")
        self._verified_structured = {}

    def delivered(self, page):
        """Called only after a successful model request containing this exact page."""
        if page.get("view") == "required_material_batch":
            for item in page["pages"]:
                self.delivered(item)
            return
        digest = page.get("sha256")
        entry = self.entries.get(digest)
        if (not entry or page.get("json_path") or entry["mode"] != "text"
                or "content" not in page):
            return
        raw = page.get("content", "").encode()
        offset = page.get("offset")
        if type(offset) is not int or offset < 0 or len(raw) != page.get("bytes"):
            raise ValueError("Invalid delivered material page")
        with (self.root / entry["reference"]["path"]).open("rb") as stream:
            stream.seek(offset)
            if stream.read(len(raw)) != raw:
                raise ValueError("Delivered material differs from its frozen source")
        record = self.progress["sources"].setdefault(digest, dict(ranges=[]))
        ranges = sorted([*record["ranges"], [offset, offset + len(raw)]])
        merged = []
        for start, end in ranges:
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        record["ranges"] = merged
        self.save()

    def image_delivered(self, digest):
        if self.entries[digest]["mode"] != "image":
            raise ValueError("This source is not an image")
        self.progress["sources"].setdefault(digest, {})["image_delivered"] = True
        self.save()

    def fully_delivered(self, digest):
        entry = self.entries[digest]
        record = self.progress["sources"].get(digest, {})
        if entry["mode"] == "image":
            return record.get("image_delivered", False)
        if entry["mode"] == "structured":
            return (
            entry.get("adapter") in {
                ATHENA_SNAPSHOT_ADAPTER, ESCAPED_CONTEXT_ADAPTER, NUMERIC_CSV_ADAPTER
            }
                and record.get("complete_view_sha256")
                == entry.get("complete_view", {}).get("sha256")
                and record.get("complete_view_ranges")
                == [[0, entry.get("complete_view", {}).get("bytes")]]
                and self._structured_objects_current(entry)
            )
        return entry["mode"] == "text" and (
            entry["reference"]["bytes"] == 0
            or record.get("ranges") == [[0, entry["reference"]["bytes"]]]
        )

    def _structured_objects_current(self, entry):
        from .research_service import sha

        references = [entry[key] for key in ["reference", "structured_view", "complete_view"]]
        try:
            signature = tuple(
                (r["sha256"], *(getattr((self.root / r["path"]).stat(), field)
                                for field in ["st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"]))
                for r in references
            )
        except OSError:
            return False
        if self._verified_structured.get(entry["sha256"]) == signature:
            return True
        for key in ["reference", "structured_view", "complete_view"]:
            reference = entry[key]
            path = self.root / reference["path"]
            if (path.is_symlink() or not path.is_file() or sha(path) != reference["sha256"]):
                return False
        view = _read(self.root / entry["structured_view"]["path"], {})
        valid = (
            entry.get("adapter") in {
                ATHENA_SNAPSHOT_ADAPTER, ESCAPED_CONTEXT_ADAPTER, NUMERIC_CSV_ADAPTER
            }
            and view.get("adapter") == entry["adapter"]
            and view.get("source_sha256") == entry["reference"]["sha256"]
            and view.get("source_bytes") == entry["reference"]["bytes"]
            and view.get("audit", {}).get("all_source_bytes_scanned") == entry["reference"]["bytes"]
        )
        if valid:
            self._verified_structured[entry["sha256"]] = signature
        return valid

    def complete_structured_page(self, digest, page, request):
        entry = self.entries.get(digest, {})
        reference = entry.get("complete_view", {})
        if (entry.get("mode") != "structured" or not self._structured_objects_current(entry)
                or page.get("sha256") != reference.get("sha256")
                or page.get("json_path") or not request or "content" not in page):
            raise ValueError("Complete numeric source requires all decoded-value pages")
        raw = page["content"].encode()
        offset = page.get("offset")
        if type(offset) is not int or offset < 0 or len(raw) != page.get("bytes"):
            raise ValueError("Invalid complete numerical value page")
        with (self.root / reference["path"]).open("rb") as stream:
            stream.seek(offset)
            if stream.read(len(raw)) != raw:
                raise ValueError("Numerical values differ from their complete frozen view")
        record = self.progress["sources"].setdefault(digest, {})
        ranges = sorted([*record.get("complete_view_ranges", []), [offset, offset + len(raw)]])
        merged = []
        for start, end in ranges:
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        record.update(complete_view_ranges=merged, complete_view_sha256=reference["sha256"],
                      reader_request=request)
        self.save()

    def structured_delivered(self, digest, view, request):
        """Record successful model delivery of a deterministic, hash-bound numeric view."""
        entry = self.entries.get(digest, {})
        path = entry.get("structured_view", {}).get("path", "/nonexistent")
        expected = _read(self.root / path, {})
        if (entry.get("mode") != "structured" or not self._structured_objects_current(entry)
                or view != expected or not isinstance(request, str) or not request):
            raise ValueError("Structured review view differs from its complete hash-bound source")
        self.progress["sources"].setdefault(digest, {})["structured_delivery"] = dict(
            adapter=entry["adapter"], source_sha256=digest,
            view_sha256=entry["structured_view"]["sha256"], request=request,
            source_bytes=entry["reference"]["bytes"], at=time.time(),
        )
        self.save()

    def note(self, digest, finding, relevance):
        self._validate_note(digest, finding, relevance)
        self.progress["sources"].setdefault(digest, {})["note"] = dict(
            finding=finding, relevance=relevance, at=time.time(),
        )
        self.save()
        return self.status()

    def _validate_note(self, digest, finding, relevance):
        if digest not in self.entries or not self.fully_delivered(digest):
            raise ValueError("Read the complete source before recording its interpretation")
        if (not isinstance(finding, str) or not 16 <= len(finding.strip()) <= 4000
                or not isinstance(relevance, str) or not 16 <= len(relevance.strip()) <= 2400):
            raise ValueError("Record a concrete finding and its relevance to the original goal")

    def notes(self, records):
        if not isinstance(records, list) or not 1 <= len(records) <= 64:
            raise ValueError("Supply 1..64 distinct source interpretations")
        seen = set()
        for record in records:
            if not isinstance(record, dict) or set(record) != {"sha256", "finding", "relevance"}:
                raise ValueError("Each interpretation requires sha256, finding and relevance")
            digest = record["sha256"]
            if not isinstance(digest, str) or digest in seen:
                raise ValueError("Supply distinct source interpretations")
            seen.add(digest)
            self._validate_note(digest, record["finding"], record["relevance"])
        for record in records:
            self.progress["sources"].setdefault(record["sha256"], {})["note"] = dict(
                finding=record["finding"], relevance=record["relevance"], at=time.time(),
            )
        self.save()
        return self.status()

    def next_batch(self, max_bytes=262144, max_sources=32):
        """Deliver bounded source pages together; delivery and notes remain per source."""
        if (type(max_bytes) is not int or not 1 <= max_bytes <= 1048576
                or type(max_sources) is not int or not 1 <= max_sources <= 64):
            raise ValueError("Use 1..1048576 bytes and 1..64 sources per batch")
        pages, interpretations = [], []
        remaining, sources = max_bytes, 0
        for digest, entry in self.entries.items():
            if self.progress["sources"].get(digest, {}).get("note") or entry["mode"] == "blocked":
                continue
            if self.fully_delivered(digest):
                interpretations.append(dict(sha256=digest, aliases=entry["aliases"]))
                sources += 1
            elif entry["mode"] == "image":
                if not pages and not interpretations:
                    return dict(sha256=digest, aliases=entry["aliases"], view="image",
                                reference=entry["reference"])
                break  # Images use the existing verified image-delivery path.
            elif entry["mode"] == "structured":
                return dict(
                    view="structured_numerical_source",
                    sha256=digest,
                    aliases=entry["aliases"],
                    source_reference=entry["reference"],
                    content=_read(self.root / entry["structured_view"]["path"]),
                    authority=(
                        "Format-aware full scan of every source cell; exact source bytes are "
                        "hash-bound, and the reviewer receives full per-field statistics and "
                        "spatial bins. It does not receive each raw floating-point value."
                    ),
                )
            else:
                ranges = self.progress["sources"].get(digest, {}).get("ranges", [])
                offset = ranges[0][1] if ranges and ranges[0][0] == 0 else 0
                while remaining > 0 and offset < entry["reference"]["bytes"]:
                    page = read_asset(self.root, digest, offset=offset,
                                      max_bytes=min(65536, remaining))
                    if "content" not in page:
                        return page
                    pages.append(page | dict(aliases=entry["aliases"], mandatory_full_read=True))
                    remaining -= page["bytes"]
                    if not page["bytes"]:
                        raise ValueError("Required-reading source did not advance")
                    offset += page["bytes"]
                sources += 1
            if sources >= max_sources or remaining <= 0:
                break
        if not pages and not interpretations:
            return self.status()
        return dict(view="required_material_batch", pages=pages,
                    needs_interpretation=interpretations,
                    authority="Every source requires complete model delivery and its own note")

    def next_page(self, max_bytes=16384):
        for digest, entry in self.entries.items():
            if self.progress["sources"].get(digest, {}).get("note"):
                continue
            if entry["mode"] == "blocked":
                continue
            if self.fully_delivered(digest):
                return dict(sha256=digest, aliases=entry["aliases"], needs_interpretation=True)
            if entry["mode"] == "image":
                return dict(sha256=digest, aliases=entry["aliases"], view="image",
                            reference=entry["reference"])
            if entry["mode"] == "structured":
                return dict(view="structured_numerical_source", sha256=digest,
                            aliases=entry["aliases"], source_reference=entry["reference"],
                            content=_read(self.root / entry["structured_view"]["path"]))
            ranges = self.progress["sources"].get(digest, {}).get("ranges", [])
            offset = ranges[0][1] if ranges and ranges[0][0] == 0 else 0
            return read_asset(self.root, digest, offset=offset, max_bytes=max_bytes) | dict(
                aliases=entry["aliases"], mandatory_full_read=True,
            )
        return self.status()

    def save(self):
        self.progress["updated_at"] = time.time()
        _write(self.path, self.progress)

    def status(self):
        complete = sum(self.fully_delivered(key) and bool(
            self.progress["sources"].get(key, {}).get("note")
        ) for key in self.entries)
        blockers = [dict(sha256=key, aliases=e["aliases"], reason=e["blocker"])
                    for key, e in self.entries.items() if e["mode"] == "blocked"]
        return dict(total=len(self.entries), read_and_interpreted=complete,
                    remaining=len(self.entries) - complete, blockers=blockers[:12],
                    blocked_count=len(blockers), complete=complete == len(self.entries),
                    manifest_sha256=self.identity)

    def require_complete(self):
        status = self.status()
        if not status["complete"]:
            raise ValueError("Read every existing material before a global decision: "
                             + json.dumps(status, ensure_ascii=False))
        from .research_service import sha

        for digest, entry in self.entries.items():
            path = self.root / entry["reference"]["path"]
            if not path.is_file() or path.is_symlink() or sha(path) != digest:
                raise ValueError("Previously read frozen material is missing or changed")
        return status

    def load_context(self, config):
        from .workspace_sessions import load_session

        saved = load_session(self.invocation / "reading-session", config)
        return saved.get("history", []) if saved.get("manifest_sha256") == self.identity else []

    def save_context(self, messages, config):
        from .workspace_sessions import save_session

        save_session(self.invocation / "reading-session", config,
                     manifest_sha256=self.identity, history=messages)

    def compact_interpreted(self, messages):
        """Keep the reviewer's own source notes after complete delivery and interpretation."""
        changed = 0
        for message in messages:
            if message.get("role") != "tool":
                continue
            try:
                result = json.loads(message["content"])
            except (ValueError, TypeError):
                continue
            pages = (result.get("pages", [])
                     if result.get("view") == "required_material_batch" else [result])
            changed_message = 0
            original = message["content"].encode()
            archived = hashlib.sha256(original).hexdigest()
            for page in pages:
                digest = page.get("sha256")
                note = self.progress["sources"].get(digest, {}).get("note")
                if not note or not self.fully_delivered(digest) or "content" not in page:
                    continue
                page.pop("content")
                page["read_and_interpreted"] = True
                page["reviewer_note"] = note
                page["reread_with"] = "read_review_asset using sha256 and the original byte offset"
                page["delivered_message_archive"] = str(
                    self.invocation / "reading-session/delivered-messages" / (archived + ".json")
                )
                changed += 1
                changed_message += 1
            if changed_message:
                archive = (self.invocation / "reading-session/delivered-messages"
                           / (archived + ".json"))
                archive.parent.mkdir(parents=True, exist_ok=True)
                if not archive.exists():
                    archive.write_bytes(original)
                if archive.is_symlink() or archive.read_bytes() != original:
                    raise ValueError("Archived delivered review message changed")
                message["content"] = json.dumps(result, ensure_ascii=False)
        return changed
