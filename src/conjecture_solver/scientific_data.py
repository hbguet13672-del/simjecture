"""Content-aware scientific reading; decoding never adjudicates scientific truth.

Page sizes bound delivery, not which files may become evidence.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import tempfile
import zipfile
from contextlib import ExitStack, contextmanager, suppress
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from .evidence_paths import evidence_value

_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0e-\x1f]")


class DataObject(dict):
    """Retain duplicate JSON/table keys rather than silently selecting a value."""

    def __init__(self, pairs):
        super().__init__()
        self.duplicates = {}
        for key, value in pairs:
            if key in self:
                self.duplicates.setdefault(key, [self[key]]).append(value)
            else:
                self[key] = value


def recorded_data_bindings(workspace, receipt):
    """The actual files retained with a receipt, including HDF5 dependencies."""
    expected = dict(receipt.get("binding", {}).get("inputs", {}))
    expected.update({name: meta["sha256"] for name, meta in receipt.get("artifacts", {}).items()})
    return tuple(sorted((str(Path(workspace) / name), digest) for name, digest in expected.items()))


class _Hdf5Bindings:
    def __init__(self, path, bindings, document, stack):
        self.root = Path(path).resolve()
        self.expected = dict(bindings or ())
        self.checked = set()
        self.datasets = set()
        self.documents = {self.root: document}
        self.stack = stack

    def require(self, filename):
        path = Path(filename).resolve()
        if path == self.root or path in self.checked:
            return
        digest = self.expected.get(str(path))
        if digest is None:
            raise ValueError(
                f"HDF5 dependency is not bound to this retained object: {path}. "
                "Read the separately retained dependency or a self-contained snapshot."
            )
        with path.open("rb") as stream:
            observed = hashlib.file_digest(stream, "sha256").hexdigest()
        if observed != digest:
            raise ValueError(f"Recorded HDF5 dependency changed: {path}")
        self.checked.add(path)

    def document(self, path):
        import h5py

        path = Path(path).resolve()
        self.require(path)
        if path not in self.documents:
            self.documents[path] = self.stack.enter_context(h5py.File(path, "r"))
        return self.documents[path]

    @staticmethod
    def dataset_path(value, filename, *, virtual=False):
        path = Path(filename)
        if path.is_absolute():
            return path
        parent = Path(value.file.filename).resolve().parent
        access = value.id.get_access_plist()
        prefix = os.environ.get("HDF5_VDS_PREFIX" if virtual else "HDF5_EXTFILE_PREFIX")
        if prefix is None:
            prefix = os.fsdecode(
                access.get_virtual_prefix() if virtual else access.get_efile_prefix()
            )
        if prefix:
            return Path(prefix.replace("${ORIGIN}", str(parent))) / path
        # HDF5 resolves raw external storage against cwd, while a VDS source
        # defaults to the directory containing the virtual dataset's file.
        return (parent if virtual else Path.cwd()) / path

    def object(self, group, key, seen=frozenset()):
        import h5py

        identity = (str(Path(group.file.filename).resolve()), group.name, key)
        if identity in seen:
            raise ValueError("Cyclic HDF5 link; select a concrete dataset")
        seen = seen | {identity}
        parts = [part for part in key.split("/") if part and part != "."]
        if key.startswith("/"):
            group = group.file
        for index, part in enumerate(parts):
            link = group.get(part, getlink=True)
            rest = "/".join(parts[index + 1:])
            if isinstance(link, (h5py.ExternalLink, h5py.SoftLink)):
                target = link.path + ("/" + rest if rest else "")
                if isinstance(link, h5py.ExternalLink):
                    path = Path(group.file.filename).parent / link.filename
                    return self.object(self.document(path), target, seen)
                return self.object(group, target, seen)
            group = group[part]
        return self.wrap(group)

    def wrap(self, value):
        import h5py

        self.require(value.file.filename)
        if isinstance(value, h5py.Group):
            return _Hdf5Group(value, self)
        identity = (str(Path(value.file.filename).resolve()), h5py.h5o.get_info(value.id).addr)
        if identity in self.datasets:
            return value
        self.datasets.add(identity)
        for filename, *_ in value.external or ():
            self.require(self.dataset_path(value, filename))
        if value.is_virtual:
            for source in value.virtual_sources():
                path = value.file.filename if source.file_name == "." else self.dataset_path(
                    value, source.file_name, virtual=True
                )
                document = self.document(path)
                # A bound source with a missing dataset supplies the HDF5 fill value.
                with suppress(KeyError):
                    self.object(document, source.dset_name)
        return value

    def recheck(self):
        paths = tuple(self.checked)
        self.checked.clear()
        for path in paths:
            self.require(path)


class _Hdf5Group:
    """Check only dependencies actually selected, leaving unrelated data readable."""
    def __init__(self, group, bindings):
        self.group, self.bindings = group, bindings

    def keys(self):
        return self.group.keys()

    def __iter__(self):
        return iter(self.group)

    def __contains__(self, key):
        return key in self.group

    def __getitem__(self, key):
        return self.bindings.object(self.group, key)


def decode_text(raw, encoding=None):
    """Return the decoding used; never silently drop original bytes."""
    if encoding:
        return raw.decode(encoding), encoding
    codecs = ["utf-8-sig", "gb18030"]
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        codecs.insert(0, "utf-16")
    elif b"\x00" in raw[:256]:
        raise ValueError("Binary or unspecified UTF-16 input; choose encoding or data reader")
    for codec in codecs:
        try:
            text = raw.decode(codec)
            if _CONTROL_CHARACTERS.search(text):
                continue
            return text, codec
        except UnicodeError:
            continue
    raise ValueError("Encoding undetermined; supply encoding; original bytes remain available")


def safe_value(value):
    """JSON-compatible representation, retaining ambiguity and nonfinite values."""
    if isinstance(value, DataObject):
        return {
            key: (
                {"duplicate_key_values": [safe_value(v) for v in value.duplicates[key]]}
                if key in value.duplicates
                else safe_value(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, dict) or hasattr(value, "keys"):
        return {str(key): safe_value(value[key]) for key in value}
    if hasattr(value, "tolist"):
        return safe_value(value.tolist())
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return safe_value(value[()])
    if isinstance(value, (list, tuple)):
        return [safe_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite": str(value)}
    if isinstance(value, complex):
        return {"real": safe_value(value.real), "imag": safe_value(value.imag)}
    if isinstance(value, bytes):
        return {"bytes_hex": value.hex()}
    return value


def _table(text, format):
    def scalar(s):
        try:
            return json.loads(s)
        except ValueError:
            try:
                return float(s)
            except ValueError:
                return s

    lines = text.splitlines()
    if format == "tsv":
        rows = list(csv.reader(lines, delimiter="\t"))
    elif format == "whitespace":
        rows = [line.split() for line in lines if line.strip()]
    else:
        try:
            dialect = csv.Sniffer().sniff(text[:16384], delimiters=",\t;|")
            rows = list(csv.reader(lines, dialect))
        except csv.Error:
            if format == "csv":
                rows = list(csv.reader(lines))
            else:
                return None
    rows = [row for row in rows if row]
    if not rows or len(rows[0]) < 2 or any(len(row) != len(rows[0]) for row in rows):
        return None
    header = any(isinstance(scalar(x), str) for x in rows[0])
    names = rows[0] if header else [f"column_{i}" for i in range(len(rows[0]))]
    data = [[scalar(x) for x in row] for row in (rows[1:] if header else rows)]
    return DataObject(
        [
            ("columns", names),
            ("rows", data),
            *[(key, [row[i] for row in data]) for i, key in enumerate(names)],
        ]
    )


@contextmanager
def open_data(path, *, format=None, encoding=None, dtype=None, shape=None, member=None,
              dependency_bindings=()):
    """Open readonly representations; explicit format/encoding resolves ambiguity."""
    with path.open("rb") as stream:
        header = stream.read(256)
    info = dict(format=format or "auto", interpretation="Unreviewed decoded data")
    if member or header.startswith(b"\x1f\x8b"):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "material"
            if member:
                with (
                    zipfile.ZipFile(path) as archive,
                    archive.open(member) as source,
                    target.open("wb") as stream,
                ):
                    shutil.copyfileobj(source, stream)
                info.update(compression="zip", member=member)
            else:
                with gzip.open(path, "rb") as source, target.open("wb") as stream:
                    shutil.copyfileobj(source, stream)
                info["compression"] = "gzip"
            with open_data(target, format=format, encoding=encoding, dtype=dtype, shape=shape,
                           dependency_bindings=dependency_bindings) as (
                document,
                decoded,
            ):
                yield document, decoded | info | {"format": decoded["format"]}
        return
    if format == "raw" or header.startswith(b"\x93NUMPY"):
        import numpy as np

        if format == "raw":
            if not dtype:
                raise ValueError("Raw arrays require explicit dtype and optional shape")
            if np.dtype(dtype).hasobject:
                raise ValueError("Raw object pointers cannot be interpreted as scientific values")
            document = np.memmap(path, dtype=dtype, mode="r", shape=tuple(shape) if shape else None)
        else:
            document = np.load(path, mmap_mode="r", allow_pickle=False)
        info.update(
            format="raw" if format == "raw" else "npy",
            dtype=str(document.dtype),
            shape=list(document.shape),
        )
        try:
            yield document, info
        finally:
            if getattr(document, "_mmap", None) is not None:
                document._mmap.close()
        return
    if header.startswith(b"PK\x03\x04"):
        with zipfile.ZipFile(path) as archive:
            npz = bool(archive.namelist()) and all(n.endswith(".npy") for n in archive.namelist())
            if not npz:
                yield (
                    dict(
                        members=[
                            dict(name=n.filename, bytes=n.file_size) for n in archive.infolist()
                        ]
                    ),
                    info | {"format": "zip_index"},
                )
                return
        import numpy as np

        with np.load(path, allow_pickle=False) as document:
            yield document, info | {"format": "npz"}
        return
    if header.startswith(b"\x89HDF\r\n\x1a\n") or format in {"hdf5", "h5"}:
        import h5py

        with h5py.File(path, "r") as document, ExitStack() as stack:
            bindings = _Hdf5Bindings(path, dependency_bindings, document, stack)
            yield bindings.wrap(document), info | {"format": "hdf5"}
            bindings.recheck()
        return
    if header.startswith(b"SQLite format 3"):
        connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        try:
            tables = [
                r[0]
                for r in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
                )
            ]
            document = {}
            for table in tables:
                cursor = connection.execute('SELECT * FROM "' + table.replace('"', '""') + '"')
                names = [c[0] for c in cursor.description]
                document[table] = [DataObject(zip(names, row, strict=True)) for row in cursor]
            yield document, info | {"format": "sqlite"}
        finally:
            connection.close()
        return
    if header.startswith(b"%PDF-"):
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError

        try:
            pages = [p.extract_text() or "" for p in PdfReader(path).pages]
        except PdfReadError as error:
            raise ValueError(f"Cannot decode PDF data: {error}") from error
        yield dict(pages=pages, text="\n\n".join(pages)), info | {"format": "pdf_text"}
        return
    if (
        format == "image"
        or header[8:12] == b"WEBP"
        or header.startswith((b"\x89PNG\r\n", b"\xff\xd8\xff", b"GIF8", b"II*\x00", b"MM\x00*"))
    ):
        from PIL import Image

        with Image.open(path) as picture:
            yield (
                dict(width=picture.width, height=picture.height, mode=picture.mode),
                (info | {"format": "image", "requires_visual_inspection": True}),
            )
        return
    text, codec = decode_text(path.read_bytes(), encoding)
    info["encoding"] = codec
    if format != "text":
        try:
            document = json.loads(text, object_pairs_hook=DataObject)
        except ValueError:
            if format == "json":
                raise
        else:
            yield document, info | {"format": "json"}
            return
        lines = [line for line in text.splitlines() if line.strip()]
        if format == "jsonl" or (
            len(lines) > 1 and all(line.lstrip().startswith(("{", "[")) for line in lines)
        ):
            try:
                document = [json.loads(line, object_pairs_hook=DataObject) for line in lines]
            except ValueError:
                if format == "jsonl":
                    raise
            else:
                yield document, info | {"format": "jsonl"}
                return
        if format in {"yaml", "yml"}:
            import yaml

            class ScientificLoader(yaml.SafeLoader):
                pass

            ScientificLoader.add_constructor(
                yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
                lambda loader, node: DataObject(loader.construct_pairs(node, deep=True)),
            )
            yield yaml.load(text, Loader=ScientificLoader), info | {"format": "yaml"}
            return
        table = _table(text, format)
        if table is not None:
            yield table, info | {"format": "table"}
            return
    yield text, info | {"format": "text"}


def selected_data(path, selector="", **options):
    with open_data(path, **options) as (document, info):
        value = safe_value(evidence_value(document, selector))
    return value, info


def _json_chunks(value):
    """Serialize array selections a row at a time, including memory-mapped datasets."""
    if hasattr(value, "keys"):
        yield "{"
        for index, key in enumerate(value):
            if index:
                yield ", "
            yield json.dumps(str(key), ensure_ascii=False) + ": "
            item = value[key]
            if key in getattr(value, "duplicates", {}):
                item = dict(duplicate_key_values=value.duplicates[key])
            yield from _json_chunks(item)
        yield "}"
    elif isinstance(value, (list, tuple)) or hasattr(value, "shape") and value.shape:
        yield "["
        for index, item in enumerate(value):
            if index:
                yield ", "
            yield from _json_chunks(item)
        yield "]"
    else:
        yield json.dumps(safe_value(value), ensure_ascii=False, allow_nan=False)


def selection_preview(path, selector="", *, inline_bytes=16384, **options):
    """Inline small selections; large selections keep a continuation reference."""
    path = Path(path).resolve()
    with path.open("rb") as stream:
        header = stream.read(8)
    if header.startswith((b"\x89HDF\r\n\x1a\n", b"\x1f\x8b", b"PK\x03\x04")):
        # A parent file's timestamps do not bind external dataset dependencies.
        return _selection_preview(path, selector, inline_bytes=inline_bytes, **options)
    stat = path.stat()
    version = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if options.get("shape") is not None:
        options["shape"] = tuple(options["shape"])
    key = tuple(sorted(options.items()))
    if inline_bytes > 65536:
        return _selection_preview(path, selector, inline_bytes=inline_bytes, **options)
    try:
        hash(key)
    except TypeError:
        return _selection_preview(path, selector, inline_bytes=inline_bytes, **options)
    # Values are bounded by inline_bytes; never retain open datasets or mmap handles.
    return deepcopy(_cached_selection_preview(path, version, selector, inline_bytes, key))


@lru_cache(maxsize=256)
def _cached_selection_preview(path, version, selector, inline_bytes, options):
    return _selection_preview(path, selector, inline_bytes=inline_bytes, **dict(options))


def _selection_preview(path, selector, *, inline_bytes, **options):
    parts, size = [], 0
    with open_data(path, **options) as (document, info):
        for chunk in _json_chunks(evidence_value(document, selector)):
            size += len(chunk.encode())
            if size > inline_bytes:
                return None, info, size
            parts.append(chunk)
    return json.loads("".join(parts)), info, None


def data_page(path, selector="", *, offset=0, max_bytes=16384, **options):
    if type(offset) is not int or offset < 0 or type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("Use a nonnegative offset and positive page size")
    block, total = bytearray(), 0
    complete = True
    with open_data(path, **options) as (document, info):
        for chunk in _json_chunks(evidence_value(document, selector)):
            encoded = chunk.encode()
            end = total + len(encoded)
            if total < offset + max_bytes + 3 and end > offset:
                block.extend(encoded[max(0, offset - total) : offset + max_bytes + 3 - total])
            total = end
            if total >= offset + max_bytes + 3:
                complete = False
                break
    from .review_assets import decode_page

    content, consumed = decode_page(bytes(block), max_bytes)
    return dict(
        content=content,
        offset=offset,
        bytes=consumed,
        total_bytes=total if complete else None,
        next_offset=offset + consumed if not complete or offset + consumed < total else None,
        selector=selector,
        decoding=info,
        view="decoded_data",
    )
