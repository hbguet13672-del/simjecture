"""Complete immutable review files with bounded, read-only views."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid
from contextlib import suppress
from pathlib import Path

INLINE_SOURCE_BYTES = 32 * 1024
INLINE_PACKET_BYTES = 128 * 1024


def decode_page(block, max_bytes):
    """Finish a UTF-8 codepoint at the page edge (at most three extra bytes)."""
    end = min(len(block), max_bytes)
    while True:
        try:
            return block[:end].decode("utf-8"), end
        except UnicodeDecodeError as error:
            if error.reason == "unexpected end of data" and end < len(block):
                end += 1
                continue
            return block[:end].decode("utf-8", errors="replace"), end


def object_directory(root):
    root = Path(root).resolve()
    directory = root / "review_objects"
    if directory.is_symlink():
        raise ValueError("Review objects must be real contained files")
    directory.mkdir(exist_ok=True)
    return directory


def freeze_file(root, source, *, expected_sha256=None):
    from .research_service import sha

    source = Path(source)
    if expected_sha256 is not None and not re.fullmatch(r"[a-f0-9]{64}", expected_sha256):
        raise ValueError("Invalid frozen source binding")
    digest = expected_sha256 or sha(source)
    directory = object_directory(root)
    target = directory / digest
    if target.exists():
        if expected_sha256 and sha(source) != digest:
            raise ValueError("Review source changed from its frozen binding")
        if target.is_symlink() or sha(target) != digest:
            raise ValueError("Immutable review object changed")
    else:
        temporary = directory / ("." + uuid.uuid4().hex)
        try:
            shutil.copyfile(source, temporary)
            if sha(temporary) != digest:
                raise ValueError("Review source changed from its frozen binding")
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return dict(
        path=f"review_objects/{digest}", sha256=digest, bytes=target.stat().st_size, read_only=True
    )


def freeze_json(root, value):
    data = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    digest = hashlib.sha256(data).hexdigest()
    directory = object_directory(root)
    path = directory / digest
    if not path.exists():
        temporary = directory / ("." + uuid.uuid4().hex)
        temporary.write_bytes(data)
        os.replace(temporary, path)
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Immutable review object changed")
    return dict(path=f"review_objects/{digest}", sha256=digest, bytes=len(data), read_only=True)


def source_views(root, workspace, bindings):
    """Retain every bound dependency, with short UTF-8 inputs available inline."""
    sources, references = {}, {}
    for name in bindings:
        path = Path(workspace) / name
        reference = freeze_file(root, path, expected_sha256=bindings[name])
        references[name] = reference
        if reference["bytes"] <= INLINE_SOURCE_BYTES:
            data = path.read_bytes()
            if not data.startswith((b"%PDF-", b"PK\x03\x04")) and b"\x00" not in data:
                with suppress(UnicodeDecodeError):
                    sources[name] = data.decode("utf-8")
        reference["included_inline"] = name in sources
    return sources, references



def instrument_source_views(service, binding):
    """Freeze bounded text dependencies already covered by a local instrument identity."""
    capability = binding.get("capability")
    if not capability:
        return None
    if capability in (service.execution_pool() or {}).get("capabilities", {}):
        return dict(capability=capability, available=False,
                    reason="Remote runtime dependencies require explicit worker retrieval")
    from .mvp_skills import MVPCapabilityRegistry

    installation = MVPCapabilityRegistry.discover(
        service.manifest["capabilities"], names=(capability,)
    ).get(capability)
    if installation.contract_hash != binding["runtime_sha256"]:
        raise ValueError("Instrument dependency identity changed before review")
    sources, references, omitted = {}, {}, {}
    for path in dict.fromkeys([installation.executable, *installation.identity_files]):
        name = path.relative_to(installation.runtime_root).as_posix()
        reference = freeze_file(service.root, path)
        reference["included_inline"] = False
        references[name] = reference
        if reference["bytes"] <= INLINE_SOURCE_BYTES:
            from .scientific_data import decode_text

            try:
                sources[name] = decode_text(path.read_bytes())[0]
                reference["included_inline"] = True
            except ValueError:
                pass
    installation.assert_runtime_identity()
    return dict(capability=capability, runtime_sha256=binding["runtime_sha256"],
                sources=sources, source_references=references, omitted=omitted,
                authority="Hash-bound runtime dependencies; inspect relevant files on demand")


def report_references(service, body, records, source_report):
    """Index receipt-bound material and local, explicitly cited report sources."""
    refs = {}
    unavailable = {}

    def include(name, path, expected=None):
        try:
            if path.is_symlink() or not path.resolve().is_relative_to(service.root):
                raise ValueError("Source lies outside its recorded location")
            reference = freeze_file(service.root, path, expected_sha256=expected)
            refs[name] = reference
            return reference
        except (OSError, ValueError) as exc:
            reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            unavailable[name] = dict(sha256=expected, reason=reason)
            return None

    include(source_report, service.root / source_report, hashlib.sha256(body).hexdigest())
    for kind, terms in records.items():
        if kind not in {"experiments", "methods", "reviews", "commitments"}:
            continue
        for identifier, digest in terms:
            receipt = service.root / kind / (identifier + ".json")
            reference = include(str(receipt.relative_to(service.root)), receipt, digest)
            if kind != "experiments" or reference is None:
                continue
            row = json.loads((service.root / reference["path"]).read_bytes())
            workspace = receipt.parent / identifier / "workspace"
            fields = dict((row.get("binding") or {}).get("inputs", {}))
            for output in row.get("outputs", []):
                info = (row.get("artifacts") or {}).get(output)
                if info and info.get("sha256"):
                    fields[output] = info["sha256"]
                else:
                    key = str((workspace / output).relative_to(service.root))
                    unavailable[key] = dict(sha256=None, reason="No output recorded in receipt")
            for name, expected in fields.items():
                path = workspace / name
                if path.resolve().is_relative_to(workspace.resolve()):
                    include(str(path.relative_to(service.root)), path, expected)

    # Support Markdown links, inline filenames with spaces, and plain relative
    # filenames in prose. Resolve against the public research workspace only.
    text = body.decode()
    cited = set()
    cited.update(re.findall(r"`([^`\n]+)`", text))
    cited.update(re.findall(r"\]\(<?([^)>\n]+)>?\)", text))
    cited.update(re.findall(r"(?<![\w/.-])(?:[\w-]+/)*[\w-]+(?:\.[\w-]+)+", text))
    for name in sorted(cited):
        name = name.removeprefix("research/")
        rel = Path(name)
        if (
            not rel.suffix
            or rel.is_absolute()
            or len(name) > 512
            or any(part.startswith(".") for part in rel.parts)
        ):
            continue
        path = service.work / rel
        try:
            is_source = path.is_file() and path.resolve().is_relative_to(service.work)
        except (OSError, ValueError):
            continue
        if is_source:
            key = str(path.relative_to(service.root))
            if key not in refs and key not in unavailable:
                include(key, path)
    return dict(available=refs, unavailable=unavailable)


def packet_view(root, packet):
    """Bound model input, never the authoritative packet or acceptance hash."""
    if len(json.dumps(packet).encode()) <= INLINE_PACKET_BYTES:
        return packet
    reference = freeze_json(root, packet)
    view = dict(
        packet_reference=reference,
        authority="Indexed view only. The complete packet and its hash remain authoritative.",
        retrieval=(
            "Read the reference with read_review_asset(sha256, json_path, offset, "
            "max_bytes), or use read-only native file tools on its study-relative path. "
            "Each field below has a JSON path into the complete packet. Do not infer "
            "missing evidence from an excerpt; retrieve relevant fields before deciding."
        ),
        fields={},
    )
    for key, value in packet.items():
        encoded = json.dumps(value).encode()
        if key in {"target_claim", "workflow_policy"} or (
            len(encoded) <= 4096 and len(json.dumps(view).encode()) + len(encoded) < 24000
        ):
            view[key] = value
        else:
            view["fields"][key] = dict(
                json_path=key,
                bytes=len(encoded),
                items=len(value) if isinstance(value, (list, dict)) else None,
            )
    return view


def shorten_review_pages(messages):
    """Retain asset identities and expose exact continuation offsets after an overflow."""
    shortened = 0
    for message in messages:
        if message["role"] != "tool":
            continue
        result = json.loads(message["content"])
        pages = result["pages"] if result.get("view") == "required_material_batch" else [result]
        for page in pages:
            if "content" not in page or "sha256" not in page:
                continue
            raw = page["content"].encode()
            if len(raw) <= 2048:
                continue
            text = raw[:2048].decode("utf-8", errors="ignore")
            retained = len(text.encode())
            page.update(content=text, bytes=retained, next_offset=page["offset"] + retained)
            shortened += 1
        message["content"] = json.dumps(result, ensure_ascii=False)
    return shortened


def read_asset(root, digest, *, json_path=None, offset=0, max_bytes=16384,
               format=None, encoding=None, dtype=None, shape=None, page=0, member=None):
    from .research_service import sha
    from .scientific_data import data_page

    if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("Choose a recorded review object SHA256")
    if (
        type(offset) is not int
        or offset < 0
        or type(max_bytes) is not int
        or not 1 <= max_bytes <= 65536
    ):
        raise ValueError("Use a nonnegative byte offset and a page of 1..65536 bytes")
    path = object_directory(root) / digest
    if path.is_symlink() or not path.is_file() or sha(path) != digest:
        raise ValueError("Review object missing or changed")
    with path.open("rb") as stream:
        header = stream.read(256)
    if format == "pdf_image":
        import io

        import pypdfium2

        with pypdfium2.PdfDocument(path) as document:
            pdf_page = document[page]
            try:
                bitmap = pdf_page.render(scale=1.5)
                try:
                    buffer = io.BytesIO()
                    bitmap.to_pil().save(buffer, format="PNG")
                finally:
                    bitmap.close()
            finally:
                pdf_page.close()
        data = buffer.getvalue()
        rendered = hashlib.sha256(data).hexdigest()
        target = object_directory(root) / rendered
        if target.is_symlink() or target.exists() and sha(target) != rendered:
            raise ValueError("Frozen rendered image changed")
        if not target.exists():
            temporary = target.parent / ("." + uuid.uuid4().hex)
            temporary.write_bytes(data)
            os.replace(temporary, target)
        return dict(sha256=digest, view="image", page=page,
                    image_reference=dict(path=f"review_objects/{rendered}", sha256=rendered),
                    authority="Rendered PDF page; source bytes verified; no full-read assertion")
    image = header.startswith((b"\x89PNG\r\n", b"\xff\xd8\xff", b"GIF8", b"II*\x00", b"MM\x00*"))
    if (image and not format) or format == "image" or header[8:12] == b"WEBP":
        return dict(sha256=digest, path=f"review_objects/{digest}", view="image",
                    next_offset=None, authority="Hash-verified original image; inspect visually")
    binary = header.startswith((b"%PDF-", b"PK\x03\x04", b"\x93NUMPY", b"\x1f\x8b"))
    binary = binary or b"\x00" in header
    if json_path is not None or format or encoding or binary or member:
        try:
            return dict(data_page(path, json_path or "", offset=offset, max_bytes=max_bytes,
                                  format=format, encoding=encoding, dtype=dtype, shape=shape,
                                  member=member),
                        sha256=digest, json_path=json_path, path=f"review_objects/{digest}",
                        authority="Hash-verified excerpt; sufficiency needs scientific review")
        except (ValueError, UnicodeError, ImportError, OSError) as error:
            if not binary or json_path is not None or format or encoding or member:
                raise
            return dict(sha256=digest, path=f"review_objects/{digest}", view="binary",
                        total_bytes=path.stat().st_size, next_offset=None, reason=str(error),
                        header_hex=header[:64].hex(),
                        authority="Choose format/encoding or raw dtype/shape for these bytes")
    # UTF-8 source pages retain their original byte offsets, including in full-read mode.
    total = path.stat().st_size
    with path.open("rb") as stream:
        stream.seek(offset)
        block = stream.read(max_bytes + 3)
    try:
        block.decode("utf-8")
    except UnicodeDecodeError as error:
        if error.reason != "unexpected end of data":
            return dict(data_page(path, "", offset=offset, max_bytes=max_bytes, format="text"),
                        sha256=digest, path=f"review_objects/{digest}")
    content, consumed = decode_page(block, max_bytes)
    end = offset + consumed
    return dict(
        sha256=digest,
        json_path=json_path,
        offset=offset,
        bytes=consumed,
        total_bytes=total,
        next_offset=end if end < total else None,
        content=content,
        authority="Hash-verified excerpt; scientific sufficiency requires review",
    )
