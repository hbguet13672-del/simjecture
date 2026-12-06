"""A small, deterministic path grammar for JSON evidence (never eval/JSONPath code)."""

from __future__ import annotations

import json
import re
from typing import Any

EVIDENCE_PATH_PATTERN = r"^[\s\S]*$"


def evidence_path_parts(path: str) -> tuple[str, ...]:
    if not isinstance(path, str):
        raise ValueError("A field selector must be a string")
    if path in {"", "$"}:
        return ()
    if path.startswith("/"):
        return tuple(p.replace("~1", "/").replace("~0", "~") for p in path[1:].split("/"))
    path = path.removeprefix("$").removeprefix(".")
    parts = []
    decoder = json.JSONDecoder()
    while path:
        if path.startswith("["):
            rest = path[1:].lstrip()
            if rest.startswith('"'):
                key, end = decoder.raw_decode(rest)
                rest = rest[end:].lstrip()
                if not rest.startswith("]"):
                    raise ValueError('Close literal keys with ]; e.g. ["a.b"]')
                path = rest[1:]
            else:
                match = re.match(r"([0-9]+)\]", rest)
                if match is None:
                    raise ValueError('Use a literal key ["key"] or nonnegative array index')
                key, path = match[1], rest[match.end() :]
            parts.append(key)
        else:
            end = next((i for i, ch in enumerate(path) if ch in ".["), len(path))
            if end == 0:
                raise ValueError("Empty path component; use a quoted literal key")
            parts.append(path[:end])
            path = path[end:]
        if path.startswith("."):
            path = path[1:]
            if not path:
                raise ValueError("Missing key after dot")
        elif path and not path.startswith("["):
            raise ValueError("Separate keys with dots or brackets")
    return tuple(parts)


def evidence_value(document: Any, path: str) -> Any:
    current = document
    for key in evidence_path_parts(path):
        duplicates = getattr(current, "duplicates", {})
        if key in duplicates:
            raise ValueError(
                f"Ambiguous duplicate key {key!r}: {duplicates[key]!r}; "
                "read the parent to inspect all occurrences"
            )
        if hasattr(current, "keys") and key in current:
            current = current[key]
        elif not isinstance(current, (str, bytes, dict)) and re.fullmatch(r"[0-9]+", key):
            try:
                current = current[int(key)]
            except (IndexError, TypeError) as error:
                raise KeyError(path) from error
        else:
            raise KeyError(path)
    return current
