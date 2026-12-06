"""Require the unmodified official examples plus the group's single X-pinch case."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(root=ROOT):
    policy = json.loads((root / "packaging/example-scope.json").read_text())
    names = subprocess.check_output(["git", "ls-files", "-z", "--", "demos"], cwd=root)
    actual = {Path(name).parts[1] for name in names.decode().split("\0")
              if name and len(Path(name).parts) > 2}
    expected = set(policy["official"]) | set(policy["group"])
    if actual != expected:
        raise ValueError(f"Example scope differs: extra={sorted(actual - expected)}, "
                         f"missing={sorted(expected - actual)}")
    for name, identity in policy["official"].items():
        current = subprocess.check_output(
            ["git", "rev-parse", f"HEAD:demos/{name}"], cwd=root
        ).decode().strip()
        if current != identity:
            raise ValueError(
                f"The official example differs from its recorded upstream bytes: {name}"
            )
    return {"official_directories": len(policy["official"]),
            "official_bytes_unchanged": True, "group_directories": policy["group"],
            "total_example_directories": len(actual)}


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
