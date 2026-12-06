"""Verify the retained X-pinch receipts and report files without running a solver."""

from __future__ import annotations

import hashlib
import json
import runpy
from pathlib import Path


def verify():
    root = Path(__file__).resolve().parent
    verifier = runpy.run_path(str(root.parents[1] / "scripts/verify_research_audit.py"))
    result = verifier["verify"](root / "record")
    report = root / "report"
    files = json.loads((report / "manifest.json").read_text())["files"]
    for name, expected in files.items():
        path = (report / name).resolve()
        if not path.is_relative_to(report.resolve()) or path.is_symlink():
            raise ValueError(f"Invalid report path: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Report file changed: {name}")
    if result["experiments"] != {"succeeded": 55, "failed": 6}:
        raise ValueError("The example must retain all 61 original experiment receipts")
    return result | {"verified_report_files": len(files), "original_question": "unresolved"}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, ensure_ascii=False))
