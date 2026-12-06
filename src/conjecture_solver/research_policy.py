"""Execution policy for new studies; saved studies retain their launch contract."""

from __future__ import annotations


def science_first(service):
    """Missing fields identify studies launched before the streamlined workflow."""
    return service.manifest.get("workflow_policy", "reviewed") == "science_first"
