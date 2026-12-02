"""Confined Python-driver policy; the host owns numerical job cancellation."""

import functools
import os
import subprocess


def _managed(function):
    @functools.wraps(function)
    def call(*args, **kwargs):
        kwargs.pop("timeout", None)
        return function(*args, **kwargs)

    return call


if os.environ.get("SIMJECTURE_SIMULATION_POLICY") == "health_review":
    # Do not change Popen.wait/communicate: bounded polling need not kill a child.
    # Only the high-level command helpers own wall-time kill-on-timeout behavior.
    for _name in ("run", "call", "check_call", "check_output"):
        setattr(subprocess, _name, _managed(getattr(subprocess, _name)))
