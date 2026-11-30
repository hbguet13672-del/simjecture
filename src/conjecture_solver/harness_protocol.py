"""Versioned Lab/CLI envelopes and operator-selected modules for scientific decisions."""

from __future__ import annotations

from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

Module = Literal[
    "novelty",
    "repair",
    "oed",
    "progress",
    "stagnation",
    "strategy",
    "context",
    "isolation",
    "visibility",
    "experience",
    "value_feedback",
    "reactivation",
    "evaluation",
]
Mode = Literal["off", "shadow", "active"]
MODULES = get_args(Module)
IDEAS = frozenset({"novelty", "repair", "oed"})
COGNITION = frozenset({"progress", "stagnation", "strategy", "context", "isolation", "visibility"})
MEMORY = frozenset(MODULES) - IDEAS - COGNITION


class ExtensionCommand(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    version: Literal[1] = 1
    module: Module
    action: str = Field(min_length=1, max_length=96)
    inputs: dict[str, Any] = Field(default_factory=dict)


class RecordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal["problem", "hypothesis", "candidate", "receipt", "progress", "experience", "observation", "knowledge", "decision"]
    id: str = Field(min_length=1, max_length=240)
    search_id: str | None = None


def implementation(module):
    if module in IDEAS:
        from .harness_ideas import ideas_command, ideas_schema

        return "ideas", ideas_command, ideas_schema
    if module in COGNITION:
        from .harness_progress import cognition_command, cognition_schema

        return "cognition", cognition_command, cognition_schema
    if module in MEMORY:
        from .harness_memory import memory_command, memory_schema

        return "memory", memory_command, memory_schema
    raise ValueError(f"Unknown scientific module: {module}")


def enabled(service, lane):
    modes = service.taste_config().extensions
    return [module for module in MODULES if modes.get(module) == lane]


def catalog(service, lane, module=None):
    from .research_taste import MODELS

    modules = enabled(service, lane)
    if module is not None and module not in modules:
        raise ValueError(f"Module unavailable in {lane}: {module}")
    return {
        "version": 1,
        "mode": lane,
        "modules": modules,
        "envelope": ExtensionCommand.model_json_schema(),
        "record_query": RecordRequest.model_json_schema(),
        "record_operation": "extension_record",
        "operation": "extension",
        "schema": implementation(module)[2](module) if module else None,
        "legacy_records": {name: model.__name__ for name, model in MODELS.items()},
        "identity": (
            "Existing issue_id, mechanism_id, search_id, experiment and review IDs refer to "
            "study records. Extension revisions are scoped to study, mode and module family."
        ),
    }
