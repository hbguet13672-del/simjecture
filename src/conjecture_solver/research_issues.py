"""IBIS-inspired advisory issues; scientific acceptance stays with existing reviews."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Identifier = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,95}$")]
Text = Annotated[str, Field(min_length=1, max_length=2400)]
References = Annotated[list[Identifier], Field(max_length=64)]
IssueStatus = Literal["open", "partial", "provisional", "resolved", "blocked"]


class TasteModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class ScientificIssue(TasteModel):
    issue_id: Identifier
    question: Text
    claim_id: Identifier = "root"
    priority: Literal["P0", "P1", "P2"] = "P0"
    status: IssueStatus = "open"
    related_hypotheses: References = Field(default_factory=list)
    evidence_refs: References = Field(default_factory=list)
    evidence_gap: Text
    resolution_criteria: Annotated[list[Text], Field(min_length=1, max_length=16)]
    dependencies: References = Field(default_factory=list)
    candidate_plans: References = Field(default_factory=list)
    review_refs: References = Field(default_factory=list)

    @model_validator(mode="after")
    def distinct_links(self):
        for field in (
            "related_hypotheses",
            "evidence_refs",
            "dependencies",
            "candidate_plans",
            "review_refs",
        ):
            refs = getattr(self, field)
            if len(set(refs)) != len(refs):
                raise ValueError(f"Duplicate {field}")
        return self


class IssueChange(TasteModel):
    issue: ScientificIssue
    reason: Text


def validate_dependencies(issues):
    """Check the whole graph including resolved/blocked nodes, not just ready issues."""
    visiting, visited = set(), set()

    def visit(identifier):
        if identifier in visiting:
            raise ValueError("Cyclic issue dependencies (including self dependency)")
        if identifier in visited:
            return
        if identifier not in issues:
            raise ValueError(f"Unknown issue dependency: {identifier}")
        visiting.add(identifier)
        for dependency in issues[identifier]["dependencies"]:
            visit(dependency)
        visiting.remove(identifier)
        visited.add(identifier)

    for identifier in issues:
        visit(identifier)


def ready_issues(issues):
    """Unresolved, unblocked P0 first, only after every dependency is resolved."""
    return sorted(
        (
            row
            for row in issues.values()
            if row["status"] not in {"resolved", "blocked"}
            and all(issues[d]["status"] == "resolved" for d in row["dependencies"])
        ),
        key=lambda row: (row["priority"], row["issue_id"]),
    )
