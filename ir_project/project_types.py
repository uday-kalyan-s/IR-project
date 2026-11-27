from dataclasses import dataclass, field


@dataclass
class RunResult:
    rankings: dict[str, list[list[str]]]
    families: dict[str, str] = field(default_factory=dict)
    candidate_sets: dict[str, list[list[str]]] = field(default_factory=dict)
    subgroups: dict[str, list[bool]] = field(default_factory=dict)
