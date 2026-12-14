"""Combine strategy votes. The AI sees these votes; without AI the ensemble decides alone."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..models import Bars, Decision, Signal
from .base import REGISTRY


@dataclass
class EnsembleMember:
    name: str
    params: dict[str, Any] = field(default_factory=dict)
    weight: float = 1.0

    @property
    def key(self) -> str:
        if not self.params:
            return self.name
        return self.name + "(" + ",".join(f"{k}={v}" for k, v in sorted(self.params.items())) + ")"


class Ensemble:
    def __init__(self, members: list[EnsembleMember], min_agreement: float = 0.6, min_voters: int = 2):
        for m in members:
            if m.name not in REGISTRY:
                raise KeyError(f"unknown strategy {m.name!r}; known: {', '.join(sorted(REGISTRY))}")
        self.members = members
        self.min_agreement = min_agreement
        self.min_voters = min_voters

    @classmethod
    def default(cls, names: list[str] | None = None, min_agreement: float = 0.6, include_baselines: bool = False) -> Ensemble:
        names = names or [n for n, s in REGISTRY.items() if include_baselines or s.family != "baseline"]
        return cls([EnsembleMember(n) for n in names], min_agreement)

    @classmethod
    def from_file(cls, path: str | Path, min_agreement: float = 0.6) -> Ensemble:
        data = json.loads(Path(path).read_text())
        members = [EnsembleMember(m["name"], m.get("params", {}), float(m.get("weight", 1.0))) for m in data["members"]]
        return cls(members, data.get("min_agreement", min_agreement), data.get("min_voters", 2))

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_agreement": self.min_agreement,
            "min_voters": self.min_voters,
            "members": [{"name": m.name, "params": m.params, "weight": m.weight} for m in self.members],
        }

    def votes(self, b: Bars) -> dict[str, int]:
        return {m.key: REGISTRY[m.name].vote(b, **m.params) for m in self.members}

    def vote_matrix(self, b: Bars) -> np.ndarray:
        return np.vstack([REGISTRY[m.name].series(b, **m.params) for m in self.members]) if self.members else np.zeros((0, len(b)))

    def combine(self, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per bar: direction (-1/0/1) and agreement (0..1) from a member x bar vote matrix."""
        w = np.array([m.weight for m in self.members], dtype=float)[:, None]
        pos = ((matrix > 0) * w).sum(axis=0)
        neg = ((matrix < 0) * w).sum(axis=0)
        voters = (matrix != 0).sum(axis=0)
        tot = pos + neg
        with np.errstate(divide="ignore", invalid="ignore"):
            agree = np.where(tot > 0, np.maximum(pos, neg) / tot, 0.0)
        d = np.where(pos > neg, 1, np.where(neg > pos, -1, 0))
        ok = (voters >= self.min_voters) & (agree >= self.min_agreement)
        return np.where(ok, d, 0).astype(np.int8), agree

    def series(self, b: Bars) -> np.ndarray:
        return self.combine(self.vote_matrix(b))[0]

    def decide(self, b: Bars) -> Decision:
        votes = self.votes(b)
        mat = np.array(list(votes.values()), dtype=float)[:, None] if votes else np.zeros((0, 1))
        d, agree = self.combine(mat)
        nz = sum(1 for v in votes.values() if v)
        sig = Signal.from_direction(int(d[0]))
        if sig is Signal.NO_TRADE:
            reason = "no rule fired" if nz == 0 else f"rules split or too few ({nz} voting, {agree[0]:.0%} agree)"
            conf = 0.0
        else:
            fired = [k for k, v in votes.items() if v == sig.direction]
            reason = f"{len(fired)}/{nz} voting rules say {sig}: " + ", ".join(fired[:4])
            conf = float(agree[0])
        return Decision(sig, conf, reason, "ensemble", votes=votes)

    def summary(self, votes: dict[str, int]) -> dict[str, Any]:
        up = [k for k, v in votes.items() if v > 0]
        dn = [k for k, v in votes.items() if v < 0]
        return {"up": up, "down": dn, "silent": len(votes) - len(up) - len(dn), "score": len(up) - len(dn)}
