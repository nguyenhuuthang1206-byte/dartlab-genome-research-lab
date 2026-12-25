"""Unified stdlib adapters addressing multi-engine integration blockers in DartLab Genome."""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class GraphIR:
    """Canonical graph intermediate representation shared across Genome graph engines."""

    nodes: int
    undirected_edges: Tuple[Tuple[int, int], ...]

    @classmethod
    def from_ramsey(cls, nodes: int, ramsey_result: Dict[str, Any]) -> "GraphIR":
        edges = tuple(sorted((min(u, v), max(u, v)) for u, v in ramsey_result.get("red_edges", [])))
        return cls(nodes=nodes, undirected_edges=edges)

    def to_connectivity(self, removed: Optional[List[int]] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "nodes": self.nodes,
            "edges": [[u, v] for u, v in self.undirected_edges],
        }
        if removed:
            payload["removed"] = list(removed)
        return payload

    def to_push_sum_edges(self, removed: Optional[List[int]] = None) -> List[List[int]]:
        removed_set = set(removed or [])
        directed: List[List[int]] = []
        for u, v in self.undirected_edges:
            if u not in removed_set and v not in removed_set:
                directed.append([u, v])
                directed.append([v, u])
        return directed


def run_envelope(engine_name: str, fn: Callable[..., Dict[str, Any]], *args: Any) -> Dict[str, Any]:
    """Normalize heterogeneous Genome error/abstention contracts into one deterministic envelope."""
    try:
        res = fn(*args)
    except Exception as exc:
        return {
            "engine": engine_name,
            "status": "ERROR",
            "reason": f"{type(exc).__name__}: {exc}",
            "payload": None,
        }
    if isinstance(res, dict) and res.get("status") == "ABSTAIN":
        return {
            "engine": engine_name,
            "status": "ABSTAIN",
            "reason": res.get("reason", "abstained"),
            "payload": res,
        }
    return {
        "engine": engine_name,
        "status": "OK",
        "reason": None,
        "payload": res,
    }


def propagate_mm1_interval(
    queue_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    arrival_est: float,
    error_radius: float,
    service_rate: float,
) -> Dict[str, Any]:
    """Propagate upstream consensus residual [est - r, est + r] through M/M/1 nonlinearity."""
    lo_rate = max(0.0, arrival_est - abs(error_radius))
    hi_rate = arrival_est + abs(error_radius)
    mid = queue_fn({"arrival_rate": max(0.0, arrival_est), "service_rate": service_rate})
    lo = queue_fn({"arrival_rate": lo_rate, "service_rate": service_rate})
    hi = queue_fn({"arrival_rate": hi_rate, "service_rate": service_rate})
    return {
        "arrival_interval": [lo_rate, hi_rate],
        "service_rate": service_rate,
        "mid_stable": mid["stable"],
        "lo_stable": lo["stable"],
        "hi_stable": hi["stable"],
        "stability_ambiguous": lo["stable"] != hi["stable"],
        "wait_queue_mid": mid["mean_wait_queue"],
        "wait_queue_low": lo["mean_wait_queue"],
        "wait_queue_high": hi["mean_wait_queue"],
    }
