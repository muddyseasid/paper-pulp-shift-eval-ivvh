"""Feature DAG cycle detection, topological ordering, and multi-gen operator bridging."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


class FeatureGraphCycleError(ValueError):
    """Raised when a feature dependency graph contains a cycle or self-loop."""

    def __init__(self, cycle_path: Sequence[str], message: str | None = None) -> None:
        self.cycle_path = list(cycle_path)
        detail = message or f"Feature dependency cycle detected: {' -> '.join(self.cycle_path)}"
        super().__init__(detail)


@dataclass(frozen=True)
class FeatureNodeSpec:
    """Single node in the wet-end dewatering feature computation DAG."""

    name: str
    depends_on: tuple[str, ...]
    operator: str
    params: dict[str, Any]


LEGACY_GRAMMAGE_BUCKETS: dict[str, tuple[float, float]] = {
    "LIGHT_48_70": (60.0, 39.0),
    "MID_75_120": (100.0, 42.0),
    "HEAVY_125_200": (150.0, 44.5),
}

MOISTURE_TIER_MAP: dict[str, float] = {
    "DRY_LOW": 5.8,
    "NOMINAL": 7.2,
    "WET_HIGH": 8.8,
}


def detect_dag_cycle(nodes: Sequence[FeatureNodeSpec]) -> list[str] | None:
    """Run 3-color DFS on feature DAG and return exact cycle path if one exists."""
    adj: dict[str, list[str]] = {node.name: list(node.depends_on) for node in nodes}
    known_names = set(adj.keys())
    for node in nodes:
        for dep in node.depends_on:
            if dep == node.name:
                return [node.name, node.name]
            if dep not in known_names:
                raise ValueError(f"Unknown feature dependency '{dep}' referenced by '{node.name}'")

    state: dict[str, int] = {}
    stack: list[str] = []

    def dfs(curr: str) -> list[str] | None:
        state[curr] = 1
        stack.append(curr)
        for dep in adj.get(curr, ()):
            dep_state = state.get(dep, 0)
            if dep_state == 1:
                idx = stack.index(dep)
                return stack[idx:] + [dep]
            if dep_state == 0:
                found = dfs(dep)
                if found is not None:
                    return found
        stack.pop()
        state[curr] = 2
        return None

    for name in sorted(adj):
        if state.get(name, 0) == 0:
            cycle = dfs(name)
            if cycle is not None:
                return cycle
    return None


def compile_feature_dag(raw_nodes: Sequence[Mapping[str, Any]]) -> list[FeatureNodeSpec]:
    """Validate nodes, reject dependency cycles, and return topologically ordered specs."""
    if not raw_nodes:
        raise ValueError("Feature DAG must contain at least one node")
    specs: list[FeatureNodeSpec] = []
    seen: set[str] = set()
    for raw in raw_nodes:
        name = str(raw.get("name", "")).strip()
        if not name:
            raise ValueError("Feature DAG node name must be non-empty")
        if name in seen:
            raise ValueError(f"Duplicate feature DAG node '{name}'")
        seen.add(name)
        deps_raw = raw.get("depends_on", ())
        deps = tuple(str(d).strip() for d in deps_raw)
        operator = str(raw.get("operator", "")).strip()
        if not operator:
            raise ValueError(f"Feature DAG node '{name}' requires an operator")
        params = dict(raw.get("params") or {})
        specs.append(FeatureNodeSpec(name=name, depends_on=deps, operator=operator, params=params))

    cycle = detect_dag_cycle(specs)
    if cycle is not None:
        raise FeatureGraphCycleError(cycle)

    by_name = {spec.name: spec for spec in specs}
    indegree: dict[str, int] = {spec.name: len(spec.depends_on) for spec in specs}
    dependents: dict[str, list[str]] = {spec.name: [] for spec in specs}
    for spec in specs:
        for dep in spec.depends_on:
            dependents[dep].append(spec.name)

    queue: deque[str] = deque(sorted(name for name, deg in indegree.items() if deg == 0))
    ordered: list[FeatureNodeSpec] = []
    while queue:
        curr = queue.popleft()
        ordered.append(by_name[curr])
        for nxt in sorted(dependents[curr]):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
    return ordered


def normalize_legacy_frame(
    raw_frame: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    """Map v1 binned grammage/moisture or v2/v3 continuous fields into canonical values."""
    frame = dict(raw_frame)
    schema_gen = str(frame.get("schema_generation", contract.get("schema_generation", "v2_dewatering_operator")))
    bins = contract.get("grammage_bins") or []
    bin_lookup = {
        str(item["bucket"]): (float(item["nominal_gsm"]), float(item["target_dryness_pct"]))
        for item in bins
        if "bucket" in item
    }
    combined_bins = {**LEGACY_GRAMMAGE_BUCKETS, **bin_lookup}

    grammage = frame.get("grammage_gsm", frame.get("scanner_grammage_gsm"))
    if grammage is None and "grammage_bucket" in frame:
        bucket_key = str(frame["grammage_bucket"])
        nominal, _ = combined_bins.get(
            bucket_key,
            (float(contract.get("default_target_grammage_gsm", 140.0)), 42.0),
        )
        grammage = nominal
    if grammage is None:
        grammage = float(contract.get("default_target_grammage_gsm", 140.0))

    moisture = frame.get("moisture_pct", frame.get("scanner_moisture_pct"))
    if moisture is None and "moisture_tier" in frame:
        moisture = MOISTURE_TIER_MAP.get(
            str(frame["moisture_tier"]),
            float(contract.get("default_target_moisture_pct", 7.2)),
        )
    if moisture is None:
        moisture = float(contract.get("default_target_moisture_pct", 7.2))

    headbox_consistency = float(frame.get("headbox_consistency_pct", 0.82))
    vacuum_kpa = float(frame.get("vacuum_box_kpa", -28.0))
    nip_pressure = float(frame.get("nip_line_pressure_kn_m", 68.0))
    dryness_pct = float(frame.get("sheet_dryness_pct", 42.5))
    wire_speed = float(frame.get("wire_speed_m_min", 880.0))
    target_grammage = float(frame.get("target_grammage_gsm", contract.get("default_target_grammage_gsm", 140.0)))

    return {
        "source_generation": schema_gen,
        "target_generation": str(contract.get("schema_generation", "v2_dewatering_operator")),
        "headbox_consistency_pct": headbox_consistency,
        "vacuum_box_kpa": vacuum_kpa,
        "nip_line_pressure_kn_m": nip_pressure,
        "sheet_dryness_pct": dryness_pct,
        "wire_speed_m_min": wire_speed,
        "grammage_gsm": float(grammage),
        "target_grammage_gsm": target_grammage,
        "moisture_pct": float(moisture),
    }


def evaluate_dag_operators(
    ordered_nodes: Sequence[FeatureNodeSpec],
    canonical: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> dict[str, float]:
    """Execute compiled topological feature operators deterministically."""
    outputs: dict[str, float] = {}
    for node in ordered_nodes:
        op = node.operator
        p = node.params
        if op == "vacuum_drainage":
            min_cons = max(float(p.get("min_consistency", 0.05)), 1e-4)
            cons = max(float(canonical["headbox_consistency_pct"]), min_cons)
            val = abs(float(canonical["vacuum_box_kpa"])) * (float(canonical["sheet_dryness_pct"]) / 100.0) / cons
            outputs[node.name] = round(val, 8)
        elif op == "nip_impulse":
            min_speed_mps = max(float(p.get("min_speed_mps", 0.5)), 1e-4)
            speed_mps = max(float(canonical["wire_speed_m_min"]) / 60.0, min_speed_mps)
            val = float(canonical["nip_line_pressure_kn_m"]) / speed_mps
            outputs[node.name] = round(val, 8)
        elif op == "moisture_residual":
            target_m = float(p.get("target_moisture_pct", contract.get("default_target_moisture_pct", 7.2)))
            drain_gain = float(p.get("drainage_gain", 0.04))
            drain_val = outputs.get(node.depends_on[0], 0.0) if node.depends_on else 0.0
            moisture_err = abs(float(canonical["moisture_pct"]) - target_m)
            grammage_err = abs(float(canonical["grammage_gsm"]) - float(canonical["target_grammage_gsm"])) * 0.02
            outputs[node.name] = round(moisture_err + grammage_err - drain_gain * min(drain_val, 30.0) * 0.1, 8)
        elif op == "weighted_stability":
            w_drain = float(p.get("w_drain", 0.45))
            w_nip = float(p.get("w_nip", 0.35))
            w_pen = float(p.get("w_residual_penalty", 0.20))
            drain = outputs.get("vacuum_drainage_factor", 0.0)
            nip = outputs.get("nip_impulse_index", 0.0)
            res = outputs.get("grammage_moisture_residual", 0.0)
            score = w_drain * drain + w_nip * nip - w_pen * max(0.0, res)
            outputs[node.name] = round(score, 8)
        else:
            dep_sum = sum(outputs.get(dep, 0.0) for dep in node.depends_on)
            scale = float(p.get("scale", 1.0))
            outputs[node.name] = round(dep_sum * scale, 8)
    return outputs
