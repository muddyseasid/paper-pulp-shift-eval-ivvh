import unittest

from paper_pulp_feats.grammage_schema_bridge import (
    FeatureGraphCycleError,
    GrammageSchemaBridgeService,
    SchemaBridgeCache,
    compile_feature_dag,
)


def _sample_contract(w_drain: float = 0.45) -> dict:
    return {
        "version": 1,
        "schema_generation": "v2_dewatering_operator",
        "default_target_grammage_gsm": 140.0,
        "default_target_moisture_pct": 7.2,
        "grammage_bins": [
            {"bucket": "HEAVY_125_200", "nominal_gsm": 150.0, "target_dryness_pct": 44.5},
        ],
        "dag_nodes": [
            {"name": "vacuum_drainage_factor", "depends_on": [], "operator": "vacuum_drainage", "params": {"min_consistency": 0.05}},
            {"name": "nip_impulse_index", "depends_on": [], "operator": "nip_impulse", "params": {"min_speed_mps": 0.5}},
            {"name": "grammage_moisture_residual", "depends_on": ["vacuum_drainage_factor"], "operator": "moisture_residual", "params": {"target_moisture_pct": 7.2}},
            {"name": "dewatering_stability_score", "depends_on": ["vacuum_drainage_factor", "nip_impulse_index", "grammage_moisture_residual"], "operator": "weighted_stability", "params": {"w_drain": w_drain, "w_nip": 0.35, "w_residual_penalty": 0.20}},
        ],
    }


class TestGrammageSchemaBridge(unittest.TestCase):
    def test_legacy_v1_buckets_bridge_to_v2_operators(self) -> None:
        svc = GrammageSchemaBridgeService(cache=SchemaBridgeCache("hash-v1"))
        frame = svc.bridge_frame(
            {
                "reel_id": "R-LEGACY-1",
                "schema_generation": "v1_grammage_bucket",
                "grammage_bucket": "HEAVY_125_200",
                "moisture_tier": "WET_HIGH",
                "headbox_consistency_pct": 0.85,
                "vacuum_box_kpa": -30.0,
                "nip_line_pressure_kn_m": 70.0,
                "sheet_dryness_pct": 43.0,
                "wire_speed_m_min": 900.0,
            },
            _sample_contract(),
            config_hash="hash-v1",
        )
        self.assertEqual(frame.source_generation, "v1_grammage_bucket")
        self.assertEqual(frame.target_generation, "v2_dewatering_operator")
        self.assertEqual(frame.canonical_inputs["grammage_gsm"], 150.0)
        self.assertEqual(frame.canonical_inputs["moisture_pct"], 8.8)
        self.assertIn("dewatering_stability_score", frame.computed_features)

    def test_cycle_detection_returns_path(self) -> None:
        cyclic_nodes = [
            {"name": "node_a", "depends_on": ["node_b"], "operator": "vacuum_drainage"},
            {"name": "node_b", "depends_on": ["node_c"], "operator": "nip_impulse"},
            {"name": "node_c", "depends_on": ["node_a"], "operator": "moisture_residual"},
        ]
        with self.assertRaises(FeatureGraphCycleError) as ctx:
            compile_feature_dag(cyclic_nodes)
        self.assertEqual(ctx.exception.cycle_path[0], ctx.exception.cycle_path[-1])
        self.assertGreaterEqual(len(ctx.exception.cycle_path), 3)

    def test_self_dependency_rejected(self) -> None:
        with self.assertRaises(FeatureGraphCycleError) as ctx:
            compile_feature_dag(
                [{"name": "self_node", "depends_on": ["self_node"], "operator": "vacuum_drainage"}]
            )
        self.assertEqual(ctx.exception.cycle_path, ["self_node", "self_node"])

    def test_topological_execution_order_deterministic(self) -> None:
        ordered = compile_feature_dag(list(reversed(_sample_contract()["dag_nodes"])))
        names = [n.name for n in ordered]
        self.assertLess(names.index("vacuum_drainage_factor"), names.index("grammage_moisture_residual"))
        self.assertLess(names.index("grammage_moisture_residual"), names.index("dewatering_stability_score"))

    def test_cache_hits_under_same_config_hash(self) -> None:
        svc = GrammageSchemaBridgeService(cache=SchemaBridgeCache("h1"))
        contract = _sample_contract()
        payload = {"reel_id": "R1", "headbox_consistency_pct": 0.85, "vacuum_box_kpa": -28.0}
        first = svc.bridge_frame(payload, contract, config_hash="h1")
        second = svc.bridge_frame(payload, contract, config_hash="h1")
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(first.computed_features, second.computed_features)

    def test_config_hash_invalidation_forces_recompute(self) -> None:
        svc = GrammageSchemaBridgeService(cache=SchemaBridgeCache("h1"))
        payload = {"reel_id": "R1", "headbox_consistency_pct": 0.85, "vacuum_box_kpa": -28.0}
        res_v1 = svc.bridge_frame(payload, _sample_contract(w_drain=0.45), config_hash="h1")
        evicted = svc.invalidate_cache("h2", reason="weight_change")
        self.assertEqual(evicted, 1)
        res_v2 = svc.bridge_frame(payload, _sample_contract(w_drain=0.75), config_hash="h2")
        self.assertFalse(res_v2.cache_hit)
        self.assertNotEqual(
            res_v1.computed_features["dewatering_stability_score"],
            res_v2.computed_features["dewatering_stability_score"],
        )


if __name__ == "__main__":
    unittest.main()
