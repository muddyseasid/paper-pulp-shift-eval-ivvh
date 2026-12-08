import unittest

from paper_pulp_feats.sheet_drift_eval import (
    SheetDriftEvalService,
    compute_feature_psi,
    evaluate_classification_bucket,
    evaluate_sheet_drift,
)


class TestSheetDriftEval(unittest.TestCase):
    def test_psi_near_zero_for_identical_distributions(self) -> None:
        vals = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0]
        rep = compute_feature_psi("dewatering_stability_score", vals, list(vals), alert_threshold=0.25)
        self.assertLess(rep.psi_value, 1e-6)
        self.assertFalse(rep.alert_triggered)
        self.assertEqual(rep.status_code, "OK")

    def test_psi_triggers_alert_on_shifted_distribution(self) -> None:
        ref = [12.0 + i * 0.2 for i in range(20)]
        cur = [5.0 + i * 0.1 for i in range(20)]
        rep = compute_feature_psi("dewatering_stability_score", ref, cur, alert_threshold=0.25)
        self.assertGreater(rep.psi_value, 0.25)
        self.assertTrue(rep.alert_triggered)
        self.assertEqual(rep.status_code, "HIGH_DRIFT_ALERT")

    def test_zero_variance_reference_psi_safe(self) -> None:
        ref = [42.0, 42.0, 42.0, 42.0]
        cur = [42.0, 42.0, 39.0, 38.0]
        rep = compute_feature_psi("sheet_dryness_pct", ref, cur)
        self.assertEqual(rep.status_code, "ZERO_VARIANCE_COLLAPSE")
        self.assertGreaterEqual(rep.psi_value, 0.0)

    def test_empty_positives_and_all_negative_buckets(self) -> None:
        all_neg = [
            {"reel_id": "N1", "bucket": "NIGHT_SHIFT", "label": 0, "pred_prob": 0.10},
            {"reel_id": "N2", "bucket": "NIGHT_SHIFT", "label": 0, "pred_prob": 0.72},
            {"reel_id": "N3", "bucket": "NIGHT_SHIFT", "label": 0, "pred_prob": 0.25},
        ]
        bucket = evaluate_classification_bucket("NIGHT_SHIFT", all_neg, prob_threshold=0.5)
        self.assertEqual(bucket.eval_status, "EMPTY_POSITIVES")
        self.assertIsNone(bucket.recall)
        self.assertIsNone(bucket.pr_auc)
        self.assertEqual(bucket.fp, 1)
        self.assertEqual(bucket.precision, 0.0)

    def test_no_positive_predictions_safe(self) -> None:
        records = [
            {"reel_id": "P1", "bucket": "PM03", "label": 1, "pred_prob": 0.30},
            {"reel_id": "P2", "bucket": "PM03", "label": 0, "pred_prob": 0.10},
        ]
        bucket = evaluate_classification_bucket("PM03", records, prob_threshold=0.5)
        self.assertEqual(bucket.eval_status, "NO_POSITIVE_PREDICTIONS")
        self.assertIsNone(bucket.precision)
        self.assertEqual(bucket.recall, 0.0)
        self.assertIsNotNone(bucket.pr_auc)

    def test_empty_dataset_and_pr_auc_ordering(self) -> None:
        empty_res = evaluate_sheet_drift({}, {}, [])
        self.assertEqual(empty_res.overall.eval_status, "EMPTY_DATASET")
        self.assertEqual(empty_res.status_code, "EMPTY_EVALUATION")

        svc = SheetDriftEvalService()
        good_records = [
            {"reel_id": "R1", "bucket": "KRAFT", "label": 1, "pred_prob": 0.92},
            {"reel_id": "R2", "bucket": "KRAFT", "label": 1, "pred_prob": 0.85},
            {"reel_id": "R3", "bucket": "KRAFT", "label": 0, "pred_prob": 0.20},
            {"reel_id": "R4", "bucket": "KRAFT", "label": 0, "pred_prob": 0.15},
        ]
        rep = svc.evaluate({"f1": [1.0, 2.0, 3.0, 4.0]}, {"f1": [1.1, 2.1, 2.9, 4.0]}, good_records)
        self.assertEqual(rep.overall.eval_status, "OK")
        self.assertEqual(rep.overall.pr_auc, 1.0)
        self.assertEqual(rep.overall.precision, 1.0)
        self.assertEqual(rep.overall.recall, 1.0)


if __name__ == "__main__":
    unittest.main()
