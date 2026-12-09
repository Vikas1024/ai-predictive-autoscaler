import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from controller.predictive.scaling_policy import PredictiveScalingPolicy
from controller.predictive.telemetry_client import TelemetryClient


ROOT = Path(__file__).resolve().parents[2]


class FakeCustomApi:
    def __init__(self, hpas):
        self.hpas = hpas

    def list_namespaced_custom_object(self, **kwargs):
        return {"items": self.hpas}


class FakeAppsApi:
    def __init__(self):
        self.patch = None

    def patch_namespaced_deployment_scale(self, **kwargs):
        self.patch = kwargs


class PredictiveScalingPolicyTests(unittest.TestCase):
    def test_30_second_forecast_scales_up_within_rate_limit(self):
        policy = PredictiveScalingPolicy()
        decision = policy.decide(1, {"30s": 5, "60s": 5}, 0)
        self.assertEqual((decision.action, decision.desired_replicas), ("scale_up", 3))
        policy.record_scale_action(decision, 0)

        limited = policy.decide(3, {"30s": 5, "60s": 5}, 5)
        self.assertEqual(limited.action, "hold")
        self.assertEqual(limited.reason, "scale-up rate limit")

    def test_60_second_pre_warm_requires_sustained_signal(self):
        policy = PredictiveScalingPolicy()
        self.assertEqual(
            policy.decide(1, {"30s": 1, "60s": 2}, 0).action,
            "hold",
        )
        self.assertEqual(
            policy.decide(1, {"30s": 1, "60s": 2}, 5).action,
            "hold",
        )
        decision = policy.decide(1, {"30s": 1, "60s": 2}, 10)
        self.assertEqual((decision.action, decision.desired_replicas), ("scale_up", 2))
        self.assertIn("prewarm", decision.reason)

    def test_downscale_requires_both_horizons_and_stabilization(self):
        policy = PredictiveScalingPolicy()
        recommendation = {"30s": 1, "60s": 2}
        self.assertEqual(policy.decide(3, recommendation, 0).action, "hold")
        self.assertEqual(policy.decide(3, recommendation, 59).action, "hold")
        decision = policy.decide(3, recommendation, 60)
        self.assertEqual((decision.action, decision.desired_replicas), ("scale_down", 2))

    def test_invalid_recommendations_fail_closed(self):
        policy = PredictiveScalingPolicy()
        with self.assertRaises(ValueError):
            policy.decide(1, {"30s": 1.5, "60s": 2}, 0)
        with self.assertRaises(ValueError):
            policy.decide(1, {"30s": 1, "60s": 6}, 0)


class KubernetesWriteSafetyTests(unittest.TestCase):
    def setUp(self):
        self.telemetry = object.__new__(TelemetryClient)
        self.telemetry.namespace = "default"
        self.telemetry.deployment = "predictive-autoscaler-app"
        self.telemetry.custom_api = FakeCustomApi([])
        self.telemetry.apps_api = FakeAppsApi()

    def test_apply_is_blocked_while_hpa_targets_deployment(self):
        self.telemetry.custom_api = FakeCustomApi([{
            "metadata": {"name": "predictive-autoscaler-hpa"},
            "spec": {
                "scaleTargetRef": {
                    "kind": "Deployment",
                    "name": "predictive-autoscaler-app",
                }
            },
        }])
        with self.assertRaisesRegex(RuntimeError, "still target"):
            self.telemetry.scale_deployment(2, 1, 5)
        self.assertIsNone(self.telemetry.apps_api.patch)

    def test_scale_write_uses_bounded_deployment_scale_endpoint(self):
        self.telemetry.scale_deployment(2, 1, 5)
        self.assertEqual(
            self.telemetry.apps_api.patch["body"],
            {"spec": {"replicas": 2}},
        )
        self.assertEqual(
            self.telemetry.apps_api.patch["field_manager"],
            "v5-predictive-autoscaler",
        )
        with self.assertRaises(ValueError):
            self.telemetry.scale_deployment(6, 1, 5)


class V5ModelEvaluationTests(unittest.TestCase):
    def test_v5_heldout_replica_error_beats_persistence(self):
        evaluation_path = (
            ROOT / "reports" / "multi_horizon" / "v5_run_001" / "evaluation.json"
        )
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        for horizon in ("30s", "60s"):
            result = evaluation["horizons"][horizon]["heldout"]
            self.assertLess(
                result["v5_replica_decisions"]["replica_mae"],
                result["persistence_replica_decisions"]["replica_mae"],
            )
            self.assertGreaterEqual(
                result["v5_scale_up_detection"]["recall"],
                result["persistence_scale_up_detection"]["recall"],
            )

    def test_v5_inference_returns_bounded_horizon_recommendations(self):
        from controller.predictive.inference import (
            FEATURES,
            POLICY_PATH,
            PredictiveInference,
        )

        class FakeEstimator:
            def predict(self, rows):
                return [120.0]

        features = {name: 0.0 for name in FEATURES}
        features["ready_replicas"] = 1

        policy = {
            "version": "v5",
            "policy_version": "v1",
            "feature_names": FEATURES,
            "target_cpu_per_replica_millicores": 60,
            "replica_bounds": {"minimum": 1, "maximum": 5},
            "horizons": {
                "30s": {"model": "RandomForest", "model_weight": 0.85},
                "60s": {"model": "ExtraTrees", "model_weight": 0.8},
            },
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir)
            policy_path = model_dir / "policy.json"
            policy_path.write_text(json.dumps(policy), encoding="utf-8")
            for model_name, horizon in (("randomforest", 30), ("extratrees", 60)):
                (model_dir / f"{model_name}_{horizon}s.joblib").touch()

            with (
                patch("controller.predictive.inference.MODEL_DIR", model_dir),
                patch("controller.predictive.inference.POLICY_PATH", policy_path),
                patch(
                    "controller.predictive.inference.joblib.load",
                    return_value=FakeEstimator(),
                ),
            ):
                inference = PredictiveInference()
                result = inference.predict(features)

        self.assertEqual(result["mode"], "advisory_only")
        self.assertEqual(result["version"], "v5")
        self.assertEqual(set(result["recommendations"]), {"30s", "60s"})
        for recommendation in result["recommendations"].values():
            self.assertGreaterEqual(recommendation["recommended_replicas"], 1)
            self.assertLessEqual(recommendation["recommended_replicas"], 5)


if __name__ == "__main__":
    unittest.main()
