import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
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
    def __init__(self, deployment=None):
        self.patch = None
        self.deployment = deployment

    def patch_namespaced_deployment_scale(self, **kwargs):
        self.patch = kwargs

    def read_namespaced_deployment(self, **kwargs):
        return self.deployment


class FakeCoreApi:
    def __init__(self, pods=()):
        self.pods = pods

    def list_namespaced_pod(self, **kwargs):
        return SimpleNamespace(items=self.pods)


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

    def test_zero_ready_recovery_restores_only_the_minimum(self):
        policy = PredictiveScalingPolicy()
        decision = policy.decide_no_ready_replicas(0)
        self.assertEqual((decision.action, decision.desired_replicas), ("scale_up", 1))

        stalled = policy.decide_no_ready_replicas(1)
        self.assertEqual(stalled.action, "hold")
        self.assertIn("preserving", stalled.reason)

    def test_pending_and_unschedulable_replicas_block_unsafe_actions(self):
        policy = PredictiveScalingPolicy()
        pending = policy.decide(
            3,
            {"30s": 1, "60s": 1},
            60,
            scale_in_progress=True,
        )
        self.assertEqual(pending.action, "hold")
        self.assertIn("become available", pending.reason)

        unschedulable = policy.decide(
            1,
            {"30s": 5, "60s": 5},
            65,
            capacity_blocked=True,
        )
        self.assertEqual(unschedulable.action, "hold")
        self.assertIn("cluster capacity", unschedulable.reason)

    def test_reaching_maximum_replica_bound_is_reported(self):
        policy = PredictiveScalingPolicy()
        decision = policy.decide(5, {"30s": 5, "60s": 5}, 0)
        self.assertEqual(decision.action, "hold")
        self.assertIn("maximum replica", decision.reason)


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

    def test_request_metrics_allow_partial_scrape_availability(self):
        self.telemetry.namespace = "default"
        with patch.object(
            self.telemetry,
            "prometheus_query",
            side_effect=[1.0, 0.5, 0.1, 0.2],
        ) as query:
            self.telemetry.get_request_metrics()

        self.assertIn(
            'max(up{job="predictive-autoscaler"})',
            query.call_args_list[0].args[0],
        )
        self.assertIn("[1m]", query.call_args_list[1].args[0])


class TelemetryRecoveryTests(unittest.TestCase):
    def setUp(self):
        deployment = SimpleNamespace(
            spec=SimpleNamespace(replicas=0),
            status=SimpleNamespace(ready_replicas=0, available_replicas=0),
        )
        self.telemetry = object.__new__(TelemetryClient)
        self.telemetry.apps_api = FakeAppsApi(deployment)
        self.telemetry.core_api = FakeCoreApi()
        self.telemetry.namespace = "default"
        self.telemetry.deployment = "predictive-autoscaler-app"
        self.telemetry.pod_selector = "app=predictive-autoscaler-app"

    def test_zero_ready_replicas_still_produces_a_recovery_sample(self):
        with (
            patch.object(
                self.telemetry,
                "get_application_resources",
                side_effect=AssertionError("resource metrics should be skipped"),
            ),
            patch.object(
                self.telemetry,
                "get_request_metrics",
                side_effect=AssertionError("Prometheus should be skipped"),
            ),
        ):
            sample = self.telemetry.collect()

        self.assertFalse(sample["telemetry_available"])
        self.assertEqual(sample["desired_replicas"], 0)
        self.assertEqual(sample["ready_replicas"], 0)

    def test_unschedulable_pods_are_reported(self):
        condition = SimpleNamespace(
            type="PodScheduled",
            status="False",
            reason="Unschedulable",
        )
        pod = SimpleNamespace(
            metadata=SimpleNamespace(name="app-pending"),
            status=SimpleNamespace(conditions=[condition]),
        )
        self.telemetry.core_api = FakeCoreApi([pod])
        state = self.telemetry.get_deployment_state()
        self.assertEqual(state["unschedulable_pods"], ["app-pending"])


class RunnerRecoveryTests(unittest.TestCase):
    def _run_controller_once(self, apply, desired_replicas):
        from controller.predictive import runner

        class FakeTelemetry:
            namespace = "default"
            deployment = "predictive-autoscaler-app"

            def __init__(self, desired):
                self.desired = desired
                self.scaled_to = None

            def ensure_v5_owns_scaling(self):
                return None

            def collect(self):
                return {
                    "telemetry_available": False,
                    "desired_replicas": self.desired,
                    "ready_replicas": 0,
                    "available_replicas": 0,
                    "unschedulable_pods": [],
                }

            def scale_deployment(self, replicas, minimum, maximum):
                self.scaled_to = replicas

        class FakeInference:
            policy = {"replica_bounds": {"minimum": 1, "maximum": 5}}

        telemetry = FakeTelemetry(desired_replicas)
        with (
            patch.object(runner, "TelemetryClient", return_value=telemetry),
            patch.object(runner, "PredictiveInference", return_value=FakeInference()),
        ):
            record = runner.run(apply=apply, once=True)

        return telemetry, record

    def test_apply_mode_bootstraps_zero_desired_replicas(self):
        telemetry, record = self._run_controller_once(apply=True, desired_replicas=0)
        self.assertEqual(telemetry.scaled_to, 1)
        self.assertEqual(record["telemetry_status"], "no_ready_replicas")

    def test_apply_mode_holds_when_desired_replicas_are_already_present(self):
        telemetry, record = self._run_controller_once(apply=True, desired_replicas=1)
        self.assertIsNone(telemetry.scaled_to)
        self.assertEqual(record["v5_decision"]["action"], "hold")

    def test_shadow_mode_only_recommends_zero_replica_recovery(self):
        telemetry, record = self._run_controller_once(apply=False, desired_replicas=0)
        self.assertIsNone(telemetry.scaled_to)
        self.assertEqual(record["v5_decision"]["to_replicas"], 1)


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
