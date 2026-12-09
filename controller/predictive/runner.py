"""Continuous V5 predictive autoscaler with shadow-by-default execution."""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone

from kubernetes.client.exceptions import ApiException
import requests

from controller.predictive.feature_buffer import FeatureBuffer
from controller.predictive.inference import PredictiveInference
from controller.predictive.scaling_policy import PredictiveScalingPolicy
from controller.predictive.telemetry_client import TelemetryClient


SAMPLE_INTERVAL_SECONDS = 5.0
logger = logging.getLogger("v5_predictive_autoscaler")


def _wait_for_next_sample(started_at):
    remaining = SAMPLE_INTERVAL_SECONDS - (time.monotonic() - started_at)
    if remaining > 0:
        time.sleep(remaining)


def run(apply=False, once=False):
    telemetry = TelemetryClient()
    inference = PredictiveInference()
    if apply:
        telemetry.ensure_v5_owns_scaling()

    bounds = inference.policy["replica_bounds"]
    scaler = PredictiveScalingPolicy(
        min_replicas=bounds["minimum"],
        max_replicas=bounds["maximum"],
    )
    buffer = FeatureBuffer()
    observed_desired_replicas = None
    shadow_desired_replicas = None

    logger.info(
        "V5 controller started mode=%s deployment=%s namespace=%s",
        "apply" if apply else "shadow",
        telemetry.deployment,
        telemetry.namespace,
    )

    while True:
        sample_started = time.monotonic()
        try:
            sample = telemetry.collect()
        except (ApiException, requests.RequestException, RuntimeError, ValueError) as exc:
            buffer.clear()
            scaler.reset_observation()
            if once:
                raise
            logger.error("V5 telemetry failed; will retry: %s", exc)
            _wait_for_next_sample(sample_started)
            continue

        observed = sample["desired_replicas"]
        if (
            observed_desired_replicas is None
            or observed != observed_desired_replicas
        ):
            shadow_desired_replicas = observed
        observed_desired_replicas = observed
        current_replicas = observed if apply else shadow_desired_replicas

        if not sample["telemetry_available"]:
            buffer.clear()
            scaler.reset_observation()
            decision_time = time.monotonic()
            decision = scaler.decide_no_ready_replicas(current_replicas)
            record = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "execution_mode": "apply" if apply else "shadow",
                "namespace": telemetry.namespace,
                "deployment": telemetry.deployment,
                "telemetry_status": "no_ready_replicas",
                "ready_replicas": 0,
                "available_replicas": sample["available_replicas"],
                "desired_replicas": observed,
                "unschedulable_pods": sample["unschedulable_pods"],
                "v5_decision": {
                    "action": decision.action,
                    "from_replicas": decision.current_replicas,
                    "to_replicas": decision.desired_replicas,
                    "reason": decision.reason,
                },
            }
            if decision.action != "hold":
                if apply:
                    telemetry.scale_deployment(
                        decision.desired_replicas,
                        bounds["minimum"],
                        bounds["maximum"],
                    )
                else:
                    shadow_desired_replicas = decision.desired_replicas
                scaler.record_scale_action(decision, decision_time)
            logger.warning("%s", json.dumps(record, sort_keys=True))

            if once:
                return record
            _wait_for_next_sample(sample_started)
            continue

        try:
            buffer.add_sample(sample, timestamp=time.monotonic())
        except ValueError as exc:
            buffer.clear()
            scaler.reset_observation()
            if once:
                raise
            logger.error("Invalid telemetry sample; restarting warm-up: %s", exc)
            _wait_for_next_sample(sample_started)
            continue

        if buffer.ready:
            features = buffer.build_features()
            forecast = inference.predict(features)
            recommendations = {
                horizon: item["recommended_replicas"]
                for horizon, item in forecast["recommendations"].items()
            }
            decision_time = time.monotonic()
            decision = scaler.decide(
                current_replicas,
                recommendations,
                decision_time,
                scale_in_progress=(
                    apply
                    and sample["available_replicas"] < observed
                ),
                capacity_blocked=bool(sample["unschedulable_pods"]),
            )
            record = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "execution_mode": "apply" if apply else "shadow",
                "namespace": telemetry.namespace,
                "deployment": telemetry.deployment,
                "ready_replicas": features["ready_replicas"],
                "available_replicas": sample["available_replicas"],
                "observed_desired_replicas": observed,
                "unschedulable_pods": sample["unschedulable_pods"],
                "v5_decision": {
                    "action": decision.action,
                    "from_replicas": decision.current_replicas,
                    "to_replicas": decision.desired_replicas,
                    "reason": decision.reason,
                },
                "forecast": forecast,
            }

            if decision.action != "hold":
                if apply:
                    telemetry.scale_deployment(
                        decision.desired_replicas,
                        bounds["minimum"],
                        bounds["maximum"],
                    )
                else:
                    shadow_desired_replicas = decision.desired_replicas
                scaler.record_scale_action(decision, decision_time)
            logger.info("%s", json.dumps(record, sort_keys=True))

            if once:
                return record

        _wait_for_next_sample(sample_started)


def main():
    parser = argparse.ArgumentParser(
        description="Run the V5 predictive controller in shadow mode or explicitly apply scale writes."
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help=(
            "Allow V5 replica writes. Startup and every write fail closed if "
            "an HPA still targets the Deployment."
        ),
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Collect enough telemetry for one decision and then exit.",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    run(apply=args.apply, once=args.once)


if __name__ == "__main__":
    main()
