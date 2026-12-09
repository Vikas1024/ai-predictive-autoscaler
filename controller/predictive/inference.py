"""V5 forecast inference and replica recommendations."""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "multi_horizon" / "v5_run_001"
POLICY_PATH = MODEL_DIR / "policy.json"

FEATURES = [
    "app_cpu_millicores",
    "app_memory_mib",
    "work_rps",
    "work_avg_latency_ms",
    "work_p95_latency_ms",
    "ready_replicas",
    "workload_active",
    "cpu_lag_1",
    "cpu_lag_2",
    "cpu_lag_3",
    "rps_lag_1",
    "rps_lag_2",
    "rps_lag_3",
]
HORIZONS = (30, 60)


class PredictiveInference:
    def __init__(self):
        if not POLICY_PATH.is_file():
            raise FileNotFoundError(f"V5 policy not found: {POLICY_PATH}")
        self.policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
        self._validate_policy()
        self.models = {}

        for horizon in HORIZONS:
            selected = self.policy["horizons"][f"{horizon}s"]
            model_name = selected["model"]
            estimator = None
            if model_name != "Persistence":
                model_path = MODEL_DIR / f"{model_name.lower()}_{horizon}s.joblib"
                if not model_path.is_file():
                    raise FileNotFoundError(
                        f"V5 model artifact not found: {model_path}"
                    )
                estimator = joblib.load(model_path)
            self.models[horizon] = {
                "model": model_name,
                "weight": float(selected["model_weight"]),
                "estimator": estimator,
            }

    def _validate_policy(self):
        if self.policy.get("version") != "v5":
            raise ValueError("Unexpected predictive model version.")
        if self.policy.get("policy_version") != "v1":
            raise ValueError("Unexpected V5 policy version.")
        if self.policy.get("feature_names") != FEATURES:
            raise ValueError("V5 policy feature schema mismatch.")
        if set(self.policy.get("horizons", {})) != {
            f"{horizon}s" for horizon in HORIZONS
        }:
            raise ValueError("V5 policy horizon schema mismatch.")

        target = self.policy.get("target_cpu_per_replica_millicores")
        bounds = self.policy.get("replica_bounds")
        if not isinstance(target, (int, float)) or target <= 0:
            raise ValueError("V5 CPU target must be positive.")
        if (
            not isinstance(bounds, dict)
            or not isinstance(bounds.get("minimum"), int)
            or not isinstance(bounds.get("maximum"), int)
            or bounds["minimum"] < 1
            or bounds["maximum"] < bounds["minimum"]
        ):
            raise ValueError("V5 replica bounds are invalid.")

        allowed_models = {"Persistence", "RandomForest", "ExtraTrees"}
        for horizon in HORIZONS:
            selected = self.policy["horizons"][f"{horizon}s"]
            if selected.get("model") not in allowed_models:
                raise ValueError(f"Unsupported model for {horizon}s.")
            weight = selected.get("model_weight")
            if (
                not isinstance(weight, (int, float))
                or not math.isfinite(weight)
                or not 0 <= weight <= 1
            ):
                raise ValueError(f"Invalid model weight for {horizon}s.")
            if selected["model"] == "Persistence" and weight != 1:
                raise ValueError("Persistence must use a model weight of 1.")

    def predict(self, features: dict) -> dict:
        missing = [name for name in FEATURES if name not in features]
        if missing:
            raise ValueError(f"Missing model features: {', '.join(missing)}")

        values = {}
        for name in FEATURES:
            try:
                value = float(features[name])
            except (TypeError, ValueError):
                raise ValueError(f"Feature {name} must be numeric.") from None
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Feature {name} must be finite and non-negative.")
            values[name] = value
        if values["ready_replicas"] < 1 or not values["ready_replicas"].is_integer():
            raise ValueError("ready_replicas must be a positive integer.")
        if values["workload_active"] not in (0.0, 1.0):
            raise ValueError("workload_active must be 0 or 1.")

        row = pd.DataFrame([[values[name] for name in FEATURES]], columns=FEATURES)
        current_cpu = values["app_cpu_millicores"]
        target_cpu = self.policy["target_cpu_per_replica_millicores"]
        replica_bounds = self.policy["replica_bounds"]
        results = {}

        for horizon, selected in self.models.items():
            estimator = selected["estimator"]
            if estimator is None:
                model_cpu = current_cpu
            else:
                model_cpu = float(estimator.predict(row)[0])
            if not math.isfinite(model_cpu):
                raise ValueError(f"{horizon}s model returned a non-finite value.")
            model_cpu = max(0.0, model_cpu)
            forecast_cpu = (
                (1.0 - selected["weight"]) * current_cpu
                + selected["weight"] * model_cpu
            )
            raw_replicas = math.ceil(forecast_cpu / target_cpu)
            replicas = min(
                replica_bounds["maximum"],
                max(replica_bounds["minimum"], raw_replicas),
            )
            results[f"{horizon}s"] = {
                "predicted_cpu_millicores": round(forecast_cpu, 2),
                "recommended_replicas": replicas,
                "model": selected["model"],
                "model_weight": selected["weight"],
            }

        return {
            "mode": "advisory_only",
            "version": "v5",
            "current_ready_replicas": int(values["ready_replicas"]),
            "recommendations": results,
        }
