"""Build validated V5 model features from recent telemetry."""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Any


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

REQUIRED_SAMPLE_FIELDS = [
    "app_cpu_millicores",
    "app_memory_mib",
    "work_rps",
    "work_avg_latency_ms",
    "work_p95_latency_ms",
    "ready_replicas",
]

EXPECTED_INTERVAL_SECONDS = 5.0
INTERVAL_TOLERANCE_SECONDS = 2.0


class FeatureBuffer:
    """Maintain four valid samples and produce model-ready features."""

    def __init__(self, max_samples: int = 4):
        if max_samples != 4:
            raise ValueError("The V5 feature contract requires four samples.")

        self.samples = deque(maxlen=max_samples)

    def clear(self) -> None:
        self.samples.clear()

    def add_sample(
        self,
        sample: dict[str, Any],
        timestamp: float | None = None,
    ) -> None:
        timestamp = time.monotonic() if timestamp is None else float(timestamp)

        if not math.isfinite(timestamp):
            raise ValueError("Sample timestamp must be finite.")

        validated = {}

        for field in REQUIRED_SAMPLE_FIELDS:
            if field not in sample:
                raise ValueError(f"Missing telemetry field: {field}")

            try:
                value = float(sample[field])
            except (TypeError, ValueError):
                raise ValueError(f"{field} must be numeric.") from None

            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field} must be finite and non-negative.")

            validated[field] = value

        if validated["ready_replicas"] < 1:
            raise ValueError("At least one ready replica is required.")

        if not validated["ready_replicas"].is_integer():
            raise ValueError("ready_replicas must be an integer.")

        if self.samples:
            previous_timestamp = self.samples[-1]["timestamp"]
            interval = timestamp - previous_timestamp

            if interval <= 0:
                raise ValueError("Sample timestamps must increase.")

            if abs(interval - EXPECTED_INTERVAL_SECONDS) > INTERVAL_TOLERANCE_SECONDS:
                self.samples.clear()
                raise ValueError(
                    f"Sampling interval {interval:.2f}s is outside "
                    f"the permitted range. Buffer cleared."
                )

        self.samples.append({
            **validated,
            "timestamp": timestamp,
        })

    @property
    def ready(self) -> bool:
        return len(self.samples) == 4

    def build_features(self) -> dict[str, float]:
        if not self.ready:
            raise RuntimeError(
                f"Insufficient history: {len(self.samples)}/4 samples."
            )

        latest = self.samples[-1]

        features = {
            "app_cpu_millicores": latest["app_cpu_millicores"],
            "app_memory_mib": latest["app_memory_mib"],
            "work_rps": latest["work_rps"],
            "work_avg_latency_ms": latest["work_avg_latency_ms"],
            "work_p95_latency_ms": latest["work_p95_latency_ms"],
            "ready_replicas": latest["ready_replicas"],
            "workload_active": (
                1.0 if latest["work_rps"] > 0 else 0.0
            ),
            "cpu_lag_1": self.samples[-2]["app_cpu_millicores"],
            "cpu_lag_2": self.samples[-3]["app_cpu_millicores"],
            "cpu_lag_3": self.samples[-4]["app_cpu_millicores"],
            "rps_lag_1": self.samples[-2]["work_rps"],
            "rps_lag_2": self.samples[-3]["work_rps"],
            "rps_lag_3": self.samples[-4]["work_rps"],
        }

        if list(features) != FEATURES:
            raise RuntimeError("Feature order does not match the V4 contract.")

        return features
