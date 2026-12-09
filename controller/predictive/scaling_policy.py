"""Guardrails for converting V5 forecasts into bounded scale decisions."""

from collections import deque
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ScalingDecision:
    action: str
    current_replicas: int
    desired_replicas: int
    reason: str


class PredictiveScalingPolicy:
    def __init__(
        self,
        min_replicas=1,
        max_replicas=5,
        max_scale_up_pods=2,
        scale_up_window_seconds=60.0,
        downscale_stabilization_seconds=60.0,
        early_signal_confirmations=3,
    ):
        if min_replicas < 1 or max_replicas < min_replicas:
            raise ValueError("Invalid replica bounds.")
        if max_scale_up_pods < 1 or early_signal_confirmations < 1:
            raise ValueError("Scaling limits must be positive.")
        if scale_up_window_seconds <= 0 or downscale_stabilization_seconds < 0:
            raise ValueError("Scaling durations are invalid.")

        self.min_replicas = min_replicas
        self.max_replicas = max_replicas
        self.max_scale_up_pods = max_scale_up_pods
        self.scale_up_window_seconds = scale_up_window_seconds
        self.downscale_stabilization_seconds = downscale_stabilization_seconds
        self.early_signal_confirmations = early_signal_confirmations
        self.scale_up_events = deque()
        self.last_scale_time = None
        self.downscale_started = None
        self.early_signal_count = 0

    def _hold(self, current, reason):
        return ScalingDecision("hold", current, current, reason)

    def reset_observation(self):
        self.early_signal_count = 0
        self.downscale_started = None

    def _available_scale_up(self, now):
        while (
            self.scale_up_events
            and now - self.scale_up_events[0] >= self.scale_up_window_seconds
        ):
            self.scale_up_events.popleft()
        return self.max_scale_up_pods - len(self.scale_up_events)

    def decide(
        self,
        current_replicas,
        recommendations,
        now,
        *,
        scale_in_progress=False,
        capacity_blocked=False,
    ):
        if (
            isinstance(current_replicas, bool)
            or not isinstance(current_replicas, int)
            or not self.min_replicas <= current_replicas <= self.max_replicas
        ):
            raise ValueError("Current replicas are outside configured bounds.")
        try:
            now = float(now)
        except (TypeError, ValueError):
            raise ValueError("Decision timestamp must be finite.") from None
        if not math.isfinite(now):
            raise ValueError("Decision timestamp must be finite.")
        if not isinstance(scale_in_progress, bool) or not isinstance(
            capacity_blocked, bool
        ):
            raise ValueError("Capacity state flags must be booleans.")

        try:
            raw_30s = recommendations["30s"]
            raw_60s = recommendations["60s"]
            target_30s = int(raw_30s)
            target_60s = int(raw_60s)
        except (KeyError, TypeError, ValueError, OverflowError):
            raise ValueError("Both 30s and 60s replica recommendations are required.") from None
        if (
            isinstance(raw_30s, bool)
            or isinstance(raw_60s, bool)
            or target_30s != raw_30s
            or target_60s != raw_60s
        ):
            raise ValueError("Predicted replica counts must be integers.")
        if not (
            self.min_replicas <= target_30s <= self.max_replicas
            and self.min_replicas <= target_60s <= self.max_replicas
        ):
            raise ValueError("Predicted replicas are outside configured bounds.")

        if capacity_blocked:
            self.reset_observation()
            return self._hold(
                current_replicas,
                "unschedulable pods; waiting for cluster capacity",
            )

        if target_30s > current_replicas:
            self.downscale_started = None
            self.early_signal_count = 0
            capacity = self._available_scale_up(now)
            if capacity < 1:
                return self._hold(current_replicas, "scale-up rate limit")
            desired = min(
                target_30s,
                current_replicas + capacity,
                self.max_replicas,
            )
            return ScalingDecision(
                "scale_up",
                current_replicas,
                desired,
                "30s CPU forecast exceeds current capacity",
            )

        if target_60s > current_replicas:
            self.downscale_started = None
            self.early_signal_count += 1
            if self.early_signal_count < self.early_signal_confirmations:
                return self._hold(
                    current_replicas,
                    "confirming sustained 60s prewarm signal",
                )
            self.early_signal_count = 0
            capacity = self._available_scale_up(now)
            if capacity < 1:
                return self._hold(current_replicas, "scale-up rate limit")
            return ScalingDecision(
                "scale_up",
                current_replicas,
                current_replicas + 1,
                "sustained 60s forecast; prewarm one replica",
            )

        if scale_in_progress:
            self.downscale_started = None
            self.early_signal_count = 0
            return self._hold(
                current_replicas,
                "waiting for desired replicas to become available",
            )

        self.early_signal_count = 0
        if target_30s < current_replicas and target_60s < current_replicas:
            if self.downscale_started is None:
                self.downscale_started = now
            if now - self.downscale_started < self.downscale_stabilization_seconds:
                return self._hold(current_replicas, "downscale stabilization")
            if (
                self.last_scale_time is not None
                and now - self.last_scale_time < self.downscale_stabilization_seconds
            ):
                return self._hold(current_replicas, "scale action cooldown")
            if current_replicas > self.min_replicas:
                return ScalingDecision(
                    "scale_down",
                    current_replicas,
                    current_replicas - 1,
                    "both horizons remain below current capacity",
                )
        self.downscale_started = None
        if (
            current_replicas == self.max_replicas
            and max(target_30s, target_60s) == self.max_replicas
        ):
            return self._hold(current_replicas, "maximum replica bound reached")
        return self._hold(current_replicas, "no sustained scaling signal")

    def decide_no_ready_replicas(self, desired_replicas):
        if (
            isinstance(desired_replicas, bool)
            or not isinstance(desired_replicas, int)
            or not 0 <= desired_replicas <= self.max_replicas
        ):
            raise ValueError("Desired replicas are outside configured bounds.")
        self.reset_observation()
        if desired_replicas < self.min_replicas:
            return ScalingDecision(
                "scale_up",
                desired_replicas,
                self.min_replicas,
                "restore minimum replicas when none are ready",
            )
        return self._hold(
            desired_replicas,
            "no ready replicas; preserving desired replica count",
        )

    def record_scale_action(self, decision, now):
        if decision.action not in {"scale_up", "scale_down"}:
            raise ValueError("Only scale decisions can be recorded.")
        try:
            now = float(now)
        except (TypeError, ValueError):
            raise ValueError("Scale action timestamp must be finite.") from None
        if not math.isfinite(now):
            raise ValueError("Scale action timestamp must be finite.")
        if decision.desired_replicas == decision.current_replicas:
            raise ValueError("Scale action must change the replica count.")
        self.last_scale_time = now
        if decision.action == "scale_up":
            for _ in range(decision.desired_replicas - decision.current_replicas):
                self.scale_up_events.append(now)
        self.downscale_started = None
        self.early_signal_count = 0
