"""Telemetry collection and explicitly gated scale writes for V5."""

from __future__ import annotations

import os
from typing import Any

import requests
from kubernetes import client, config


PROMETHEUS_URL = os.getenv(
    "PROMETHEUS_URL",
    "http://127.0.0.1:30090",
)

NAMESPACE = os.getenv("K8S_NAMESPACE", "default")
DEPLOYMENT = os.getenv(
    "K8S_DEPLOYMENT",
    "predictive-autoscaler-app",
)
POD_SELECTOR = os.getenv(
    "K8S_POD_SELECTOR",
    "app=predictive-autoscaler-app",
)

REQUEST_TIMEOUT_SECONDS = 5


def load_kubernetes_clients():
    """Load local kubeconfig, falling back to in-cluster configuration."""
    try:
        config.load_kube_config()
    except config.ConfigException:
        config.load_incluster_config()

    return (
        client.CoreV1Api(),
        client.AppsV1Api(),
        client.CustomObjectsApi(),
    )


def parse_cpu_quantity(value: str) -> float:
    """Convert Kubernetes CPU quantity to millicores."""
    value = str(value)

    if value.endswith("n"):
        return float(value[:-1]) / 1_000_000

    if value.endswith("u"):
        return float(value[:-1]) / 1_000

    if value.endswith("m"):
        return float(value[:-1])

    return float(value) * 1000


def parse_memory_quantity(value: str) -> float:
    """Convert Kubernetes memory quantity to MiB."""
    value = str(value)

    units = {
        "Ki": 1 / 1024,
        "Mi": 1,
        "Gi": 1024,
        "Ti": 1024 * 1024,
        "K": 1000 / (1024 * 1024),
        "M": 1_000_000 / (1024 * 1024),
        "G": 1_000_000_000 / (1024 * 1024),
    }

    for suffix, multiplier in units.items():
        if value.endswith(suffix):
            return float(value[:-len(suffix)]) * multiplier

    return float(value) / (1024 * 1024)


class TelemetryClient:
    """Collect target telemetry and perform explicitly gated V5 scale writes."""

    def __init__(self):
        self.core_api, self.apps_api, self.custom_api = (
            load_kubernetes_clients()
        )
        self.session = requests.Session()
        self.namespace = NAMESPACE
        self.deployment = DEPLOYMENT
        self.pod_selector = POD_SELECTOR
        self.prometheus_url = PROMETHEUS_URL

    def prometheus_query(self, expression: str) -> float | None:
        response = self.session.get(
            f"{self.prometheus_url}/api/v1/query",
            params={"query": expression},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()

        payload = response.json()

        if payload.get("status") != "success":
            raise RuntimeError(f"Prometheus query failed: {payload}")

        results = payload.get("data", {}).get("result", [])

        if not results:
            return None

        value = float(results[0]["value"][1])

        if value != value or value in (float("inf"), float("-inf")):
            return None

        return value

    def get_request_metrics(self) -> dict[str, float | None]:
        scrape_up = self.prometheus_query(
            'max(up{job="predictive-autoscaler"})'
        )
        if scrape_up is None or scrape_up < 1:
            raise RuntimeError("No application Prometheus scrape is available.")

        rps = self.prometheus_query(
            'sum(rate(http_requests_total{endpoint="work"}[1m])) or vector(0)'
        )

        avg_latency_seconds = self.prometheus_query(
            'sum(rate(http_request_duration_seconds_sum'
            '{endpoint="work"}[1m]))'
            ' / '
            'sum(rate(http_request_duration_seconds_count'
            '{endpoint="work"}[1m])) or vector(0)'
        )

        p95_latency_seconds = self.prometheus_query(
            'histogram_quantile(0.95, '
            'sum by (le) (rate(http_request_duration_seconds_bucket'
            '{endpoint="work"}[1m]))) or vector(0)'
        )

        return {
            "work_rps": rps,
            "work_avg_latency_ms": (
                avg_latency_seconds * 1000
                if avg_latency_seconds is not None
                else None
            ),
            "work_p95_latency_ms": (
                p95_latency_seconds * 1000
                if p95_latency_seconds is not None
                else None
            ),
        }

    def get_application_resources(self) -> dict[str, float]:
        metrics = self.custom_api.list_namespaced_custom_object(
            group="metrics.k8s.io",
            version="v1beta1",
            namespace=self.namespace,
            plural="pods",
        )

        matching_pods = [
            pod for pod in metrics.get("items", [])
            if all(
                pod.get("metadata", {}).get("labels", {}).get(key) == value
                for key, value in (
                    item.split("=", 1)
                    for item in self.pod_selector.split(",")
                )
            )
        ]

        if not matching_pods:
            raise RuntimeError(
                f"No pod metrics found for selector {self.pod_selector}"
            )

        cpu_millicores = 0.0
        memory_mib = 0.0

        for pod in matching_pods:
            for container in pod.get("containers", []):
                usage = container.get("usage", {})
                cpu_millicores += parse_cpu_quantity(usage["cpu"])
                memory_mib += parse_memory_quantity(usage["memory"])

        return {
            "app_cpu_millicores": cpu_millicores,
            "app_memory_mib": memory_mib,
        }

    def get_deployment_state(self) -> dict[str, Any]:
        deployment = self.apps_api.read_namespaced_deployment(
            name=self.deployment,
            namespace=self.namespace,
        )
        desired = deployment.spec.replicas
        if (
            isinstance(desired, bool)
            or not isinstance(desired, int)
            or desired < 0
        ):
            raise RuntimeError(
                f"Deployment {self.deployment} has invalid desired replicas: {desired}"
            )

        status = deployment.status
        ready = int(getattr(status, "ready_replicas", 0) or 0)
        available = int(getattr(status, "available_replicas", 0) or 0)
        pod_list = self.core_api.list_namespaced_pod(
            namespace=self.namespace,
            label_selector=self.pod_selector,
        )
        unschedulable_pods = []
        for pod in pod_list.items:
            pod_status = getattr(pod, "status", None)
            for condition in getattr(pod_status, "conditions", None) or []:
                if (
                    condition.type == "PodScheduled"
                    and condition.status == "False"
                    and condition.reason == "Unschedulable"
                ):
                    unschedulable_pods.append(pod.metadata.name)
                    break

        return {
            "desired_replicas": desired,
            "ready_replicas": ready,
            "available_replicas": available,
            "unschedulable_pods": unschedulable_pods,
        }

    def ensure_v5_owns_scaling(self) -> None:
        hpas = self.custom_api.list_namespaced_custom_object(
            group="autoscaling",
            version="v2",
            namespace=self.namespace,
            plural="horizontalpodautoscalers",
        )
        conflicts = [
            item.get("metadata", {}).get("name", "<unnamed>")
            for item in hpas.get("items", [])
            if item.get("spec", {}).get("scaleTargetRef", {}).get("kind")
            == "Deployment"
            and item.get("spec", {}).get("scaleTargetRef", {}).get("name")
            == self.deployment
        ]
        if conflicts:
            raise RuntimeError(
                "V5 scale writes are blocked because HPA(s) still target "
                f"{self.namespace}/{self.deployment}: {', '.join(conflicts)}"
            )

    def scale_deployment(
        self,
        replicas: int,
        min_replicas: int,
        max_replicas: int,
    ) -> None:
        if isinstance(replicas, bool) or not isinstance(replicas, int):
            raise ValueError("Replica target must be an integer.")
        if not min_replicas <= replicas <= max_replicas:
            raise ValueError("Replica target is outside V5 policy bounds.")

        self.ensure_v5_owns_scaling()
        self.apps_api.patch_namespaced_deployment_scale(
            name=self.deployment,
            namespace=self.namespace,
            body={"spec": {"replicas": replicas}},
            field_manager="v5-predictive-autoscaler",
        )

    def collect(self) -> dict[str, Any]:
        """Collect one timestamped telemetry sample."""
        state = self.get_deployment_state()
        if state["ready_replicas"] == 0:
            return {
                **state,
                "telemetry_available": False,
            }

        resources = self.get_application_resources()
        request_metrics = self.get_request_metrics()

        sample = {
            **resources,
            **request_metrics,
            **state,
            "telemetry_available": True,
        }

        missing = [
            name for name, value in sample.items()
            if value is None
        ]

        if missing:
            raise RuntimeError(
                "Telemetry incomplete. Missing metrics: "
                + ", ".join(missing)
            )

        return sample
