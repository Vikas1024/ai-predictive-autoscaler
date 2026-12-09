#!/usr/bin/env python3
"""Train and evaluate the V5 predictive scaling policy."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets" / "processed" / "multi_horizon_v4"
MANIFEST_PATH = DATA_DIR / "multi_horizon_v4_manifest.json"
MODEL_DIR = ROOT / "models" / "multi_horizon" / "v5_run_001"
REPORT_DIR = ROOT / "reports" / "multi_horizon" / "v5_run_001"

HORIZONS = (30, 60)
N_SPLITS = 5
RANDOM_STATE = 42
CPU_REQUEST_MILLICORES = 100.0
TARGET_UTILIZATION_PERCENT = 60.0
TARGET_CPU_PER_REPLICA_MILLICORES = (
    CPU_REQUEST_MILLICORES * TARGET_UTILIZATION_PERCENT / 100.0
)
MIN_REPLICAS = 1
MAX_REPLICAS = 5
BLEND_WEIGHTS = tuple(weight / 20 for weight in range(1, 21))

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


def make_models():
    return {
        "RandomForest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=2,
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=2,
        ),
    }


def replica_counts(cpu_millicores):
    cpu = np.maximum(0.0, np.asarray(cpu_millicores, dtype=float))
    replicas = np.ceil(cpu / TARGET_CPU_PER_REPLICA_MILLICORES)
    return np.clip(replicas, MIN_REPLICAS, MAX_REPLICAS).astype(int)


def decision_metrics(actual_cpu, predicted_cpu):
    actual = replica_counts(actual_cpu)
    predicted = replica_counts(predicted_cpu)
    errors = predicted - actual
    return {
        "replica_mae": float(np.mean(np.abs(errors))),
        "exact_match_rate": float(np.mean(errors == 0)),
        "underprovisioned_samples": int(np.count_nonzero(errors < 0)),
        "overprovisioned_samples": int(np.count_nonzero(errors > 0)),
        "samples": int(len(errors)),
    }


def scale_up_metrics(actual_cpu, predicted_cpu, current_replicas):
    actual_up = replica_counts(actual_cpu) > np.asarray(current_replicas)
    predicted_up = replica_counts(predicted_cpu) > np.asarray(current_replicas)
    true_positive = int(np.count_nonzero(actual_up & predicted_up))
    false_positive = int(np.count_nonzero(~actual_up & predicted_up))
    false_negative = int(np.count_nonzero(actual_up & ~predicted_up))
    true_negative = int(np.count_nonzero(~actual_up & ~predicted_up))
    return {
        "precision": (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        ),
        "recall": (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        ),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
    }


def cpu_metrics(actual, predicted):
    return {
        "mae_millicores": float(mean_absolute_error(actual, predicted)),
        "rmse_millicores": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def select_policy(train, target, oof_predictions):
    persistence = train["app_cpu_millicores"].to_numpy(dtype=float)
    candidates = [{
        "model": "Persistence",
        "model_weight": 1.0,
        "training_oof": decision_metrics(target, persistence),
    }]

    for model_name, predictions in oof_predictions.items():
        predictions = np.maximum(0.0, np.asarray(predictions, dtype=float))
        for weight in BLEND_WEIGHTS:
            blended = (1.0 - weight) * persistence + weight * predictions
            candidates.append({
                "model": model_name,
                "model_weight": weight,
                "training_oof": decision_metrics(target, blended),
            })

    return min(
        candidates,
        key=lambda item: (
            item["training_oof"]["replica_mae"],
            -item["training_oof"]["exact_match_rate"],
            item["model_weight"],
            item["model"],
        ),
    ), candidates


def validate_manifest(manifest):
    if manifest.get("dataset_version") != "v4_multi_horizon":
        raise ValueError("Unexpected source dataset version.")
    if manifest.get("features") != FEATURES:
        raise ValueError("Source feature schema does not match V5.")

    train_trials = set(manifest.get("train_trials", []))
    test_trials = set(manifest.get("test_trials", []))
    if len(train_trials) != 11 or len(test_trials) != 4:
        raise ValueError("Unexpected trial split size.")
    if train_trials & test_trials or len(train_trials | test_trials) != 15:
        raise ValueError("Source manifest has overlapping or missing trials.")
    return train_trials, test_trials


def validate_frame(frame, label, target_name, expected_trials):
    required = FEATURES + [target_name, "trial_id", "profile"]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing columns: {sorted(missing)}")
    if frame[required].isna().any().any():
        raise ValueError(f"{label} contains missing training values.")
    numeric = frame[FEATURES + [target_name]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (numeric < 0).any():
        raise ValueError(f"{label} contains invalid numeric values.")
    if set(frame["trial_id"]) != expected_trials:
        raise ValueError(f"{label} trial membership differs from manifest.")


def evaluate_horizon(horizon, train, test):
    target_name = f"target_cpu_{horizon}s"
    x_train = train[FEATURES]
    y_train = train[target_name].to_numpy(dtype=float)
    groups = train["trial_id"]
    if groups.nunique() < N_SPLITS:
        raise ValueError(f"Insufficient training trials for {horizon}s.")

    oof_predictions = {}
    cv = GroupKFold(n_splits=N_SPLITS)
    for name, model in make_models().items():
        oof_predictions[name] = cross_val_predict(
            model,
            x_train,
            y_train,
            cv=cv,
            groups=groups,
            n_jobs=1,
        )

    selected, candidates = select_policy(train, y_train, oof_predictions)
    current_cpu = test["app_cpu_millicores"].to_numpy(dtype=float)
    actual_cpu = test[target_name].to_numpy(dtype=float)
    model_prediction = current_cpu.copy()
    estimator = None

    if selected["model"] != "Persistence":
        estimator = make_models()[selected["model"]]
        estimator.fit(x_train, y_train)
        model_prediction = np.maximum(
            0.0,
            estimator.predict(test[FEATURES]),
        )

    weight = selected["model_weight"]
    blended_prediction = (1.0 - weight) * current_cpu + weight * model_prediction
    blended_prediction = np.maximum(0.0, blended_prediction)
    persistence_prediction = current_cpu
    current_replicas = test["ready_replicas"].to_numpy(dtype=int)

    prediction_report = test[
        ["trial_id", "profile", "max_users", "elapsed_seconds"]
    ].copy()
    prediction_report["actual_cpu_millicores"] = actual_cpu
    prediction_report["persistence_cpu_millicores"] = persistence_prediction
    prediction_report["v5_cpu_millicores"] = blended_prediction
    prediction_report["actual_replicas"] = replica_counts(actual_cpu)
    prediction_report["persistence_replicas"] = replica_counts(
        persistence_prediction
    )
    prediction_report["v5_replicas"] = replica_counts(blended_prediction)

    result = {
        "horizon_seconds": horizon,
        "selected_policy": selected,
        "candidates": candidates,
        "heldout": {
            "v5_cpu_forecast": cpu_metrics(actual_cpu, blended_prediction),
            "persistence_cpu_forecast": cpu_metrics(
                actual_cpu, persistence_prediction
            ),
            "v5_replica_decisions": decision_metrics(
                actual_cpu, blended_prediction
            ),
            "persistence_replica_decisions": decision_metrics(
                actual_cpu, persistence_prediction
            ),
            "v5_scale_up_detection": scale_up_metrics(
                actual_cpu, blended_prediction, current_replicas
            ),
            "persistence_scale_up_detection": scale_up_metrics(
                actual_cpu, persistence_prediction, current_replicas
            ),
        },
        "estimator": estimator,
        "predictions": prediction_report,
    }
    return result


def main():
    if MODEL_DIR.exists() or REPORT_DIR.exists():
        raise SystemExit(
            "V5 run_001 outputs already exist. Refusing to overwrite."
        )
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {MANIFEST_PATH}")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    train_trials, test_trials = validate_manifest(manifest)
    results = {}

    for horizon in HORIZONS:
        target_name = f"target_cpu_{horizon}s"
        train = pd.read_csv(
            DATA_DIR / f"cpu_prediction_{horizon}s_train.csv"
        )
        test = pd.read_csv(
            DATA_DIR / f"cpu_prediction_{horizon}s_test.csv"
        )
        validate_frame(train, f"{horizon}s training set", target_name, train_trials)
        validate_frame(test, f"{horizon}s test set", target_name, test_trials)
        if set(train["trial_id"]) & set(test["trial_id"]):
            raise ValueError(f"Train/test trial leakage at {horizon}s.")
        results[horizon] = evaluate_horizon(horizon, train, test)

    policy = {
        "version": "v5",
        "policy_version": "v1",
        "dataset_manifest": str(MANIFEST_PATH.relative_to(ROOT)),
        "feature_names": FEATURES,
        "selection_strategy": (
            "Select model and persistence blend by training-only GroupKFold "
            "replica-count MAE. Held-out trials are not used for selection."
        ),
        "cv_strategy": "GroupKFold",
        "cv_splits": N_SPLITS,
        "group_column": "trial_id",
        "target_cpu_per_replica_millicores": (
            TARGET_CPU_PER_REPLICA_MILLICORES
        ),
        "replica_bounds": {
            "minimum": MIN_REPLICAS,
            "maximum": MAX_REPLICAS,
        },
        "horizons": {},
    }
    report = {
        "version": "v5",
        "dataset_manifest": str(MANIFEST_PATH.relative_to(ROOT)),
        "train_trials": sorted(train_trials),
        "test_trials": sorted(test_trials),
        "horizons": {},
    }

    MODEL_DIR.mkdir(parents=True)
    REPORT_DIR.mkdir(parents=True)
    for horizon, result in results.items():
        selected = result["selected_policy"]
        model_entry = {
            key: value
            for key, value in selected.items()
            if key != "training_oof"
        }
        model_entry["training_oof_metrics"] = selected["training_oof"]
        policy["horizons"][f"{horizon}s"] = model_entry

        estimator = result["estimator"]
        if estimator is not None:
            model_path = MODEL_DIR / (
                f"{selected['model'].lower()}_{horizon}s.joblib"
            )
            joblib.dump(estimator, model_path)

        result["predictions"].to_csv(
            REPORT_DIR / f"predictions_{horizon}s.csv",
            index=False,
        )
        report["horizons"][f"{horizon}s"] = {
            "selected_policy": model_entry,
            "heldout": result["heldout"],
            "grouped_cv_candidates": result["candidates"],
        }

    (MODEL_DIR / "policy.json").write_text(
        json.dumps(policy, indent=2),
        encoding="utf-8",
    )
    (REPORT_DIR / "evaluation.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
