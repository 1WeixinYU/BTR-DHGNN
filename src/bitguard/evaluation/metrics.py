"""Metrics that emphasize the rare illicit class."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true: np.ndarray, risk_score: np.ndarray) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    risk_score = np.asarray(risk_score, dtype=np.float64)
    prediction = (risk_score >= 0.5).astype(np.int64)
    values: dict[str, Any] = {
        "n": int(y_true.size),
        "illicit_prevalence": float(y_true.mean()) if y_true.size else float("nan"),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "illicit_precision": float(precision_score(y_true, prediction, zero_division=0)),
        "illicit_recall": float(recall_score(y_true, prediction, zero_division=0)),
        "illicit_f1": float(f1_score(y_true, prediction, zero_division=0)),
        "macro_f1": float(f1_score(y_true, prediction, average="macro", zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, risk_score)),
        "confusion_matrix": confusion_matrix(y_true, prediction, labels=[0, 1]).tolist(),
    }
    values["roc_auc"] = (
        float(roc_auc_score(y_true, risk_score)) if np.unique(y_true).size == 2 else float("nan")
    )
    return values


def compute_timestep_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    labeled = predictions[predictions["label"].isin([0, 1])]
    for time_step, group in labeled.groupby("last_time_step", sort=True):
        if group["label"].nunique() < 2:
            metrics = compute_metrics(group["label"].to_numpy(), group["risk_score"].to_numpy())
        else:
            metrics = compute_metrics(group["label"].to_numpy(), group["risk_score"].to_numpy())
        metrics["last_time_step"] = int(time_step)
        rows.append(metrics)
    return pd.DataFrame(rows)

