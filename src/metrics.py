from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support,
    confusion_matrix,
)


@dataclass
class CostParams:
    inspection_cost: float = 500.0        # FP
    planned_repair_cost: float = 7000.0   # TP
    failure_cost: float = 25000.0         # FN


def confusion_from_probs(y_true: np.ndarray, y_prob: np.ndarray, threshold: float):
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return tp, fp, tn, fn, y_pred


def total_cost(tp: int, fp: int, tn: int, fn: int, cost: CostParams) -> float:
    # TN cost is 0 by design
    return (fp * cost.inspection_cost) + (tp * cost.planned_repair_cost) + (fn * cost.failure_cost)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    cost: CostParams,
    prefix: str = "",
) -> tuple[dict, pd.DataFrame]:
    """
    Returns:
      metrics dict + confusion matrix dataframe
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    tp, fp, tn, fn, y_pred = confusion_from_probs(y_true, y_prob, threshold)

    metrics = {}
    if len(np.unique(y_true)) > 1:
        metrics[f"{prefix}roc_auc"] = float(roc_auc_score(y_true, y_prob))
        metrics[f"{prefix}average_precision"] = float(average_precision_score(y_true, y_prob))
    else:
        metrics[f"{prefix}roc_auc"] = float("nan")
        metrics[f"{prefix}average_precision"] = float("nan")

    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    metrics.update({
        f"{prefix}threshold": float(threshold),
        f"{prefix}precision": float(prec),
        f"{prefix}recall": float(rec),
        f"{prefix}f1": float(f1),
        f"{prefix}tp": tp,
        f"{prefix}fp": fp,
        f"{prefix}tn": tn,
        f"{prefix}fn": fn,
        f"{prefix}total_cost": float(total_cost(tp, fp, tn, fn, cost)),
        f"{prefix}avg_cost_per_row": float(total_cost(tp, fp, tn, fn, cost) / max(1, len(y_true))),
        f"{prefix}inspection_cost": float(cost.inspection_cost),
        f"{prefix}planned_repair_cost": float(cost.planned_repair_cost),
        f"{prefix}failure_cost": float(cost.failure_cost),
        f"{prefix}n": int(len(y_true)),
        f"{prefix}pos_rate": float(y_true.mean()) if len(y_true) else float("nan"),
    })

    cm = confusion_matrix(y_true, y_pred)
    cm_df = pd.DataFrame(cm, index=["true_0", "true_1"], columns=["pred_0", "pred_1"])
    return metrics, cm_df
