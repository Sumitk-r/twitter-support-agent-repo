from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


TRUE_VALUES = {"true", "1", "yes", "y", "t"}


def parse_bool(value: object) -> bool:
    return str(value).strip().lower() in TRUE_VALUES


def load_predictions(path: str | Path) -> pd.DataFrame:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def accuracy_score(y_true: list[Any] | pd.Series, y_pred: list[Any] | pd.Series) -> float:
    true = list(y_true)
    pred = list(y_pred)
    if not true:
        return 0.0
    return sum(1 for a, b in zip(true, pred) if a == b) / len(true)


def _precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return precision, recall, f1


def classification_report_dict(
    y_true: list[str] | pd.Series,
    y_pred: list[str] | pd.Series,
    labels: list[str],
) -> dict[str, Any]:
    true = list(y_true)
    pred = list(y_pred)
    report: dict[str, Any] = {}
    f1s = []
    weighted_precision = 0.0
    weighted_recall = 0.0
    weighted_f1 = 0.0
    total = len(true)
    for label in labels:
        tp = sum(1 for a, b in zip(true, pred) if a == label and b == label)
        fp = sum(1 for a, b in zip(true, pred) if a != label and b == label)
        fn = sum(1 for a, b in zip(true, pred) if a == label and b != label)
        support = sum(1 for a in true if a == label)
        precision, recall, f1 = _precision_recall_f1(tp, fp, fn)
        f1s.append(f1)
        weighted_precision += precision * support
        weighted_recall += recall * support
        weighted_f1 += f1 * support
        report[label] = {
            "precision": precision,
            "recall": recall,
            "f1-score": f1,
            "support": support,
        }
    report["accuracy"] = accuracy_score(true, pred)
    report["macro avg"] = {
        "precision": sum(report[label]["precision"] for label in labels) / len(labels) if labels else 0.0,
        "recall": sum(report[label]["recall"] for label in labels) / len(labels) if labels else 0.0,
        "f1-score": sum(f1s) / len(f1s) if f1s else 0.0,
        "support": total,
    }
    report["weighted avg"] = {
        "precision": weighted_precision / total if total else 0.0,
        "recall": weighted_recall / total if total else 0.0,
        "f1-score": weighted_f1 / total if total else 0.0,
        "support": total,
    }
    return report


def macro_f1_score(y_true: list[str] | pd.Series, y_pred: list[str] | pd.Series) -> float:
    labels = sorted(set(map(str, y_true)) | set(map(str, y_pred)))
    report = classification_report_dict(list(map(str, y_true)), list(map(str, y_pred)), labels)
    return float(report["macro avg"]["f1-score"])


def confusion_matrix_list(
    y_true: list[str] | pd.Series,
    y_pred: list[str] | pd.Series,
    labels: list[str],
) -> list[list[int]]:
    true = list(y_true)
    pred = list(y_pred)
    return [
        [sum(1 for a, b in zip(true, pred) if a == row_label and b == col_label) for col_label in labels]
        for row_label in labels
    ]


def binary_precision_recall_f1(
    y_true: list[bool] | pd.Series,
    y_pred: list[bool] | pd.Series,
) -> tuple[float, float, float]:
    true = list(y_true)
    pred = list(y_pred)
    tp = sum(1 for a, b in zip(true, pred) if a is True and b is True)
    fp = sum(1 for a, b in zip(true, pred) if a is False and b is True)
    fn = sum(1 for a, b in zip(true, pred) if a is True and b is False)
    return _precision_recall_f1(tp, fp, fn)


def cohen_kappa_score(y_true: list[bool] | pd.Series, y_pred: list[bool] | pd.Series) -> float:
    true = list(y_true)
    pred = list(y_pred)
    n = len(true)
    if n == 0:
        return 0.0
    observed = accuracy_score(true, pred)
    true_pos = sum(1 for value in true if value is True) / n
    true_neg = 1 - true_pos
    pred_pos = sum(1 for value in pred if value is True) / n
    pred_neg = 1 - pred_pos
    expected = (true_pos * pred_pos) + (true_neg * pred_neg)
    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1 - expected)


def evaluate_predictions(gold: pd.DataFrame, pred: pd.DataFrame) -> dict[str, Any]:
    if "example_id" in gold.columns and "example_id" in pred.columns:
        merged = gold.merge(pred, on="example_id", how="inner", suffixes=("_gold", "_pred"))
    else:
        merged = gold.merge(pred, on="customer_text", how="inner", suffixes=("_gold", "_pred"))

    metrics: dict[str, Any] = {
        "n_gold": int(len(gold)),
        "n_predictions": int(len(pred)),
        "n_joined": int(len(merged)),
    }
    if merged.empty:
        metrics["error"] = "No overlapping examples between gold and predictions."
        return metrics

    if "gold_intent" in merged.columns:
        valid = merged["gold_intent"].fillna("").astype(str).str.len() > 0
        if valid.any():
            y_true = merged.loc[valid, "gold_intent"].astype(str)
            y_pred = merged.loc[valid, "pred_intent"].astype(str)
            labels = sorted(set(y_true) | set(y_pred))
            metrics["intent"] = {
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "macro_f1": float(macro_f1_score(y_true, y_pred)),
                "classification_report": classification_report_dict(y_true, y_pred, labels),
                "confusion_matrix": {
                    "labels": labels,
                    "matrix": confusion_matrix_list(y_true, y_pred, labels),
                },
            }
            majority = y_true.value_counts().idxmax()
            majority_pred = [majority] * len(y_true)
            metrics["baselines"] = {
                "majority_intent": {
                    "label": str(majority),
                    "accuracy": float(accuracy_score(y_true, majority_pred)),
                    "macro_f1": float(macro_f1_score(y_true, majority_pred)),
                }
            }

    if "gold_escalate" in merged.columns:
        valid = merged["gold_escalate"].fillna("").astype(str).str.len() > 0
        if valid.any():
            y_true_bool = merged.loc[valid, "gold_escalate"].map(parse_bool)
            y_pred_bool = merged.loc[valid, "pred_escalate"].map(parse_bool)
            precision, recall, f1 = binary_precision_recall_f1(y_true_bool, y_pred_bool)
            false_negatives = int(((y_true_bool == True) & (y_pred_bool == False)).sum())
            metrics["escalation"] = {
                "accuracy": float(accuracy_score(y_true_bool, y_pred_bool)),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "false_negatives": false_negatives,
            }

    if {"human_reply_acceptable", "judge_acceptable"}.issubset(merged.columns):
        valid = (
            merged["human_reply_acceptable"].fillna("").astype(str).str.len() > 0
        ) & (merged["judge_acceptable"].fillna("").astype(str).str.len() > 0)
        if valid.any():
            human = merged.loc[valid, "human_reply_acceptable"].map(parse_bool)
            judge = merged.loc[valid, "judge_acceptable"].map(parse_bool)
            metrics["judge_human_agreement"] = {
                "n": int(valid.sum()),
                "agreement": float(accuracy_score(human, judge)),
                "cohen_kappa": float(cohen_kappa_score(human, judge)),
            }

    return metrics
