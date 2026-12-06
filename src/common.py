"""Shared helpers used by every notebook.

Every technique in this project must see the SAME data, the SAME train/test split and the
SAME metrics, otherwise the comparison table is meaningless. Keeping that logic here (instead
of copy-pasting it into six notebooks, as the original Module Labs did) guarantees it.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
PRED_DIR = RESULTS_DIR / "predictions"
FIG_DIR = RESULTS_DIR / "figures"
for _d in (DATA_DIR, METRICS_DIR, PRED_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- dataset constants
# zeroshot/twitter-financial-news-sentiment, "train" file (the only split used all term).
DATA_URL = "hf://datasets/zeroshot/twitter-financial-news-sentiment/sent_train.csv"
LABEL_NAMES = ["bearish", "bullish", "neutral"]   # label ids 0, 1, 2
LABELS = [0, 1, 2]

# The split used since Module Lab 1. NOT stratified -- kept exactly as in the labs so every
# number stays comparable with the submitted labs (stratification is listed as future work).
SEED = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.1   # carved out of the TRAINING set only, for early stopping / model selection


def set_seed(seed: int = SEED) -> None:
    """Seed python, numpy and (if imported) TensorFlow / PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def load_dataset() -> pd.DataFrame:
    """Download once from the Hugging Face Hub, then read the local copy."""
    local = DATA_DIR / "sent_train.csv"
    if not local.exists():
        pd.read_csv(DATA_URL).to_csv(local, index=False)
    return pd.read_csv(local)


def get_split():
    """Return X_train, X_test, y_train, y_test (lists) -- identical to every Module Lab."""
    df = load_dataset()
    return train_test_split(df["text"].tolist(), df["label"].tolist(),
                            test_size=TEST_SIZE, random_state=SEED)


def get_train_val_split(X_train, y_train, val_size: float = VAL_SIZE):
    """Stratified validation split from the TRAINING data. The test set is never used for
    early stopping or model selection (Module Lab 5 originally did, which leaks test info)."""
    return train_test_split(X_train, y_train, test_size=val_size,
                            random_state=SEED, stratify=y_train)


# ---------------------------------------------------------------- evaluation
def evaluate(y_true, y_pred) -> dict:
    """All metrics reported in the final table. Macro-F1 is the headline metric because the
    data are imbalanced (66% neutral). Predictions of -1 (an LLM answer that could not be
    parsed into a class) simply count as wrong."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    per_class = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        **{f"f1_{n}": float(v) for n, v in zip(LABEL_NAMES, per_class)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "n_eval": int(len(y_true)),
    }


def print_metrics(name: str, m: dict) -> None:
    print(f"{name:<38} acc={m['accuracy']:.3f}  macroF1={m['macro_f1']:.3f}  "
          f"weightedF1={m['weighted_f1']:.3f}  (n={m['n_eval']})")


def save_result(key: str, display_name: str, family: str, lab: str, y_true, y_pred,
                notes: str = "", extra: dict | None = None) -> dict:
    """Evaluate, print, and write results/metrics/<key>.json + results/predictions/<key>.npy.
    The final comparison notebook (08) only reads these files."""
    m = evaluate(y_true, y_pred)
    record = {"key": key, "model": display_name, "family": family, "lab": lab,
              "notes": notes, **m, **(extra or {})}
    with open(METRICS_DIR / f"{key}.json", "w") as f:
        json.dump(record, f, indent=2)
    np.save(PRED_DIR / f"{key}.npy", np.asarray(y_pred))
    print_metrics(display_name, m)
    return record
