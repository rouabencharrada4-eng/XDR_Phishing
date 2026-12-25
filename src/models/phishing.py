"""Phishing web-page detection: baselines on the clean data and the frozen split.

Data: data/processed/html_clean.csv (built by clean_dataset.py), split from
data/processed/split.csv (built by make_split.py). Label 1 = phishing, 0 = benign.
Dataset: CIC/UNB HTML pages, CC BY-NC 4.0 (non-commercial research; cite the authors).

Rule: everything is chosen on "val". The "test" rows are scored only once, at the end,
through evaluate_on_test().
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
CLEAN = PROCESSED / "html_clean.csv"
SPLIT = PROCESSED / "split.csv"
EXTRA = PROCESSED / "html_extra.csv"
MODEL_PATH = PROCESSED / "phishing_html_model.joblib"
SEED = 42
NON_FEATURES = ("source", "label", "split")


def load_data(extra: bool = True) -> pd.DataFrame:
    """Clean data with a `split` column (train / val / test) from the frozen split.
    extra=True adds the 27 x_ features from html_extra_features.py."""
    d = pd.read_csv(CLEAN)
    if extra:
        d = d.merge(pd.read_csv(EXTRA), on="source", how="left", validate="one_to_one")
        if d.isna().any().any():
            raise ValueError("Missing extra features: rebuild html_extra.csv")
    s = pd.read_csv(SPLIT, usecols=["source", "split"])
    d = d.merge(s, on="source", how="left", validate="one_to_one")
    if d.split.isna().any():
        raise ValueError("Rows without a split: rebuild split.csv with make_split.py")
    return d


def feature_columns(d: pd.DataFrame) -> list[str]:
    return [c for c in d.columns if c not in NON_FEATURES]


def get_xy(d: pd.DataFrame, part: str, cols: list[str]):
    p = d[d.split == part]
    return p[cols], p.label.astype(int)


def make_models() -> dict:
    return {
        # log1p tames the very skewed counts (page sizes range from bytes to megabytes)
        "LogisticRegression": make_pipeline(FunctionTransformer(np.log1p), StandardScaler(),
                                            LogisticRegression(max_iter=2000)),
        "RandomForest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.9,
                                 colsample_bytree=0.9, eval_metric="logloss", n_jobs=-1,
                                 random_state=SEED),
    }


def evaluate(model, X, y, threshold: float = 0.5) -> dict:
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    fpr, tpr, _ = roc_curve(y, proba)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, proba),
            "recall_at_2pct_fpr": float(np.interp(0.02, fpr, tpr)),
            "missed_phishing": int(fn), "false_alarms": int(fp)}


def run_baselines(extra: bool = True, verbose: bool = True):
    """Fit each model on train and score it on val. Returns (models, results, cols)."""
    d = load_data(extra)
    cols = feature_columns(d)
    X_tr, y_tr = get_xy(d, "train", cols)
    X_va, y_va = get_xy(d, "val", cols)
    models, rows = make_models(), []
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        rows.append({"model": name, **evaluate(m, X_va, y_va)})
    results = pd.DataFrame(rows)
    if verbose:
        print(f"train {len(y_tr)} pages | val {len(y_va)} pages | {len(cols)} features")
        print(results.round(4).to_string(index=False))
    return models, results, cols


def evaluate_on_test(model, cols: list[str], threshold: float = 0.5) -> dict:
    """Final score. Call once, after every choice has been made on val."""
    X_te, y_te = get_xy(load_data(), "test", cols)
    return evaluate(model, X_te, y_te, threshold)


def save_model(model, cols: list[str], threshold: float = 0.5, path: Path = MODEL_PATH) -> Path:
    joblib.dump({"model": model, "features": cols, "threshold": threshold}, path)
    return path


def predict_features(row: dict | pd.DataFrame, model_path: str | Path | None = None):
    """Score pre-extracted page features (same columns as the dataset)."""
    bundle = joblib.load(model_path or MODEL_PATH)
    df = pd.DataFrame([row]) if isinstance(row, dict) else row
    p = bundle["model"].predict_proba(df[bundle["features"]])[:, 1]
    thr = bundle.get("threshold", 0.5)
    return pd.DataFrame({"phishing_probability": p.round(4), "is_phishing": p >= thr})


def predict_html(html: str | bytes, model_path: str | Path | None = None) -> dict:
    """Score raw page HTML: compute the dataset features and the extra features, then classify."""
    from src.models.html_extra_features import extract_extra_features
    from src.models.html_features import extract_features
    res = predict_features({**extract_features(html), **extract_extra_features(html)}, model_path).iloc[0]
    return {"phishing_probability": float(res.phishing_probability), "is_phishing": bool(res.is_phishing)}


if __name__ == "__main__":
    print("== 39 dataset features ==")
    run_baselines(extra=False)
    print("\n== 39 dataset features + 27 extra HTML features ==")
    run_baselines(extra=True)
