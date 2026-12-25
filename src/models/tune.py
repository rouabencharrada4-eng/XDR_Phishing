"""Step 4: light XGBoost tuning and decision-threshold choice.

1. Tuning: a small random search scored by 5-fold cross-validation on the TRAIN pages only.
2. Threshold: the best model is fit on train, then the threshold is chosen on VAL as the highest
   one that still catches at least TARGET_RECALL of phishing pages (fewest false alarms).
The TEST pages are not touched here.

    python -m src.models.tune
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import ParameterSampler, StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

from src.models.phishing import PROCESSED, SEED, evaluate, feature_columns, get_xy, load_data, save_model

TARGET_RECALL = 0.95
N_CANDIDATES = 20
SEARCH_SPACE = {
    "n_estimators": [300, 500, 800, 1200],
    "max_depth": [4, 5, 6, 8, 10],
    "learning_rate": [0.02, 0.03, 0.05, 0.08, 0.1],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.5, 0.6, 0.8, 1.0],
    "min_child_weight": [1, 2, 5],
    "gamma": [0, 0.5, 1],
}
DEFAULTS = {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.1, "subsample": 0.9, "colsample_bytree": 0.9}


def xgb(**params) -> XGBClassifier:
    return XGBClassifier(eval_metric="logloss", n_jobs=-1, random_state=SEED, **params)


def tune(X, y) -> tuple[dict, list]:
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    candidates = [DEFAULTS] + list(ParameterSampler(SEARCH_SPACE, N_CANDIDATES, random_state=SEED))
    scores = []
    for i, p in enumerate(candidates):
        s = cross_val_score(xgb(**p), X, y, cv=cv, scoring="roc_auc").mean()
        scores.append((s, p))
        print(f"[{i:2d}] cv auc {s:.4f}  {p}")
    scores.sort(key=lambda t: -t[0])
    return scores[0][1], scores


def choose_threshold(y, proba, target=TARGET_RECALL) -> float:
    """Highest threshold whose recall on these pages is >= target."""
    best = 0.0
    for t in np.unique(proba):
        if (proba[y == 1] >= t).mean() >= target:
            best = max(best, t)
    return float(best)


def main():
    d = load_data()
    cols = feature_columns(d)
    X_tr, y_tr = get_xy(d, "train", cols)
    X_va, y_va = get_xy(d, "val", cols)

    best, scores = tune(X_tr, y_tr)
    print(f"\ndefaults cv auc {scores_of(scores, DEFAULTS):.4f} | best cv auc {scores[0][0]:.4f}\nbest params {best}")

    model = xgb(**best).fit(X_tr, y_tr)
    proba = model.predict_proba(X_va)[:, 1]
    thr = choose_threshold(y_va.values, proba)
    for label, t in (("threshold 0.50", 0.5), (f"threshold {thr:.3f}", thr)):
        r = evaluate(model, X_va, y_va, t)
        tn, fp, fn, tp = confusion_matrix(y_va, proba >= t).ravel()
        print(f"val {label}: recall {r['recall']:.3f} | precision {r['precision']:.3f} | "
              f"false-alarm rate {fp / (fp + tn):.3f} | accuracy {r['accuracy']:.3f} | "
              f"missed {fn} | false alarms {fp} of {fp + tn} benign")

    path = save_model(model, cols, thr)
    (PROCESSED / "model_config.json").write_text(json.dumps(
        {"params": best, "threshold": thr, "target_recall": TARGET_RECALL, "features": cols}, indent=2))
    print(f"saved {path}")


def scores_of(scores, params) -> float:
    return next(s for s, p in scores if p == params)


if __name__ == "__main__":
    main()
