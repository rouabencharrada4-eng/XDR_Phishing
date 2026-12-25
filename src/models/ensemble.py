"""Step 7: ensembles compared with XGBoost alone.

Candidates
- XGBoost alone (tuned settings from model_config.json): the reference.
- Soft voting: average of Random Forest and XGBoost probabilities.
- Stacking: a logistic regression learns how to weigh Random Forest and XGBoost.
- Stacking + Autoencoder: the same, with the Autoencoder's anomaly score as a third input.

Stacking is trained on out-of-fold predictions (5-fold on TRAIN), so the combiner never sees a
score a base model made on pages it was trained on. For the Autoencoder, each fold trains a fresh
Autoencoder on the benign pages of the other folds only.

Comparison on VAL, all candidates treated the same way: ROC-AUC, recall at 2% false alarms, and
the false-alarm rate at the threshold that catches 95% of phishing. TEST is not touched.

    python -m src.models.ensemble
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.models.phishing import PROCESSED, SEED, feature_columns, get_xy, load_data
from src.models.tune import TARGET_RECALL, choose_threshold
from src.models.unsupervised import AutoencoderDetector

ENSEMBLE_PATH = PROCESSED / "ensemble.joblib"


def base_models(params: dict) -> dict:
    return {
        "rf": lambda: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED),
        "xgb": lambda: XGBClassifier(eval_metric="logloss", n_jobs=-1, random_state=SEED, **params),
    }


def ae_feature(ae, X):
    return np.log(ae.score(X) + 1e-6)


def val_report(name, y, p):
    fpr, tpr, _ = roc_curve(y, p)
    thr = choose_threshold(y, p, TARGET_RECALL)
    flag = p >= thr
    return {"candidate": name, "roc_auc": roc_auc_score(y, p),
            "recall_at_2pct_fpr": float(np.interp(0.02, fpr, tpr)),
            "recall_at_thr": flag[y == 1].mean(), "false_alarm_rate_at_95pct_recall": flag[y == 0].mean(),
            "false_alarms": int(flag[y == 0].sum()), "missed": int((~flag[y == 1]).sum())}


def main():
    params = json.loads((PROCESSED / "model_config.json").read_text())["params"]
    d = load_data()
    cols = feature_columns(d)
    X_tr, y_tr = get_xy(d, "train", cols)
    X_va, y_va = get_xy(d, "val", cols)
    y_tr, y_va = y_tr.values, y_va.values
    makers = base_models(params)

    # out-of-fold scores on TRAIN for the stacking combiner
    oof = {k: np.zeros(len(y_tr)) for k in ("rf", "xgb", "ae")}
    for i, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_tr, y_tr)):
        for k, make in makers.items():
            oof[k][b] = make().fit(X_tr.iloc[a], y_tr[a]).predict_proba(X_tr.iloc[b])[:, 1]
        ae = AutoencoderDetector().fit(X_tr.iloc[a][y_tr[a] == 0])
        oof["ae"][b] = ae_feature(ae, X_tr.iloc[b])
        print(f"fold {i + 1}/5 done")

    # base models on all TRAIN pages, scored on VAL
    fitted = {k: make().fit(X_tr, y_tr) for k, make in makers.items()}
    ae_full = joblib.load(PROCESSED / "autoencoder.joblib")  # step 6: benign TRAIN pages only
    val = {k: m.predict_proba(X_va)[:, 1] for k, m in fitted.items()}
    val["ae"] = ae_feature(ae_full, X_va)

    stack = LogisticRegression(max_iter=1000).fit(np.c_[oof["rf"], oof["xgb"]], y_tr)
    stack_ae = LogisticRegression(max_iter=1000).fit(np.c_[oof["rf"], oof["xgb"], oof["ae"]], y_tr)
    cands = {
        "XGBoost alone": val["xgb"],
        "Random Forest alone": val["rf"],
        "Soft voting (RF + XGB)": (val["rf"] + val["xgb"]) / 2,
        "Stacking (RF + XGB)": stack.predict_proba(np.c_[val["rf"], val["xgb"]])[:, 1],
        "Stacking + Autoencoder": stack_ae.predict_proba(np.c_[val["rf"], val["xgb"], val["ae"]])[:, 1],
    }
    res = pd.DataFrame([val_report(n, y_va, p) for n, p in cands.items()])
    print(res.round(4).to_string(index=False))
    print("stacking weights (rf, xgb):", stack.coef_.round(2).tolist(),
          "| with autoencoder (rf, xgb, ae):", stack_ae.coef_.round(2).tolist())

    ref = res.set_index("candidate").loc["XGBoost alone"]
    best = res.sort_values(["false_alarm_rate_at_95pct_recall", "roc_auc"], ascending=[True, False]).iloc[0]
    clear_win = (best.candidate != "XGBoost alone"
                 and best.false_alarms <= ref.false_alarms - 10 and best.roc_auc >= ref.roc_auc)
    if clear_win:
        joblib.dump({"name": best.candidate, "rf": fitted["rf"], "xgb": fitted["xgb"], "ae": ae_full,
                     "stack": stack, "stack_ae": stack_ae, "features": cols}, ENSEMBLE_PATH)
        print(f"decision: keep {best.candidate} -> {ENSEMBLE_PATH}")
    else:
        print("decision: no ensemble clearly beats XGBoost alone (needs at least 10 fewer false alarms "
              "at 95% recall and no lower ROC-AUC); keep XGBoost alone")


if __name__ == "__main__":
    main()
