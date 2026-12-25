"""Step 8: final evaluation on the TEST pages (used once), as section 4.5 of the spec asks.

Every model is trained on TRAIN only, with all choices made earlier on VAL (XGBoost settings and the
0.153 threshold from tune.py, the 95th-percentile rule for the anomaly detectors). Outputs go to
docs/report/results/:
- comparison table on TEST: accuracy, precision, recall, F1, false-positive rate, ROC-AUC
- confusion matrices and ROC curves (PNG)
- detection time: raw HTML -> features -> score, per page
- robustness: results by page size and by amount of visible text, and on TEST pages that have no
  near-duplicate in TRAIN
- "zero-day" test: phishing imitating a brand the model never saw in training

    python -m src.models.final_eval
"""
from __future__ import annotations

import json
import re
import time
import zipfile

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.models.html_extra_features import extract_extra_features
from src.models.html_features import extract_features
from src.models.phishing import MODEL_PATH, PROCESSED, ROOT, SEED, feature_columns, get_xy, load_data
from src.models.unsupervised import BENIGN_PERCENTILE, AutoencoderDetector

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "docs" / "report" / "results"
PAGES = ROOT / "data" / "raw" / "pages"
BRANDS = {  # phishing imitating these is the "unseen attack" family in the zero-day test
    "Microsoft / Office / Outlook": r"microsoft|office ?365|outlook|onedrive|sharepoint|hotmail",
    "PayPal": r"paypal",
    "Netflix": r"netflix",
    "AT&T": r"at&(?:amp;)?t\b",
    "Facebook / Instagram": r"facebook|instagram",
    "Apple / iCloud": r"apple|icloud|itunes",
    "DocuSign / Adobe": r"docusign|adobe",
}


def metrics(y, score, thr):
    pred = score >= thr
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "false_positive_rate": fp / (fp + tn), "roc_auc": roc_auc_score(y, score),
            "missed": int(fn), "false_alarms": int(fp), "tp": int(tp), "tn": int(tn)}


def read_page(zips, src):
    folder, fn = src.split("/")
    kind = folder.split("-")[0]
    return zips[kind].read(f"{kind}-HTML/{fn}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_data()
    cols = feature_columns(d)
    X_tr, y_tr = get_xy(d, "train", cols)
    X_te, y_te = get_xy(d, "test", cols)
    y = y_te.values
    cfg = json.loads((PROCESSED / "model_config.json").read_text())
    bundle = joblib.load(MODEL_PATH)
    xgb_final, thr = bundle["model"], bundle["threshold"]
    assert bundle["features"] == cols, "saved model features differ from the data"
    print(f"test pages {len(y)} ({int(y.sum())} phishing) | threshold {thr:.3f} chosen on val")

    # ---- 1. comparison of all models on TEST
    sup = {
        "Logistic Regression": make_pipeline(FunctionTransformer(np.log1p), StandardScaler(),
                                             LogisticRegression(max_iter=2000)),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED),
    }
    scores = {}
    for name, m in sup.items():
        scores[name] = m.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    scores["XGBoost (final)"] = xgb_final.predict_proba(X_te)[:, 1]
    scores["Soft voting RF+XGB"] = (scores["Random Forest"] + scores["XGBoost (final)"]) / 2
    rows = [{"model": n, "threshold": 0.5, **metrics(y, s, 0.5)} for n, s in scores.items()]
    rows.append({"model": "XGBoost (final) @ chosen threshold", "threshold": thr,
                 **metrics(y, scores["XGBoost (final)"], thr)})

    benign = X_tr[y_tr == 0]
    ae = joblib.load(PROCESSED / "autoencoder.joblib")
    scores["Autoencoder"] = ae.score(X_te)
    rows.append({"model": "Autoencoder (benign only)", "threshold": ae.threshold,
                 **metrics(y, scores["Autoencoder"], ae.threshold)})
    prep = AutoencoderDetector()
    prep.scaler.fit(np.log1p(np.asarray(benign, dtype=float)))
    iso = IsolationForest(n_estimators=300, random_state=SEED).fit(prep._prep(benign))
    iso_thr = float(np.percentile(-iso.score_samples(prep._prep(benign)), BENIGN_PERCENTILE))
    scores["Isolation Forest"] = -iso.score_samples(prep._prep(X_te))
    rows.append({"model": "Isolation Forest (benign only)", "threshold": iso_thr,
                 **metrics(y, scores["Isolation Forest"], iso_thr)})
    table = pd.DataFrame(rows)
    table.round(4).to_csv(OUT / "test_comparison.csv", index=False)
    print("\n== TEST comparison ==")
    print(table.drop(columns=["tp", "tn"]).round(3).to_string(index=False))

    # ---- 2. figures: confusion matrices and ROC curves
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for a, (title, s, t) in zip(ax, [("Random Forest @0.5", scores["Random Forest"], 0.5),
                                     ("XGBoost @0.5", scores["XGBoost (final)"], 0.5),
                                     (f"XGBoost @{thr:.3f} (final)", scores["XGBoost (final)"], thr)]):
        ConfusionMatrixDisplay(confusion_matrix(y, s >= t), display_labels=["benign", "phishing"]).plot(
            ax=a, colorbar=False, values_format="d")
        a.set_title(title)
    fig.tight_layout(); fig.savefig(OUT / "confusion_matrices.png", dpi=130); plt.close(fig)
    fig, a = plt.subplots(figsize=(6.5, 5.5))
    for n, s in scores.items():
        if n == "Soft voting RF+XGB":
            continue
        fpr, tpr, _ = roc_curve(y, s)
        a.plot(fpr, tpr, label=f"{n} (AUC {roc_auc_score(y, s):.3f})")
    a.plot([0, 1], [0, 1], "k:", lw=1)
    a.set_xlabel("False positive rate"); a.set_ylabel("Recall (true positive rate)")
    a.set_title("ROC curves on test pages"); a.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "roc_curves.png", dpi=130); plt.close(fig)

    # ---- 3. detection time: raw HTML -> 66 features -> XGBoost score (one page at a time)
    zips = {"Malicious": zipfile.ZipFile(PAGES / "Malicious_HTML.zip"),
            "Benign": zipfile.ZipFile(PAGES / "Benign_HTML.zip")}
    test_rows = d[d.split == "test"].reset_index(drop=True)
    sample = test_rows.sample(300, random_state=SEED)
    times, mismatch = [], 0
    for _, r in sample.iterrows():
        html = read_page(zips, r.source)
        t0 = time.perf_counter()
        f = {**extract_features(html), **extract_extra_features(html)}
        p = xgb_final.predict_proba(pd.DataFrame([f])[cols])[0, 1]
        times.append((time.perf_counter() - t0) * 1000)
        ref = xgb_final.predict_proba(r[cols].to_frame().T.astype(float))[0, 1]
        mismatch += abs(p - ref) > 1e-4
    times = np.array(times)
    timing = {"pages": len(times), "median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
              "max_ms": float(times.max()), "score_mismatch_vs_dataset_features": int(mismatch)}
    print(f"\n== detection time (raw HTML -> score, {len(times)} test pages) ==\n"
          f"median {timing['median_ms']:.0f} ms | 95% under {timing['p95_ms']:.0f} ms | max {timing['max_ms']:.0f} ms "
          f"| pages where live extraction gave a different score than the dataset features: {mismatch}")

    # ---- 4. robustness
    s_final = scores["XGBoost (final)"]
    te = test_rows.assign(score=s_final)
    def by(groups, name):
        out = []
        for g, part in te.groupby(groups, observed=True):
            yy, ss = part.label.values, part.score.values
            pred = ss >= thr
            out.append({name: g, "pages": len(part), "phishing_share": yy.mean(),
                        "recall": pred[yy == 1].mean() if (yy == 1).any() else np.nan,
                        "false_positive_rate": pred[yy == 0].mean() if (yy == 0).any() else np.nan,
                        "accuracy": (pred == yy).mean()})
        return pd.DataFrame(out)
    size = by(pd.cut(te.file_size, [0, 2000, 10000, 50000, 1e12], labels=["<2 KB", "2-10 KB", "10-50 KB", ">50 KB"]), "page size")
    text = by(pd.cut(te.x_text_len, [-1, 60, 300, 1500, 1e12], labels=["<60", "60-300", "300-1500", ">1500"]), "visible text (chars)")
    print("\n== robustness by page size ==\n" + size.round(3).to_string(index=False))
    print("\n== robustness by visible text ==\n" + text.round(3).to_string(index=False))
    size.round(4).to_csv(OUT / "robustness_page_size.csv", index=False)
    text.round(4).to_csv(OUT / "robustness_visible_text.csv", index=False)

    # near-duplicates: a test page whose rounded log-features equal those of some TRAIN page
    key = lambda df: df[cols].apply(lambda c: np.round(np.log1p(c.clip(lower=0)), 0)).astype(str).agg("|".join, axis=1)  # noqa: E731
    near = key(test_rows).isin(set(key(d[d.split == "train"]))).values
    nd = metrics(y[~near], s_final[~near], thr)
    print(f"\n== test pages with a near-duplicate in train: {near.sum()} of {len(y)} ==\n"
          f"without them ({(~near).sum()} pages): recall {nd['recall']:.3f} | FPR {nd['false_positive_rate']:.3f} "
          f"| precision {nd['precision']:.3f} | accuracy {nd['accuracy']:.3f}")

    # ---- 5. zero-day: phishing for a brand never seen in training
    title_re = re.compile(rb"<title[^>]*>(.*?)</title>", re.I | re.S)
    def title_of(src):
        m = title_re.search(read_page(zips, src))
        return m.group(1).decode("utf-8", "ignore").lower() if m else ""
    phish_all = d[d.label == 1].copy()
    phish_all["title"] = phish_all.source.map(title_of)
    params = cfg["params"]
    zd = []
    for brand, pat in BRANDS.items():
        hit = phish_all.title.str.contains(pat, regex=True)
        test_b = phish_all[hit & (phish_all.split == "test")]
        if len(test_b) < 10:
            continue
        drop = phish_all[hit & (phish_all.split == "train")].index
        tr = d[(d.split == "train") & ~d.index.isin(drop)]
        m = XGBClassifier(eval_metric="logloss", n_jobs=-1, random_state=SEED, **params).fit(tr[cols], tr.label)
        r_unseen = (m.predict_proba(test_b[cols])[:, 1] >= thr).mean()
        r_seen = (xgb_final.predict_proba(test_b[cols])[:, 1] >= thr).mean()
        zd.append({"brand": brand, "train pages removed": len(drop), "test pages": len(test_b),
                   "recall, brand seen in training": r_seen, "recall, brand never seen": r_unseen})
    zd = pd.DataFrame(zd)
    zd.round(4).to_csv(OUT / "zero_day_brands.csv", index=False)
    print("\n== zero-day test: phishing for a brand absent from training ==\n" + zd.round(3).to_string(index=False))

    summary = {"final_model": "XGBoost", "threshold": thr, "test_pages": int(len(y)),
               "final_test": metrics(y, s_final, thr), "detection_time": timing,
               "near_duplicates_in_test": int(near.sum()), "without_near_duplicates": nd}
    (OUT / "final_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nresults written to {OUT}")


if __name__ == "__main__":
    main()
