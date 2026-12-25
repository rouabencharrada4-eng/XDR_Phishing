"""Step 6: unsupervised detection (no phishing labels used for training).

- Autoencoder (scikit-learn MLPRegressor): learns to rebuild BENIGN training pages only. A page it
  rebuilds badly (high reconstruction error) looks unlike normal pages and is flagged.
  Built with scikit-learn because TensorFlow cannot be installed on this machine (Windows path
  length limit); the method is the same.
- Isolation Forest: trained on benign training pages only (same setting as the Autoencoder).
- KMeans (2 clusters): trained on all training pages without labels, for comparison.

Anomaly threshold: the 95th percentile of the scores of benign TRAIN pages, so about 5% of normal
pages are expected to be flagged. No phishing label is used to set it.
Scores are reported on VAL; TEST is not touched.

    python -m src.models.unsupervised
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score, roc_auc_score, roc_curve
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from src.models.phishing import PROCESSED, SEED, feature_columns, get_xy, load_data

AE_PATH = PROCESSED / "autoencoder.joblib"
BENIGN_PERCENTILE = 95


class AutoencoderDetector:
    """log1p + standardise (fit on benign pages), then an MLP trained to output its own input."""

    def __init__(self, hidden=(32, 8, 32), seed=SEED):
        self.scaler = StandardScaler()
        self.net = MLPRegressor(hidden_layer_sizes=hidden, activation="relu", alpha=1e-4,
                                learning_rate_init=1e-3, max_iter=1500, early_stopping=True,
                                n_iter_no_change=15, random_state=seed)

    def _prep(self, X):
        z = self.scaler.transform(np.log1p(np.asarray(X, dtype=float)))
        return np.clip(z, -10, 10)  # stop a single extreme value from dominating the error

    def fit(self, X_benign):
        self.scaler.fit(np.log1p(np.asarray(X_benign, dtype=float)))  # numpy: no column names
        z = self._prep(X_benign)
        self.net.fit(z, z)
        self.threshold = float(np.percentile(self.score(X_benign), BENIGN_PERCENTILE))
        return self

    def score(self, X):
        """Reconstruction error: higher = more unusual."""
        z = self._prep(X)
        return ((self.net.predict(z) - z) ** 2).mean(axis=1)


def report(name, y, score, threshold):
    flag = score >= threshold
    fpr, tpr, _ = roc_curve(y, score)
    return {"method": name, "roc_auc": roc_auc_score(y, score),
            "recall": flag[y == 1].mean(), "false_alarm_rate": flag[y == 0].mean(),
            "precision": y[flag].mean() if flag.any() else 0.0,
            "accuracy": (flag == y.astype(bool)).mean(),
            "recall_at_2pct_fpr": float(np.interp(0.02, fpr, tpr))}


def main():
    d = load_data()
    cols = feature_columns(d)
    X_tr, y_tr = get_xy(d, "train", cols)
    X_va, y_va = get_xy(d, "val", cols)
    y = y_va.values
    benign = X_tr[y_tr == 0]
    print(f"benign training pages {len(benign)} | val pages {len(y)} ({int(y.sum())} phishing) | {len(cols)} features")

    rows = []
    ae = AutoencoderDetector().fit(benign)
    print(f"autoencoder: {ae.net.n_iter_} epochs, final loss {ae.net.loss_:.4f}")
    rows.append(report("Autoencoder (benign only)", y, ae.score(X_va), ae.threshold))

    prep = AutoencoderDetector()  # reuse the same log1p + scaling for the other methods
    prep.scaler.fit(np.log1p(np.asarray(benign, dtype=float)))
    iso = IsolationForest(n_estimators=300, random_state=SEED).fit(prep._prep(benign))
    iso_score = lambda X: -iso.score_samples(prep._prep(X))  # noqa: E731
    rows.append(report("Isolation Forest (benign only)", y, iso_score(X_va),
                       float(np.percentile(iso_score(benign), BENIGN_PERCENTILE))))

    km = KMeans(2, n_init=10, random_state=SEED).fit(prep._prep(X_tr))
    clusters = km.predict(prep._prep(X_va))
    # name the cluster holding more benign TRAIN pages "normal" (labels used only to name it)
    normal = np.bincount(km.labels_[y_tr.values == 0], minlength=2).argmax()
    dist = km.transform(prep._prep(X_va))
    km_score = dist[:, normal] - dist[:, 1 - normal]
    rows.append({**report("KMeans, 2 clusters (all pages)", y, km_score, 0.0),
                 "adjusted_rand": adjusted_rand_score(y, clusters)})

    res = pd.DataFrame(rows)
    print(res.round(3).to_string(index=False))
    joblib.dump(ae, AE_PATH)
    print(f"saved {AE_PATH}")


if __name__ == "__main__":
    main()
