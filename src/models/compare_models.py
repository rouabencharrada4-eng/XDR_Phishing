"""Is XGBoost really better? Fair comparison, significance tests and plots.

Nothing here changes the final model. All settings are chosen on TRAIN / VAL; TEST is only used
to report. Checks:
1. Fairness: Random Forest gets its own random search (XGBoost was tuned, RF was not).
2. Stability: 5-fold cross-validation repeated twice on TRAIN+VAL.
3. Same target for all: each threshold is set on VAL for 95% recall, then applied to TEST.
4. Significance: paired bootstrap on TEST (difference to XGBoost) and McNemar's test.
5. Cost: training time, scoring time and model size.

    python -m src.models.compare_models
Outputs: docs/report/results/plots/*.png and docs/report/results/model_comparison_*.csv
"""
from __future__ import annotations

import io
import json
import time
import warnings

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (ParameterSampler, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_val_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.models.phishing import PROCESSED, ROOT, SEED, feature_columns, get_xy, load_data
from src.models.tune import choose_threshold
from src.models.unsupervised import BENIGN_PERCENTILE, AutoencoderDetector

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
RES = ROOT / "docs" / "report" / "results"
PLOTS = RES / "plots"
BLUE, GREY, ORANGE = "#2a6fdb", "#b4bac4", "#e07b39"
N_BOOT = 2000


def rf(**p):
    return RandomForestClassifier(n_jobs=-1, random_state=SEED, **{"n_estimators": 300, **p})


def tune_rf(X, y) -> dict:
    space = {"n_estimators": [300, 500, 800], "max_depth": [None, 15, 25, 40],
             "min_samples_leaf": [1, 2, 4], "max_features": ["sqrt", "log2", 0.2, 0.3, 0.5],
             "class_weight": [None, "balanced"]}
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cands = [{"n_estimators": 300}] + list(ParameterSampler(space, 20, random_state=SEED))
    scored = [(cross_val_score(rf(**p), X, y, cv=cv, scoring="roc_auc").mean(), i, p)
              for i, p in enumerate(cands)]
    best = max(scored)
    print(f"RF tuning: default cv auc {scored[0][0]:.4f} | best {best[0]:.4f} {best[2]}")
    return best[2]


def at_threshold(y, s, t):
    pred = s >= t
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    return {"recall": tp / (tp + fn), "precision": tp / max(tp + fp, 1),
            "fpr": fp / int((y == 0).sum()), "f1": f1_score(y, pred), "missed": fn, "false_alarms": fp}


def recall_at_fpr(y, s, target=0.02):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(target, fpr, tpr))


def style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(PLOTS / name, dpi=140)
    plt.close(fig)


def hbar(ax, names, values, title, fmt="{:.3f}", err=None, xlim=None):
    colors = [BLUE if n.startswith("XGBoost") else GREY for n in names]
    ax.barh(names, values, color=colors, xerr=err, error_kw={"ecolor": "#444", "capsize": 3})
    ax.invert_yaxis()
    span = (xlim[1] - xlim[0]) if xlim else max(values) * 1.15
    for i, v in enumerate(values):
        right = v + (err[1][i] if err is not None else 0)
        ax.text(right + span * 0.012, i, fmt.format(v), va="center", fontsize=9)
    if xlim:
        ax.set_xlim(*xlim)
    else:
        ax.set_xlim(0, span * 1.05)
    style(ax, title)


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    d = load_data()
    cols = feature_columns(d)
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = (get_xy(d, p, cols) for p in ("train", "val", "test"))
    y_va, y, ytr = y_va.values, y_te.values, y_tr.values
    params = json.loads((PROCESSED / "model_config.json").read_text())["params"]
    xgb = lambda: XGBClassifier(eval_metric="logloss", n_jobs=-1, random_state=SEED, **params)  # noqa: E731
    rf_params = tune_rf(X_tr, ytr)

    makers = {
        "Logistic Regression": lambda: make_pipeline(FunctionTransformer(np.log1p), StandardScaler(),
                                                     LogisticRegression(max_iter=2000)),
        "Decision Tree": lambda: DecisionTreeClassifier(random_state=SEED),
        "Random Forest": lambda: rf(),
        "Random Forest (tuned)": lambda: rf(**rf_params),
        "XGBoost (final)": xgb,
    }
    val, test, cost = {}, {}, []
    for name, make in makers.items():
        t0 = time.perf_counter()
        m = make().fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        val[name] = m.predict_proba(X_va)[:, 1]
        one = X_te.iloc[:1]
        times = []
        for _ in range(30):
            t0 = time.perf_counter()
            m.predict_proba(one)
            times.append((time.perf_counter() - t0) * 1000)
        test[name] = m.predict_proba(X_te)[:, 1]
        buf = io.BytesIO()
        joblib.dump(m, buf)
        cost.append({"model": name, "train_seconds": fit_s, "score_one_page_ms": float(np.median(times)),
                     "size_mb": buf.tell() / 1e6})

    val["Soft voting RF+XGB"] = (val["Random Forest"] + val["XGBoost (final)"]) / 2
    test["Soft voting RF+XGB"] = (test["Random Forest"] + test["XGBoost (final)"]) / 2
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = np.c_[[cross_val_predict(makers[n](), X_tr, ytr, cv=cv, method="predict_proba")[:, 1]
                 for n in ("Random Forest", "XGBoost (final)")]].T
    stack = LogisticRegression(max_iter=1000).fit(oof, ytr)
    val["Stacking RF+XGB"] = stack.predict_proba(np.c_[val["Random Forest"], val["XGBoost (final)"]])[:, 1]
    test["Stacking RF+XGB"] = stack.predict_proba(np.c_[test["Random Forest"], test["XGBoost (final)"]])[:, 1]

    # anomaly detectors: benign TRAIN pages only
    benign = X_tr[ytr == 0]
    ae = joblib.load(PROCESSED / "autoencoder.joblib")
    prep = AutoencoderDetector()
    prep.scaler.fit(np.log1p(np.asarray(benign, dtype=float)))
    iso = IsolationForest(n_estimators=300, random_state=SEED).fit(prep._prep(benign))
    val["Autoencoder"], test["Autoencoder"] = ae.score(X_va), ae.score(X_te)
    val["Isolation Forest"] = -iso.score_samples(prep._prep(X_va))
    test["Isolation Forest"] = -iso.score_samples(prep._prep(X_te))
    unsup_thr = {"Autoencoder": ae.threshold, "Isolation Forest": float(
        np.percentile(-iso.score_samples(prep._prep(benign)), BENIGN_PERCENTILE))}

    names = list(test)
    supervised = [n for n in names if n not in unsup_thr]

    # ---- test metrics, all supervised models at the same 95%-recall rule (threshold from VAL)
    rows = []
    for n in names:
        thr = unsup_thr.get(n, choose_threshold(y_va, val[n]))
        rule = "benign 95th pct" if n in unsup_thr else "95% recall on val"
        if n == "Decision Tree" and thr == 0:  # 95% only reachable by flagging every page
            thr, rule = 0.5, "0.5 (cannot reach 95% recall)"
        r = at_threshold(y, test[n], thr)
        rows.append({"model": n, "threshold_rule": rule,
                     "threshold": thr, "roc_auc": roc_auc_score(y, test[n]),
                     "pr_auc": average_precision_score(y, test[n]),
                     "recall_at_2pct_fpr": recall_at_fpr(y, test[n]), **r})
    table = pd.DataFrame(rows).set_index("model")
    # false-alarm rate when every model catches exactly as much as the final model on TEST
    same_recall = table.recall["XGBoost (final)"]
    table["fpr_at_equal_recall"] = [np.interp(same_recall, *roc_curve(y, test[n])[1::-1]) for n in names]
    table.round(4).to_csv(RES / "model_comparison_test.csv")
    print("\n== TEST, same rule for every supervised model ==\n" + table.round(3).to_string())

    # ---- paired bootstrap (same resampled pages for every model) and McNemar
    rng = np.random.default_rng(SEED)
    boot = {n: {"auc": [], "r2": [], "fpr": []} for n in supervised}
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        for n in supervised:
            s, yy = test[n][i], y[i]
            boot[n]["auc"].append(roc_auc_score(yy, s))
            boot[n]["r2"].append(recall_at_fpr(yy, s))
            boot[n]["fpr"].append((s[yy == 0] >= table.threshold[n]).mean())
    boot = {n: {k: np.array(v) for k, v in m.items()} for n, m in boot.items()}
    ref = "XGBoost (final)"
    ref_ok = (test[ref] >= 0.5) == y
    sig = []
    for n in supervised:
        if n == ref:
            continue
        ok = (test[n] >= 0.5) == y
        b, c = int((ref_ok & ~ok).sum()), int((~ref_ok & ok).sum())
        row = {"model": n, "only_xgb_right": b, "only_other_right": c,
               "mcnemar_p": binomtest(b, b + c, 0.5).pvalue}
        for k, label in (("auc", "roc_auc"), ("r2", "recall_at_2pct_fpr")):
            diff = boot[ref][k] - boot[n][k]
            row[f"xgb_minus_other_{label}"] = diff.mean()
            row[f"{label}_ci_low"], row[f"{label}_ci_high"] = np.percentile(diff, [2.5, 97.5])
        sig.append(row)
    sig = pd.DataFrame(sig).set_index("model")
    sig.round(5).to_csv(RES / "model_comparison_significance.csv")
    print("\n== XGBoost against each model (TEST) ==\n" + sig.round(4).to_string())

    # ---- repeated cross-validation on TRAIN+VAL
    dev = d[d.split != "test"]
    Xd, yd = dev[cols], dev.label.astype(int)
    rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED + 1)
    cvs = {n: cross_val_score(mk(), Xd, yd, cv=rcv, scoring="roc_auc") for n, mk in makers.items()}
    cvt = pd.DataFrame(cvs)
    cvt.round(5).to_csv(RES / "model_comparison_cv.csv", index=False)
    print("\n== ROC-AUC, 5-fold x 2 cross-validation on train+val ==")
    print(cvt.agg(["mean", "std", "min", "max"]).T.round(4).to_string())
    for n in cvt.columns.drop(ref):
        print(f"XGBoost beats {n} in {(cvt[ref] > cvt[n]).sum()} of {len(cvt)} folds")

    cost = pd.DataFrame(cost).set_index("model")
    cost.round(3).to_csv(RES / "model_comparison_cost.csv")
    print("\n== cost ==\n" + cost.round(2).to_string())

    # ======================= plots =======================
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
    hbar(ax[0], names, table.roc_auc.values, "ROC-AUC (higher is better)", xlim=(0.6, 1.04))
    hbar(ax[1], names, table.recall_at_2pct_fpr.values * 100,
         "Phishing caught at 2% false alarms (%)", "{:.1f}", xlim=(0, 108))
    hbar(ax[2], supervised, table.fpr_at_equal_recall[supervised].values * 100,
         f"False alarms (%) at {same_recall:.1%} recall", "{:.1f}")
    ax[1].set_yticklabels([])
    fig.suptitle("Test pages (never used for training or tuning). Blue = chosen model. "
                 "Right panel: supervised models only, lower is better", fontsize=10)
    save(fig, "1_overview.png")

    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    show = ["XGBoost (final)", "Random Forest (tuned)", "Logistic Regression", "Decision Tree",
            "Isolation Forest", "Autoencoder"]
    colors = dict(zip(show, [BLUE, ORANGE, "#3a9d6e", "#8b5cc0", "#8a8f98", "#c9a227"]))
    for n in show:
        fpr, tpr, _ = roc_curve(y, test[n])
        ax[0].plot(fpr * 100, tpr * 100, color=colors[n], lw=2.4 if n.startswith("XGB") else 1.5, label=n)
        pr, rc, _ = precision_recall_curve(y, test[n])
        ax[1].plot(rc * 100, pr * 100, color=colors[n], lw=2.4 if n.startswith("XGB") else 1.5, label=n)
    ax[0].set_xlim(0, 15)
    ax[0].set_ylim(30, 100)
    style(ax[0], "ROC, zoomed on the low false-alarm region", "False alarms (%)", "Phishing caught (%)")
    style(ax[1], "Precision vs recall", "Phishing caught (%)", "Alerts that are real phishing (%)")
    ax[0].legend(fontsize=8, loc="center right", frameon=False)
    save(fig, "2_curves.png")

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    x = np.arange(len(supervised))
    ax.bar(x - 0.2, table.missed[supervised], 0.4, color=ORANGE, label="Missed phishing")
    ax.bar(x + 0.2, table.false_alarms[supervised], 0.4, color=BLUE, label="False alarms")
    for i, n in enumerate(supervised):
        ax.text(i - 0.2, table.missed[n] + 3, table.missed[n], ha="center", fontsize=9)
        ax.text(i + 0.2, table.false_alarms[n] + 3, table.false_alarms[n], ha="center", fontsize=9)
    ax.set_xticks(x, [n.replace(" (", "\n(").replace(" RF+XGB", "\nRF+XGB").replace(" Regression", "\nRegression").replace("Decision Tree", "Decision Tree*")
                      for n in supervised], fontsize=8.5)
    ax.set_xlabel("Thresholds set on validation for 95% recall. Decision Tree* cannot reach it, shown at 0.5", fontsize=9)
    ax.legend(frameon=False)
    ax.set_title("Errors on test pages", loc="left", fontsize=11, fontweight="bold")
    ax.set_ylabel("Pages")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "3_errors.png")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    order = cvt.mean().sort_values(ascending=False).index
    for a, sel, title in ((ax[0], list(order), "All supervised models"),
                          (ax[1], [n for n in order if "Forest" in n or "XGB" in n], "Close-up: XGBoost vs Random Forest")):
        bp = a.boxplot([cvt[n] for n in sel], vert=False, patch_artist=True, widths=0.55)
        for patch, n in zip(bp["boxes"], sel):
            patch.set_facecolor(BLUE if n.startswith("XGB") else GREY)
        a.set_yticks(range(1, len(sel) + 1), sel)
        a.invert_yaxis()
        style(a, title, "ROC-AUC over 10 cross-validation folds")
    save(fig, "4_cross_validation.png")

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    rivals = list(sig.index)
    mean = sig.xgb_minus_other_recall_at_2pct_fpr * 100
    low, high = sig.recall_at_2pct_fpr_ci_low * 100, sig.recall_at_2pct_fpr_ci_high * 100
    for i, n in enumerate(rivals):
        clear = low[n] > 0 or high[n] < 0
        ax.plot([low[n], high[n]], [i, i], color=BLUE if clear else GREY, lw=3)
        ax.plot(mean[n], i, "o", color=BLUE if clear else "#70757d", ms=7)
    ax.axvline(0, color="#222", lw=1, ls="--")
    ax.set_yticks(range(len(rivals)), rivals)
    ax.invert_yaxis()
    style(ax, "How much more phishing XGBoost catches, at 2% false alarms (95% interval)",
          "Percentage points in favour of XGBoost (grey = interval includes zero: not proven)")
    save(fig, "5_is_it_significant.png")

    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for a, col, title, fmt in zip(ax, ["train_seconds", "score_one_page_ms", "size_mb"],
                                  ["Training time (s)", "Scoring one page (ms)", "Model size (MB)"],
                                  ["{:.1f}", "{:.1f}", "{:.2f}"]):
        hbar(a, list(cost.index), cost[col].values, title, fmt)
    for a in ax[1:]:
        a.set_yticklabels([])
    save(fig, "6_cost.png")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    base = [c for c in cols if not c.startswith("x_")]
    labels = ["Random Forest", "XGBoost (final)"]
    for k, (cset, lab, color) in enumerate(((base, "39 dataset features", GREY), (cols, "+ 27 new HTML features", BLUE))):
        vals = [recall_at_fpr(y, makers[n]().fit(X_tr[cset], y_tr).predict_proba(X_te[cset])[:, 1]) * 100
                for n in labels]
        ax.bar(np.arange(2) + (k - 0.5) * 0.38, vals, 0.38, color=color, label=lab)
        for i, v in enumerate(vals):
            ax.text(i + (k - 0.5) * 0.38, v + 1, f"{v:.1f}", ha="center", fontsize=9)
    ax.set_xticks([0, 1], labels)
    ax.set_ylim(0, 108)
    ax.legend(frameon=False, loc="upper left", ncols=2, fontsize=9)
    style(ax, "Features matter more than the model choice", ylabel="Phishing caught at 2% false alarms (%)")
    save(fig, "7_features_vs_model.png")
    print(f"\nplots written to {PLOTS}")


if __name__ == "__main__":
    main()
