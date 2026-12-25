"""Are the results real, or luck, leakage or a shortcut in the data?

Nothing is tuned here: the model settings are the frozen ones from model_config.json. Each check
tries to break the result.

 1 reproducible   retrain from the frozen settings; same test result? features recomputed from raw HTML?
 2 chance         train on shuffled labels 100 times; a real result must be far above all of them
 3 lucky split    20 new random 70/15/15 splits, threshold re-chosen on each validation part
 4 look-alikes    pages sharing a title or an HTML skeleton are kept on the same side of the split
 5 uncertainty    95% bootstrap intervals of the test result
 6 shortcuts      how far do trivial models go (page size only, code formatting only), and what is
                  left when the formatting or the strongest features are removed?

    python -m src.models.validate          (about 7 minutes; needs the raw page zips)
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import zipfile

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from src.models.html_extra_features import extract_extra_features
from src.models.html_features import extract_features
from src.models.phishing import MODEL_PATH, PROCESSED, ROOT, SEED, feature_columns, load_data
from src.models.tune import choose_threshold

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "docs" / "report" / "results"
PAGES = ROOT / "data" / "raw" / "pages"
FORMATTING = ["file_size", "line_count", "whitespace_ratio", "html_whitespace_ratio", "entropy", "script_entropy",
              "html_comment_count", "x_text_ratio", "total_script_characters"]
PARAMS = json.loads((PROCESSED / "model_config.json").read_text())["params"]
t0 = time.time()


def say(*a):
    print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)


def fit(X, y, seed=SEED):
    return XGBClassifier(eval_metric="logloss", n_jobs=-1, random_state=seed, **PARAMS).fit(X, y)


def rates(y, p, thr) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, p >= thr).ravel()
    return {"accuracy": (tp + tn) / len(y), "precision": tp / max(tp + fp, 1), "recall": tp / (tp + fn),
            "false_positive_rate": fp / (fp + tn), "roc_auc": roc_auc_score(y, p)}


def page_groups(d: pd.DataFrame) -> np.ndarray:
    """Group id per page: pages sharing a title or the sequence of their first 150 tags are linked."""
    zips = {k: zipfile.ZipFile(PAGES / f"{k}_HTML.zip") for k in ("Malicious", "Benign")}
    title_re, tag_re = re.compile(r"<title[^>]*>([^<]{1,300})", re.I), re.compile(r"<([a-zA-Z][a-zA-Z0-9]*)")
    parent = list(range(len(d)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen: dict[str, int] = {}
    for i, src in enumerate(d.source):
        folder, fn = src.split("/")
        kind = folder.split("-")[0]
        html = zips[kind].read(f"{kind}-HTML/{fn}").decode("utf-8", "ignore")
        m = title_re.search(html)
        title = re.sub(r"\W+", " ", m.group(1)).strip().lower() if m else ""
        tags = " ".join(t.lower() for _, t in zip(range(150), (x.group(1) for x in tag_re.finditer(html))))
        keys = ["s" + hashlib.md5(tags.encode()).hexdigest()] + (["t" + title] if title else [])
        for k in keys:
            if k in seen:
                parent[root(i)] = root(seen[k])
            else:
                seen[k] = i
    return np.array([root(i) for i in range(len(d))])


def cross_validate(X, y, splits) -> pd.DataFrame:
    """Each fold: 15% of the training side (not of the test side) chooses the 95%-recall threshold."""
    rows = []
    for tr, te, va in splits:
        m = fit(X.iloc[tr], y[tr])
        thr = choose_threshold(y[va], m.predict_proba(X.iloc[va])[:, 1])
        rows.append(rates(y[te], m.predict_proba(X.iloc[te])[:, 1], thr))
    return pd.DataFrame(rows)


def main():
    d = load_data()
    cols = feature_columns(d)
    X, y = d[cols], d.label.values.astype(int)
    tr, va, te = (np.where(d.split == s)[0] for s in ("train", "val", "test"))
    res: dict = {}

    # 1 ---- reproducible
    bundle = joblib.load(MODEL_PATH)
    thr = bundle["threshold"]
    p_saved = bundle["model"].predict_proba(X.iloc[te])[:, 1]
    p_again = fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    zips = {k: zipfile.ZipFile(PAGES / f"{k}_HTML.zip") for k in ("Malicious", "Benign")}
    bad = 0
    sample = d.iloc[te].sample(200, random_state=7)
    for _, r in sample.iterrows():
        kind = r.source.split("-")[0]
        html = zips[kind].read(f"{kind}-HTML/{r.source.split('/')[1]}")
        f = {**extract_features(html), **extract_extra_features(html)}
        bad += any(abs(f[c] - r[c]) > 1e-6 * max(1, abs(r[c])) for c in cols)
    base = rates(y[te], p_saved, thr)
    res["1_reproducible"] = {"saved_model": base, "retrained_model": rates(y[te], p_again, thr),
                             "largest_score_difference": float(np.abs(p_saved - p_again).max()),
                             "pages_with_different_recomputed_features": int(bad), "pages_recomputed": len(sample)}
    say("1", json.dumps(res["1_reproducible"], indent=1))

    # 5 ---- uncertainty (fast, so done early)
    rng = np.random.default_rng(SEED)
    boot = pd.DataFrame([rates(y[te][i], p_saved[i], thr) for i in
                         (rng.integers(0, len(te), len(te)) for _ in range(2000))])
    res["5_bootstrap_95pct"] = {c: [float(boot[c].quantile(.025)), float(boot[c].quantile(.975))] for c in boot}
    say("5", res["5_bootstrap_95pct"])

    # 6 ---- shortcuts
    strongest = list(pd.Series(bundle["model"].feature_importances_, index=cols).nlargest(10).index)
    sets = {"all 66 features": cols, "page size only": ["file_size"], "formatting only (9)": FORMATTING,
            "without formatting (57)": [c for c in cols if c not in FORMATTING],
            "without the 10 strongest (56)": [c for c in cols if c not in strongest]}
    rows = []
    for name, use in sets.items():
        m = fit(X.iloc[tr][use], y[tr])
        t = choose_threshold(y[va], m.predict_proba(X.iloc[va][use])[:, 1])
        rows.append({"features": name, **rates(y[te], m.predict_proba(X.iloc[te][use])[:, 1], t)})
    res["6_shortcuts"] = {"strongest": strongest, "table": rows,
                          "always_benign_accuracy": float((y[te] == 0).mean())}
    say("6\n" + pd.DataFrame(rows).round(3).to_string(index=False), "\nstrongest:", strongest)

    # 3 ---- lucky split
    splits = []
    for s in range(20):
        a, b = train_test_split(np.arange(len(y)), test_size=0.30, stratify=y, random_state=1000 + s)
        v, t = train_test_split(b, test_size=0.5, stratify=y[b], random_state=1000 + s)
        splits.append((a, t, v))
    many = cross_validate(X, y, splits)
    many.round(4).to_csv(OUT / "validation_20_splits.csv", index=False)
    res["3_20_random_splits"] = {c: {"mean": float(many[c].mean()), "std": float(many[c].std()),
                                     "min": float(many[c].min()), "max": float(many[c].max())} for c in many}
    say("3\n" + many.describe().loc[["mean", "std", "min", "max"]].round(4).to_string())

    # 4 ---- look-alikes
    g = page_groups(d)
    size = pd.Series(g).value_counts()
    crossing = np.isin(g[te], g[tr])
    res["4_lookalikes"] = {
        "groups": int(len(size)), "largest_group": int(size.iloc[0]),
        "test_pages_with_lookalike_in_train": int(crossing.sum()),
        "test_result_without_them": {"pages": int((~crossing).sum()), "phishing": int(y[te][~crossing].sum()),
                                     **rates(y[te][~crossing], p_saved[~crossing], thr)}}

    def folds(cv, groups):
        for a, t in cv.split(X, y, groups):
            if groups is None:
                a2, v = train_test_split(a, test_size=0.15, stratify=y[a], random_state=SEED)
            else:
                i, j = next(StratifiedGroupKFold(6, shuffle=True, random_state=SEED).split(X.iloc[a], y[a], groups[a]))
                a2, v = a[i], a[j]
                assert not set(groups[a2]) & set(groups[t]) and not set(groups[v]) & set(groups[t])
            yield a2, t, v
    for name, cv, grp in (("ordinary_5fold", StratifiedKFold(5, shuffle=True, random_state=SEED), None),
                          ("grouped_5fold", StratifiedGroupKFold(5, shuffle=True, random_state=SEED), g)):
        r = cross_validate(X, y, folds(cv, grp))
        res["4_lookalikes"][name] = {c: {"mean": float(r[c].mean()), "std": float(r[c].std())} for c in r}
    say("4", json.dumps(res["4_lookalikes"], indent=1))
    (OUT / "validation.json").write_text(json.dumps(res, indent=2))

    # 2 ---- chance
    aucs = []
    for i in range(100):
        shuffled = np.random.default_rng(i).permutation(y[tr])
        aucs.append(roc_auc_score(y[te], fit(X.iloc[tr], shuffled).predict_proba(X.iloc[te])[:, 1]))
        if i % 20 == 19:
            say(f"2 {i + 1}/100 shuffled runs, highest AUC so far {max(aucs):.3f}")
    aucs = np.array(aucs)
    res["2_shuffled_labels"] = {"runs": len(aucs), "auc_mean": float(aucs.mean()), "auc_max": float(aucs.max()),
                                "real_auc": base["roc_auc"],
                                "p_value": float((1 + (aucs >= base["roc_auc"]).sum()) / (1 + len(aucs)))}
    say("2", res["2_shuffled_labels"])
    (OUT / "validation.json").write_text(json.dumps(res, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].hist(aucs, bins=20, color="#898781", label="trained on shuffled labels (100 runs)")
    ax[0].axvline(base["roc_auc"], color="#2a78d6", lw=2, label=f"real model ({base['roc_auc']:.3f})")
    ax[0].set(xlabel="ROC-AUC on test pages", ylabel="runs", title="Could it be chance?", xlim=(0.35, 1.0))
    ax[0].legend(fontsize=8, loc="upper center")
    for k, c in enumerate(["recall", "false_positive_rate", "roc_auc"]):
        ax[1].scatter(many[c], np.full(len(many), k) + np.linspace(-.15, .15, len(many)), s=18, color="#898781",
                      label="20 other random splits" if k == 0 else None)
        ax[1].plot([base[c]] * 2, [k - .3, k + .3], color="#2a78d6", lw=2, label="reported test result" if k == 0 else None)
    ax[1].set_yticks(range(3), ["recall", "false alarms", "ROC-AUC"])
    ax[1].set(title="Was the split lucky?", xlim=(0, 1.02))
    ax[1].legend(fontsize=8, loc="center")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "plots" / "8_validation.png", dpi=130)
    say("done")


if __name__ == "__main__":
    main()
