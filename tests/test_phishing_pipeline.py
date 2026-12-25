"""Automated checks of the phishing pipeline: data, split, feature extractors, saved model."""
import json
import zipfile

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from src.models.html_extra_features import EXTRA_FEATURES, extract_extra_features
from src.models.html_features import extract_features
from src.models.phishing import (CLEAN, EXTRA, MODEL_PATH, PROCESSED, ROOT, SPLIT, feature_columns,
                                 load_data, predict_html)

PAGES = ROOT / "data" / "raw" / "pages"
RAW = PAGES / "HTML_All_Features.csv"
needs_pages = pytest.mark.skipif(not (PAGES / "Benign_HTML.zip").exists() or not (PAGES / "Malicious_HTML.zip").exists(),
                                 reason="raw dataset pages are not in data/raw/pages")


@pytest.fixture(scope="module")
def data():
    return load_data()


@pytest.fixture(scope="module")
def zips():
    return {"Malicious": zipfile.ZipFile(PAGES / "Malicious_HTML.zip"),
            "Benign": zipfile.ZipFile(PAGES / "Benign_HTML.zip")}


def read_page(zips, src):
    folder, fn = src.split("/")
    kind = folder.split("-")[0]
    return zips[kind].read(f"{kind}-HTML/{fn}")


# ---------------- clean data
def test_clean_data_has_no_missing_or_invalid_values(data):
    feats = feature_columns(data)
    assert len(feats) == 66
    assert not data[feats].isna().any().any()
    assert np.isfinite(data[feats].to_numpy(dtype=float)).all()
    assert (data[feats] >= 0).all().all()
    assert set(data.label.unique()) == {0, 1}


def test_clean_data_has_no_duplicates_or_contradictions():
    d = pd.read_csv(CLEAN)
    feats = [c for c in d.columns if c not in ("label", "source")]
    assert not d.duplicated(subset=feats).any()
    assert d.source.is_unique
    assert "external_links_count" not in d.columns  # redundant copy of external_link_count


@pytest.mark.skipif(not RAW.exists(), reason="raw dataset CSV is not in data/raw/pages")
def test_clean_data_comes_from_the_raw_file():
    raw = pd.read_csv(RAW)
    clean = pd.read_csv(CLEAN)
    assert len(clean) == 15404 and len(raw) == 19997
    raw_src = raw.file_path.str.extract(r"/((?:Malicious|Benign)-\d+/[^/]+)$")[0]
    assert set(clean.source) <= set(raw_src)


# ---------------- split
def test_split_is_70_15_15_stratified_without_overlap(data):
    share = data.split.value_counts(normalize=True)
    assert share["train"] == pytest.approx(0.70, abs=0.002)
    assert share["val"] == pytest.approx(0.15, abs=0.002)
    assert share["test"] == pytest.approx(0.15, abs=0.002)
    by_split = data.groupby("split").label.mean()
    assert by_split.max() - by_split.min() < 0.005
    sets = {s: set(data.source[data.split == s]) for s in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])


def test_test_portion_is_the_hold_out_kept_unseen_during_exploration():
    d = pd.read_csv(CLEAN, usecols=["source", "label"])
    _, test_idx = train_test_split(np.arange(len(d)), test_size=0.15, stratify=d.label, random_state=42)
    s = pd.read_csv(SPLIT)
    assert set(s.source[s.split == "test"]) == set(d.source.iloc[test_idx])


def test_no_test_page_is_identical_to_a_train_or_val_page(data):
    """Identical feature vectors (floats compared to 9 decimals) must not cross into TEST.
    Known exception, outside TEST: two phishing pages whose features differ only in the 16th
    decimal of `entropy` (sample_02711 in train, sample_05669 in val). Cleaning compared exact
    floats, so it kept both; the effect is 1 page out of 2,311 in val and none in test."""
    feats = feature_columns(data)
    key = data[feats].round(9).astype(str).agg("|".join, axis=1)
    test_keys = set(key[data.split == "test"])
    other_keys = set(key[data.split != "test"])
    assert not (test_keys & other_keys)
    crossing = data.groupby(key).split.nunique()
    crossing_sources = sorted(data.source[key.isin(crossing[crossing > 1].index)])
    assert crossing_sources == ["Malicious-10000/sample_02711.html", "Malicious-10000/sample_05669.html"]


# ---------------- feature extractors
@needs_pages
def test_dataset_extractor_reproduces_the_dataset_csv(zips):
    raw = pd.read_csv(RAW)
    raw["source"] = raw.file_path.str.extract(r"/((?:Malicious|Benign)-\d+/[^/]+)$")[0]
    sample = raw.groupby("label", group_keys=False).apply(lambda g: g.sample(15, random_state=7))
    for _, r in sample.iterrows():
        try:
            f = extract_features(read_page(zips, r.source))
        except KeyError:  # a few file names in the zip differ from the CSV
            continue
        for k, v in f.items():
            assert v == pytest.approx(r[k], rel=1e-6, abs=1e-9), (r.source, k)


@needs_pages
def test_extra_features_match_the_stored_file(zips):
    extra = pd.read_csv(EXTRA).sample(30, random_state=3)
    for _, r in extra.iterrows():
        f = extract_extra_features(read_page(zips, r.source))
        assert list(f) == EXTRA_FEATURES
        for k, v in f.items():
            assert v == pytest.approx(r[k], rel=1e-9, abs=1e-12), (r.source, k)


def test_extractors_reject_empty_pages_and_never_crash_on_odd_html():
    with pytest.raises(ValueError):
        extract_features("<html></html>")
    odd = "<html><body>" + "<div>" * 3000 + "x" * 200 + "<script>eval(atob('aGk='))</script><<>>&#x41;"
    assert len(extract_features(odd)) == 40
    assert len(extract_extra_features(odd)) == 27


# ---------------- saved model
def test_saved_model_matches_config_and_data(data):
    bundle = joblib.load(MODEL_PATH)
    cfg = json.loads((PROCESSED / "model_config.json").read_text())
    assert bundle["features"] == feature_columns(data) == cfg["features"]
    assert bundle["threshold"] == pytest.approx(cfg["threshold"])
    assert 0 < bundle["threshold"] < 1


def test_predict_html_scores_obvious_pages_in_the_right_direction():
    login = ("<html><head><title>Sign in to your account</title></head><body>" + "<p>x</p>" * 30 +
             "<form action='http://203.0.113.9/post.php'><input type='email'><input type='password'>"
             "<input type='submit'></form></body></html>")
    benign = ("<html><head><title>Docs</title><link rel='icon' href='/f.ico'><meta property='og:title' content='Docs'>"
              "<script src='https://www.googletagmanager.com/gtag/js'></script></head><body>"
              + "".join(f"<a href='/docs/{i}'>Page {i}</a><a href='https://cdn{i % 7}.example.org/x'>x</a>" for i in range(60))
              + "<p>" + "Documentation for developers. " * 200 + "</p><footer>&copy; 2026 Example</footer></body></html>")
    p_login = predict_html(login)["phishing_probability"]
    p_benign = predict_html(benign)["phishing_probability"]
    assert 0 <= p_benign < p_login <= 1
    assert predict_html(login)["is_phishing"]


def test_model_keeps_95_percent_recall_on_validation(data):
    bundle = joblib.load(MODEL_PATH)
    v = data[data.split == "val"]
    p = bundle["model"].predict_proba(v[bundle["features"]])[:, 1]
    recall = (p[v.label == 1] >= bundle["threshold"]).mean()
    assert recall >= 0.95
