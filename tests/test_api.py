"""Tests of the decision engine and the REST API (temporary database, nothing is left behind)."""
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.store import domain_of
from src.decision.engine import Policy, decide
from src.models.explain import LABELS
from src.models.phishing import ROOT, feature_columns, load_data

POLICY = Policy(alert_threshold=0.15, block_threshold=0.83)
LOGIN = ("<html><head><title>Sign in to your account</title></head><body>" + "<p>Please confirm</p>" * 200 +
         "<form action='http://203.0.113.9/post.php'><input type='email'><input type='password'>"
         "<input type='submit'></form></body></html>")


DOCS = (ROOT / "samples" / "legitimate_page.html").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    with TestClient(create_app(tmp_path_factory.mktemp("db") / "t.db", analysis_timeout=8)) as c:
        yield c


@pytest.mark.parametrize("p,kwargs,action", [
    (0.05, {}, "log"), (0.50, {}, "alert"), (0.95, {}, "block"),
    (0.95, {"small_page": True}, "alert"), (0.95, {"whitelisted": True}, "log"),
    (0.50, {"external_alerts": True}, "block"), (0.05, {"external_alerts": True}, "alert"),
    (None, {}, "alert"), (0.95, {"has_url": False}, "alert")])
def test_graded_response(p, kwargs, action):
    assert decide(POLICY, p, **{"has_url": True, **kwargs}).action == action


def test_domain_of():
    assert domain_of("http://Evil.Example.com:8080/a?b=1") == "evil.example.com"
    assert domain_of("example.com/login") == "example.com"
    assert domain_of("http://[bad") is None and domain_of("") is None and domain_of(None) is None


def test_block_list_rollback_and_whitelist(client):
    r = client.post("/analyze", json={"html": LOGIN, "url": "http://bad.example.test/login"}).json()
    assert r["class"] == "phishing" and r["domain"] == "bad.example.test"
    assert r["action"] in ("block", "alert")
    r = client.post("/analyze", json={"html": LOGIN, "url": "http://bad.example.test/login",
                                      "external_alerts": [{"source": "suricata", "signature": "test"}]}).json()
    assert r["action"] == "block"
    assert "bad.example.test" in [b["domain"] for b in client.get("/blocklist").json()]
    assert client.delete("/blocklist/bad.example.test").status_code == 200
    assert client.get("/blocklist").json() == []
    assert client.post("/whitelist", json={"domain": "example.test"}).status_code == 200
    r = client.post("/analyze", json={"html": LOGIN, "url": "http://sub.example.test/",
                                      "external_alerts": [{"source": "wazuh"}]}).json()
    assert r["action"] == "log"
    assert client.delete("/whitelist/example.test").status_code == 200
    kinds = {e["kind"] for e in client.get("/events").json()}
    assert {"analysis", "unblock", "whitelist_add", "whitelist_remove"} <= kinds


def test_benign_page_is_only_logged(client):
    r = client.post("/analyze", json={"html": DOCS, "url": "https://docs.example.org/"}).json()
    assert r["class"] == "benign" and r["action"] == "log"
    assert len(r["explanation"]) == 8 and {"clue", "value", "typical", "points"} <= set(r["explanation"][0])


def test_features_endpoint_matches_the_model(client):
    d = load_data()
    row = d[d.split == "val"].iloc[0]
    feats = {c: float(row[c]) for c in feature_columns(d)}
    assert client.post("/analyze/features", json={"features": feats}).status_code == 200
    feats.pop("file_size")
    assert client.post("/analyze/features", json={"features": feats}).status_code == 422


def test_every_feature_has_a_plain_name():
    assert set(feature_columns(load_data())) == set(LABELS)


def test_bad_input_and_slow_input(client):
    assert client.post("/analyze", json={"html": ""}).status_code == 422
    r = client.post("/analyze", json={"html": "<p>hi</p>"}).json()
    assert r["risk_score"] is None and r["action"] == "alert"
    r = client.post("/analyze", json={"html": "<form " * 20000, "url": "http://slow.example.net/"}).json()
    assert r["action"] == "alert" and "exceeded" in " ".join(r["reasons"])
    assert client.post("/analyze", json={"html": DOCS}).json()["class"] == "benign"  # worker restarted


def test_admin_key_and_foreign_host(client, monkeypatch):
    monkeypatch.setenv("XDR_API_KEY", "k-test")
    assert client.post("/whitelist", json={"domain": "a.test"}).status_code == 401
    assert client.post("/whitelist", json={"domain": "a.test"}, headers={"X-API-Key": "k-test"}).status_code == 200
    assert client.get("/health", headers={"host": "attacker.example"}).status_code == 400


def test_well_known_sites_are_not_blocked_but_subdomains_are_not_trusted(client):
    def action(url):
        return client.post("/analyze", json={"html": LOGIN, "url": url}).json()["action"]

    assert action("https://www.google.com/") == "log"
    for url in ("https://sites.google.com/view/x", "http://google.com.evil.example.test/",
                "http://google.com@evil2.example.test/"):
        assert action(url) != "log", url
