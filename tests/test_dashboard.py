"""Dashboard tests against a real API server with a temporary database."""
import os
import subprocess
import sys
import time

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from src.models.phishing import ROOT
from tests.test_api import LOGIN

APP = str(ROOT / "src" / "dashboard" / "app.py")
BASE = "http://127.0.0.1:8766"


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    env = {**os.environ, "XDR_DB": str(tmp_path_factory.mktemp("db") / "d.db")}
    env.pop("XDR_API_KEY", None)
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.api.app:app", "--port", "8766"],
                              cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    old = os.environ.get("XDR_API")
    os.environ["XDR_API"] = BASE
    try:
        for _ in range(120):
            try:
                httpx.get(BASE + "/health", timeout=2)
                break
            except httpx.HTTPError:
                time.sleep(0.5)
        yield httpx.Client(base_url=BASE, timeout=60)
    finally:
        server.terminate()
        server.wait(30)
        os.environ.pop("XDR_API") if old is None else os.environ.update(XDR_API=old)


def open_app():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, at.exception
    return at


def test_api_down_is_explained(monkeypatch):
    monkeypatch.setenv("XDR_API", "http://127.0.0.1:1")
    assert "not answering" in open_app().error[0].value


@pytest.mark.skipif(not (ROOT / "data/raw/pages/Benign_HTML.zip").exists(), reason="raw dataset pages are not there")
def test_sample_page_is_explained(api):
    at = open_app()
    at.selectbox(key="sample").select("Sample legitimate page 1")
    at.button(key="run").click().run()
    assert not at.exception
    assert any("Why this score" == h.value for h in at.subheader)
    assert any("Typical legitimate page" in d.value.columns for d in at.dataframe)


def test_analyse_unblock_and_whitelist(api):
    api.delete("/blocklist/sample-legitimate-page-1.example.test")
    at = open_app()
    at.text_input(key="url").input("http://bad.example.test/login")
    at.text_area(key="html").input(LOGIN)
    at.multiselect(key="alerts").select("suricata")
    at.button(key="run").click().run()
    assert not at.exception and "block" in at.error[0].value
    assert [b["domain"] for b in api.get("/blocklist").json()] == ["bad.example.test"]

    at = open_app()
    assert {m.label: m.value for m in at.metric}["Domains blocked now"] == "1"
    shown = " ".join(str(d.value.to_dict()) for d in at.dataframe)
    assert "hxxp://bad[.]example[.]test/login" in shown and "http://bad.example.test" not in shown
    at.button(key="false_alarm").click().run()
    assert not at.exception and api.get("/blocklist").json() == []
    assert api.get("/whitelist").json() == ["bad.example.test"]
    at.button(key="remove_domain").click().run()
    assert api.get("/whitelist").json() == []
