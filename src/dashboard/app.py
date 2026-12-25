"""Supervision dashboard (Streamlit). It reads and changes everything through the REST API.

    python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
    python -m streamlit run src/dashboard/app.py

XDR_API changes the API address; XDR_API_KEY is sent when the API requires it.
URLs and signatures come from attackers, so they are only shown as plain text, with URLs
"defanged" (hxxp) so that nobody opens one by accident. Pages are never rendered.
"""
from __future__ import annotations

import os
import zipfile
from datetime import datetime
from pathlib import Path

import altair as alt
import httpx
import pandas as pd
import streamlit as st

API = os.environ.get("XDR_API", "http://127.0.0.1:8000").rstrip("/")
LOGO = str(Path(__file__).resolve().parent / "assets" / "tekup_logo.png")
PAGES = Path(__file__).resolve().parents[2] / "data" / "raw" / "pages"
RESULTS = Path(__file__).resolve().parents[2] / "docs" / "report" / "results"
ACTIONS = ["log", "alert", "block"]
COLORS = ["#898781", "#fab219", "#d03b3b"]
ICONS = {"log": "✅ log", "alert": "⚠️ alert", "block": "⛔ block"}


VERDICTS = ["Phishing", "Not phishing", "Not analysed"]
VERDICT_COLORS = ["#d03b3b", "#3987e5", "#898781"]


def call(method: str, path: str, **kwargs) -> httpx.Response:
    key = os.environ.get("XDR_API_KEY")
    return httpx.request(method, API + path, headers={"X-API-Key": key} if key else {}, timeout=60, **kwargs)


def defang(url: str | None) -> str:
    return (url or "").replace("http", "hxxp").replace(".", "[.]")


def local(times: pd.Series) -> pd.Series:
    tz = datetime.now().astimezone().tzinfo
    return pd.to_datetime(times, utc=True, format="ISO8601").dt.tz_convert(tz).dt.tz_localize(None)


def act(method: str, path: str, done: str, **kwargs):
    """Run a change through the API and report the outcome after the page reloads."""
    r = call(method, path, **kwargs)
    st.session_state["flash"] = ("success", done) if r.is_success else ("error", f"Refused ({r.status_code}): {r.text[:200]}")
    st.rerun()


def verdict_donut(df: pd.DataFrame, threshold: float):
    """Share of analysed pages the model considers phishing."""
    verdict = df.probability.map(lambda p: "Not analysed" if pd.isna(p) else
                                 "Phishing" if p >= threshold else "Not phishing")
    counts = verdict.value_counts().rename_axis("verdict").reset_index(name="pages")
    counts["share"] = counts.pages / counts.pages.sum()
    counts["rank"] = counts.verdict.map(VERDICTS.index)
    counts["label"] = [f"{v}: {n} ({x:.0%})" for v, n, x in zip(counts.verdict, counts.pages, counts.share)]
    counts = counts.sort_values("rank")
    colors = [VERDICT_COLORS[i] for i in counts["rank"]]
    ring = alt.Chart(counts).mark_arc(innerRadius=62, outerRadius=100, padAngle=0.02).encode(
        theta=alt.Theta("pages:Q", stack=True), order=alt.Order("rank:Q"),
        color=alt.Color("label:N", title="Model verdict",
                        scale=alt.Scale(domain=counts.label.tolist(), range=colors),
                        legend=alt.Legend(orient="bottom", direction="vertical", symbolStrokeWidth=0)),
        tooltip=["verdict:N", alt.Tooltip("pages:Q", title="Pages"), alt.Tooltip("share:Q", title="Share", format=".1%")])
    # mid-grey stays readable on both the light and the dark theme
    total = alt.Chart(pd.DataFrame({"t": [f"{len(df)} pages"]})).mark_text(
        fontSize=18, fontWeight="bold", color="#898781").encode(text="t:N")
    st.altair_chart((ring + total).properties(height=320), width="stretch")


@st.fragment(run_every=5)
def overview():
    events = [e for e in call("GET", "/events", params={"limit": 1000}).json() if e["kind"] == "analysis"]
    blocked = call("GET", "/blocklist").json()
    count = {a: sum(e["action"] == a for e in events) for a in ACTIONS}
    for col, (label, value) in zip(st.columns(4), [("Pages analysed", len(events)), ("⚠️ Alerts", count["alert"]),
                                                  ("⛔ Block decisions", count["block"]),
                                                  ("Domains blocked now", len(blocked))]):
        col.metric(label, value, border=True)
    if not events:
        st.info("No analysis yet. Use the “Analyse a page” tab, or send pages to the API.")
        return
    df = pd.DataFrame(events)
    df["time"] = local(df["time"])

    span = df.time.max() - df.time.min()
    step, fmt = ("1min", "%H:%M") if span < pd.Timedelta("3h") else \
                ("1h", "%d %b %Hh") if span < pd.Timedelta("4D") else ("1D", "%d %b")
    counts = df.assign(start=df.time.dt.floor(step)).groupby(["start", "action"]).size().reset_index(name="pages")
    counts["period"] = counts.start.dt.strftime(fmt)
    counts["rank"] = counts.action.map(ACTIONS.index)
    left, right = st.columns([2, 3])
    with left:
        st.subheader("Phishing or not")
        verdict_donut(df, call("GET", "/health").json()["alert_threshold"])
    with right:
        st.subheader("Responses over time")
        st.altair_chart(alt.Chart(counts).mark_bar(size=24).encode(
            x=alt.X("period:O", title=None, sort=alt.SortField("start"), axis=alt.Axis(labelAngle=0)),
            y=alt.Y("pages:Q", title="Pages", axis=alt.Axis(tickMinStep=1)),
            color=alt.Color("action:N", title="Response", scale=alt.Scale(domain=ACTIONS, range=COLORS),
                            legend=alt.Legend(symbolStrokeWidth=0)),
            order=alt.Order("rank:Q"),
            tooltip=[alt.Tooltip("period:O", title="Time"), "action:N", alt.Tooltip("pages:Q", title="Pages")],
        ).properties(height=320), width="stretch")

    st.subheader("Recent analyses")
    chosen = st.multiselect("Show responses", ACTIONS, default=ACTIONS)
    table = df[df.action.isin(chosen)]
    st.dataframe(pd.DataFrame({
        "Time": table.time.dt.strftime("%Y-%m-%d %H:%M:%S"),
        "Response": table.action.map(ICONS),
        "Severity": table.level,
        "Risk score": (table.probability * 100).round(1),
        "URL (defanged)": table.url.map(lambda u: defang(u) if isinstance(u, str) else ""),
        "Why": table.details.map("; ".join),
    }), hide_index=True, width="stretch")
    st.caption("Latest 1000 events. Refreshes every 5 seconds.")


def blocklist():
    entries = call("GET", "/blocklist").json()
    st.caption("A block is an entry in this list. It is not yet enforced on the network by Suricata or Wazuh.")
    if not entries:
        st.info("Nothing is blocked.")
        return
    until = local(pd.Series([e["expires"] for e in entries])).dt.strftime("%Y-%m-%d %H:%M")
    st.dataframe(pd.DataFrame({"Domain (defanged)": [defang(e["domain"]) for e in entries], "Blocked until": until,
                               "Reason": [e["reason"] for e in entries]}), hide_index=True, width="stretch")
    domain = st.selectbox("Blocked domain", [e["domain"] for e in entries], format_func=defang, key="blocked_domain")
    left, right = st.columns(2)
    if left.button("Unblock", key="unblock", width="stretch"):
        act("DELETE", f"/blocklist/{domain}", "Domain unblocked.")
    if right.button("Unblock and whitelist (false alarm)", key="false_alarm", width="stretch"):
        act("POST", "/whitelist", "Domain unblocked and whitelisted.", json={"domain": domain})


def whitelist():
    st.caption("Whitelisted domains, including their sub-domains, are never blocked.")
    with st.form("add", clear_on_submit=True):
        new = st.text_input("Domain to protect", placeholder="example.com", key="new_domain")
        if st.form_submit_button("Add to whitelist", key="add_domain"):
            if new.strip():
                act("POST", "/whitelist", "Domain added to the whitelist.", json={"domain": new.strip()})
    domains = call("GET", "/whitelist").json()
    if not domains:
        st.info("The whitelist is empty.")
        return
    st.dataframe(pd.DataFrame({"Domain": domains}), hide_index=True, width="stretch")
    domain = st.selectbox("Whitelisted domain", domains, key="white_domain")
    if st.button("Remove from whitelist", key="remove_domain"):
        act("DELETE", f"/whitelist/{domain}", "Domain removed from the whitelist.")


@st.cache_data
def sample_pages() -> dict:
    """A few validation pages (never used for training), so none has to be opened from disk."""
    split = RESULTS.parents[2] / "data" / "processed" / "split.csv"
    if not split.exists():
        return {}
    d = pd.read_csv(split)
    d = d[d.split == "val"]
    samples = {}
    for kind, name in (("Malicious", "phishing"), ("Benign", "legitimate")):
        if (PAGES / f"{kind}_HTML.zip").exists():
            for i, src in enumerate(d[d.source.str.startswith(kind)].source.sample(8, random_state=1), 1):
                samples[f"Sample {name} page {i}"] = (kind, src.split("/")[1])
    return samples


def read_sample(kind: str, filename: str) -> str:
    with zipfile.ZipFile(PAGES / f"{kind}_HTML.zip") as z:
        return z.read(f"{kind}-HTML/{filename}").decode("utf-8", "ignore")


def why(clues: list[dict]):
    """Which clues moved the score, and in which direction."""
    st.subheader("Why this score")
    df = pd.DataFrame(clues)
    df["effect"] = df.points.map(lambda p: "Towards phishing" if p > 0 else "Towards legitimate")
    st.altair_chart(alt.Chart(df).mark_bar(cornerRadiusEnd=4, size=16).encode(
        x=alt.X("points:Q", title="← legitimate     effect on the score     phishing →"),
        y=alt.Y("clue:N", sort=None, title=None, axis=alt.Axis(labelLimit=320)),
        color=alt.Color("effect:N", title=None, legend=alt.Legend(orient="top", symbolStrokeWidth=0),
                        scale=alt.Scale(domain=["Towards phishing", "Towards legitimate"],
                                        range=["#d03b3b", "#3987e5"])),
        tooltip=["clue:N", alt.Tooltip("value:Q", title="This page"),
                 alt.Tooltip("typical:Q", title="Typical legitimate page"), alt.Tooltip("points:Q", title="Effect")],
    ).properties(height=34 * len(df) + 40), width="stretch")
    number = lambda v: f"{v:,.0f}" if float(v).is_integer() else f"{v:,.3f}"  # noqa: E731
    st.dataframe(pd.DataFrame({"Clue": df.clue, "This page": df.value.map(number),
                               "Typical legitimate page": df.typical.map(number), "Pushes": df.effect}),
                 hide_index=True, width="stretch")
    st.caption("The 8 strongest of 66 clues. They show what moved the score, not proof of what the page does.")


def analyse():
    st.caption("The page is read as text only. It is not displayed, executed or stored.")
    with st.form("analyse"):
        url = st.text_input("URL of the page (needed to block its domain)", key="url")
        samples = sample_pages()
        sample = st.selectbox("Sample page from the dataset", ["—", *samples], key="sample",
                              help="Without a URL above, a made-up address is used.") if samples else "—"
        upload = st.file_uploader("HTML file (two examples are in the samples folder)", type=["html", "htm"])
        pasted = st.text_area("…or paste the HTML", key="html", height=150)
        alerts = st.multiselect("Also reported by", ["suricata", "wazuh"], key="alerts",
                                help="Simulates a sensor alert until the sensors are connected.")
        if not st.form_submit_button("Analyse", key="run"):
            return
    html = upload.getvalue().decode("utf-8", "ignore") if upload else pasted
    if sample != "—" and not html.strip():
        html = read_sample(*samples[sample])
        url = url.strip() or f"http://{sample.lower().replace(' ', '-')}.example.test/"
    if not html.strip():
        st.warning("Choose a sample, provide an HTML file or paste the HTML.")
        return
    r = call("POST", "/analyze", json={"html": html, "url": url.strip() or None,
                                       "external_alerts": [{"source": s} for s in alerts]})
    if not r.is_success:
        st.error(f"Refused ({r.status_code}): {r.text[:200]}")
        return
    res = r.json()
    show = {"log": st.success, "alert": st.warning, "block": st.error}[res["action"]]
    score = "not available" if res["risk_score"] is None else f"{res['risk_score']} / 100"
    show(f"{ICONS[res['action']]} — risk score {score}")
    st.text("\n".join(res["reasons"]))
    if res["explanation"]:
        why(res["explanation"])


def performance():
    st.caption("Measured on pages the model never saw during training (held-out test set).")
    table = RESULTS / "model_comparison_test.csv"
    if table.exists():
        st.dataframe(pd.read_csv(table), hide_index=True, width="stretch")
    for png in sorted((RESULTS / "plots").glob("*.png")):
        st.image(str(png))


st.set_page_config(page_title="XDR phishing supervision", page_icon=LOGO, layout="wide")
logo, title = st.columns([1, 8], vertical_alignment="center")
logo.image(LOGO, width=96)
title.header("XDR — phishing supervision")
message = st.empty()  # always present, so a message does not move the tabs and reset the chosen one
if "flash" in st.session_state:
    kind, text = st.session_state.pop("flash")
    getattr(message, kind)(text)
try:
    health = call("GET", "/health").json()
except httpx.HTTPError:
    st.error(f"The detection API at {API} is not answering. Start it, then reload this page.")
    st.code("python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000", language="powershell")
    st.stop()
st.caption(f"Alert from risk score {health['alert_threshold'] * 100:.0f} · block from "
           f"{health['block_threshold'] * 100:.0f}, or earlier when Suricata/Wazuh confirm")
for tab, page in zip(st.tabs(["Overview", "Blocklist", "Whitelist", "Analyse a page", "Model results"]),
                     [overview, blocklist, whitelist, analyse, performance]):
    with tab:
        page()
