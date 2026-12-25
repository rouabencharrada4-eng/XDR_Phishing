"""Extra phishing features computed from raw HTML, on top of the dataset's 39 features.

They target what the original features miss: login forms (password / e-mail inputs, where the
form posts), how much real content the page has, how many outside sites it links to, signs of a
real maintained site (analytics, Open Graph metadata, favicon, copyright) and brand names.

Pages are read as text with regular expressions only: nothing is executed or fetched.

Run as a script to compute them for every page of data/processed/html_clean.csv, reading the
pages straight from the two zips (nothing is unpacked to disk):
    python -m src.models.html_extra_features
"""
from __future__ import annotations

import re
import time
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PAGES = ROOT / "data" / "raw" / "pages"
CLEAN = ROOT / "data" / "processed" / "html_clean.csv"
OUT = ROOT / "data" / "processed" / "html_extra.csv"

_I = re.I
_R = {
    "password": re.compile(r"<input[^>]*?type\s*=\s*[\"']?password", _I),
    "input": re.compile(r"<input\b", _I),
    "hidden_input": re.compile(r"<input[^>]*?type\s*=\s*[\"']?hidden", _I),
    "email_input": re.compile(r"<input[^>]*?type\s*=\s*[\"']?email", _I),
    "submit": re.compile(r"type\s*=\s*[\"']?submit", _I),
    "form": re.compile(r"<form\b[^>]*>", _I),
    "action": re.compile(r"action\s*=\s*[\"']?([^\"'\s>]*)", _I),
    "title": re.compile(r"<title[^>]*>(.*?)</title>", _I | re.S),
    "script": re.compile(r"<(script|style)\b.*?</\1\s*>", _I | re.S),
    "tag": re.compile(r"<[^>]+>"),
    "href": re.compile(r"href\s*=", _I),
    "null_href": re.compile(r"href\s*=\s*[\"'](?:#[^\"']*|javascript:[^\"']*|)[\"']", _I),
    "ref": re.compile(r"(?:href|src|action)\s*=\s*[\"']?\s*(?:https?:)?//([^/\"'\s>?#:]+)", _I),
    "obf": re.compile(r"unescape\(|document\.write\(|fromcharcode|atob\(", _I),
    "meta_refresh": re.compile(r"http-equiv\s*=\s*[\"']?refresh", _I),
    "favicon": re.compile(r"rel\s*=\s*[\"'][^\"']*icon", _I),
    "copyright": re.compile(r"©|&copy;|copyright", _I),
    "mirrored": re.compile(r"mirrored from|saved from url|httrack", _I),
    "meta": re.compile(r"<meta\b", _I),
    "og": re.compile(r"property\s*=\s*[\"']og:", _I),
    "analytics": re.compile(r"google-analytics|googletagmanager|gtag\(|fbq\(|hotjar|matomo", _I),
    "ldjson": re.compile(r"application/ld\+json", _I),
    "css": re.compile(r"rel\s*=\s*[\"']?stylesheet", _I),
    "ws": re.compile(r"\s+"),
}
BRANDS = ["paypal", "apple", "icloud", "microsoft", "office ?365", "outlook", "onedrive", "sharepoint",
          "amazon", "netflix", "facebook", "instagram", "whatsapp", "google", "gmail", "yahoo", "linkedin",
          "dropbox", "docusign", "adobe", "dhl", "fedex", "ups", "usps", "chase", "wells fargo",
          "bank of america", "citi", "hsbc", "santander", "barclays", "binance", "coinbase", "metamask",
          "steam", "ebay", "telegram", "spotify", "at&t", "verizon", "webmail", "roundcube", "cpanel",
          "orange", "sfr", "la poste", "credit agricole"]
_BRAND = re.compile(r"\b(" + "|".join(BRANDS) + r")\b", _I)


def extract_extra_features(html: str | bytes) -> dict:
    """27 extra features (all prefixed x_) for one page."""
    t = html.decode("utf-8", errors="ignore") if isinstance(html, bytes) else html
    n = max(len(t), 1)
    m = _R["title"].search(t)
    title = _R["ws"].sub(" ", m.group(1)).strip() if m else ""
    visible = _R["ws"].sub(" ", _R["tag"].sub(" ", _R["script"].sub(" ", t))).strip()
    actions = []
    for f in _R["form"].findall(t):
        a = _R["action"].search(f)
        actions.append(a.group(1) if a else "")
    hosts = Counter(h.lower() for h in _R["ref"].findall(t))
    n_hosts = sum(hosts.values())
    n_href = len(_R["href"].findall(t))
    n_null = len(_R["null_href"].findall(t))
    return {
        "x_n_password": len(_R["password"].findall(t)),
        "x_n_input": len(_R["input"].findall(t)),
        "x_n_hidden_input": len(_R["hidden_input"].findall(t)),
        "x_n_email_input": len(_R["email_input"].findall(t)),
        "x_n_submit": len(_R["submit"].findall(t)),
        "x_form_abs": sum(a.lower().startswith(("http", "//")) for a in actions),
        "x_form_php": sum(".php" in a.lower() for a in actions),
        "x_form_empty": sum(a in ("", "#") for a in actions),
        "x_title_len": len(title),
        "x_text_len": len(visible),
        "x_text_ratio": len(visible) / n,
        "x_null_href": n_null,
        "x_null_href_ratio": n_null / n_href if n_href else 0,
        "x_n_ext_domains": len(hosts),
        "x_top_domain_share": max(hosts.values()) / n_hosts if n_hosts else 0,
        "x_brands_title": len({b.lower() for b in _BRAND.findall(title)}),
        "x_brands_text": len({b.lower() for b in _BRAND.findall(visible[:5000])}),
        "x_obf": len(_R["obf"].findall(t)),
        "x_meta_refresh": len(_R["meta_refresh"].findall(t)),
        "x_favicon": int(bool(_R["favicon"].search(t))),
        "x_copyright": int(bool(_R["copyright"].search(t))),
        "x_mirrored": int(bool(_R["mirrored"].search(t))),
        "x_n_meta": len(_R["meta"].findall(t)),
        "x_n_og": len(_R["og"].findall(t)),
        "x_analytics": int(bool(_R["analytics"].search(t))),
        "x_ldjson": int(bool(_R["ldjson"].search(t))),
        "x_n_css": len(_R["css"].findall(t)),
    }


EXTRA_FEATURES = list(extract_extra_features("").keys())


def build() -> pd.DataFrame:
    """Compute the extra features for every clean page, reading pages from the zips."""
    sources = pd.read_csv(CLEAN, usecols=["source"]).source
    zips = {"Malicious": zipfile.ZipFile(PAGES / "Malicious_HTML.zip"),
            "Benign": zipfile.ZipFile(PAGES / "Benign_HTML.zip")}
    rows, t0 = [], time.time()
    for i, src in enumerate(sources, 1):
        folder, fn = src.split("/")
        kind = folder.split("-")[0]
        html = zips[kind].read(f"{kind}-HTML/{fn}")
        rows.append({"source": src, **extract_extra_features(html)})
        if i % 2000 == 0:
            print(f"{i}/{len(sources)} pages, {time.time() - t0:.0f}s")
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(f"done: {len(out)} pages, {len(EXTRA_FEATURES)} features -> {OUT}")
    return out


if __name__ == "__main__":
    build()
