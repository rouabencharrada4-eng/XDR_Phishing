"""Raw HTML -> the 40 features of data/raw/pages/HTML_All_Features.csv.

Faithful port of the dataset authors' HTML_Feature_Extraction.ipynb (CIC, UNB; CC BY-NC 4.0),
with the same logic, only refactored into importable functions. Requires beautifulsoup4.
Pages are parsed as text only; nothing in them is executed or fetched.
"""
from __future__ import annotations

import math
import re
import sys
import warnings
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

REDIRECT_PATTERNS = [
    r'<meta\s+http-equiv=["\']refresh["\']', r"window\.location", r"document\.location",
    r"location\.replace", r"location\.assign", r"top\.location",
]
SUSPICIOUS_KEYWORDS = ["login", "password", "verify", "account", "secure", "bank"]


def calculate_entropy(text) -> float:
    if not text:
        return 0
    probs = [n / len(text) for n in Counter(text).values()]
    return -sum(p * math.log2(p) for p in probs)


def max_tag_depth_recursive(tag) -> int:
    """The authors' original definition. Crashes (RecursionError) on very deeply nested pages."""
    if not hasattr(tag, "contents") or not tag.contents:
        return 1
    return 1 + max((max_tag_depth_recursive(c) for c in tag.contents if hasattr(c, "name")), default=0)


def max_tag_depth(root) -> int:
    """Same result as max_tag_depth_recursive, computed without recursion, so a page with
    thousands of nested tags cannot crash the extractor (an easy evasion otherwise)."""
    depth: dict[int, int] = {}
    stack = [(root, False)]
    while stack:
        node, done = stack.pop()
        kids = [c for c in node.contents if hasattr(c, "name")] if hasattr(node, "contents") and node.contents else None
        if kids is None:
            depth[id(node)] = 1
        elif done:
            depth[id(node)] = 1 + max((depth[id(c)] for c in kids), default=0)
        else:
            stack.append((node, True))
            stack.extend((c, False) for c in kids)
    return depth[id(root)]


def _url_features(all_links) -> dict:
    valid = [l for l in all_links if l]
    host = lambda l: urlparse(l).hostname  # noqa: E731
    lengths = [len(l) for l in valid]
    ratios = [sum(c.isdigit() for c in host(l)) / len(host(l)) if host(l) else 0 for l in valid]
    return {
        "url_digit_count": sum(sum(c.isdigit() for c in l) for l in valid),
        "url_punct_char_count": sum(sum(c in "/.-_=?;&" for c in l) for l in valid),
        "url_avg_length": sum(lengths) / len(lengths) if lengths else 0,
        "url_avg_subdomain_count": (sum(host(l).count(".") if host(l) else 0 for l in valid) / len(valid)
                                    if valid else 0),
        "hostname_digit_ratio_avg": sum(ratios) / len(ratios) if ratios else 0,
        "min_link_length": min(lengths) if lengths else 0,
        "max_link_length": max(lengths) if lengths else 0,
    }


def _features_from_normalised_html(html: str) -> dict:
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text()
    script_text = "\n".join(s.get_text() for s in soup.find_all("script"))
    all_links = [a.get("href") or a.get("src")
                 for a in soup.find_all(["a", "link", "script", "iframe", "img"])
                 if a.get("href") or a.get("src")]
    total_words = len(re.findall(r"\w+", text))
    hidden = [i for i in soup.find_all("iframe")
              if i.get("style", "").find("display:none") != -1
              or i.get("height") == "0" or i.get("width") == "0"]
    suspicious = sum(text.lower().count(w) for w in SUSPICIOUS_KEYWORDS)
    esc = r"(\\x[0-9a-fA-F]{2}|&#x[0-9a-fA-F]+;)"

    f = {
        "file_size": len(html),
        "line_count": html.count("\n"),
        "entropy": calculate_entropy(html),
        "script_entropy": calculate_entropy(script_text),
        "tag_count": len(soup.find_all()),
        "unique_tag_count": len(set(t.name for t in soup.find_all())),
        "script_count": len(soup.find_all("script")),
        "form_count": len(soup.find_all("form")),
        "iframe_count": len(soup.find_all("iframe")),
        "hidden_iframe_count": len(hidden),
        "external_links_count": sum(1 for l in all_links if urlparse(l).netloc),
        "mailto_link_count": sum(1 for l in all_links if l and l.startswith("mailto:")),
        "base64_string_count": len(re.findall(r"(?:[A-Za-z0-9+/]{4}){10,}", html)),
        "html_comment_count": html.count("<!--"),
        "max_tag_nesting_depth": max_tag_depth(soup),
        "eval_in_script_blocks": script_text.lower().count("eval("),
        "function_count": len(re.findall(r"\bfunction\b", script_text, re.IGNORECASE)),
        "total_script_characters": len(script_text),
        "suspicious_word_count": suspicious,
        "keywords_to_words_ratio": suspicious / total_words if total_words else 0,
        "whitespace_ratio": text.count(" ") / len(text) if text else 0,
        "escaped_char_count": len(re.findall(esc, html)),
        "hex_encoding_rate": len(re.findall(esc, html)) / len(html) if html else 0,
        "noscript_count": len(soup.find_all("noscript")),
        "embedded_js_count": sum(1 for s in soup.find_all("script") if not s.get("src")),
        "external_js_count": sum(1 for s in soup.find_all("script") if s.get("src")),
        "internal_link_count": sum(1 for l in all_links if l and not urlparse(l).netloc),
        "external_link_count": sum(1 for l in all_links if l and urlparse(l).netloc),
        "img_count": len(soup.find_all("img")),
        "html_whitespace_ratio": html.count(" ") / len(html) if html else 0,
        "redirect_mechanism_count": sum(len(re.findall(p, html, re.IGNORECASE)) for p in REDIRECT_PATTERNS),
        "event_attachment_count": len(re.findall(r"on\w+=", html, re.IGNORECASE)),
        "object_tag_count": len(soup.find_all("object")),
    }
    f.update(_url_features(all_links))
    return f


def extract_features(html: str | bytes) -> dict:
    """Features of one page. Like the authors' pipeline, the HTML is re-serialised by the
    parser first (str(BeautifulSoup(html))) and the features are computed on that."""
    if isinstance(html, bytes):
        html = html.decode("utf-8", errors="ignore")
    if len(html.strip()) < 100:
        raise ValueError("File too small or empty")
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, 20000))
    try:
        return _features_from_normalised_html(str(BeautifulSoup(html, "html.parser")))
    finally:
        sys.setrecursionlimit(old)


def extract_features_from_file(path: str | Path) -> dict:
    return extract_features(Path(path).read_text(encoding="utf-8", errors="ignore"))
