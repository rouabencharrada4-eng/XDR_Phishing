"""Why the model gave a page its score.

XGBoost can split one score into the contribution of each feature (SHAP values). A positive
contribution pushed this page towards "phishing", a negative one towards "legitimate". They show
what moved the score; they do not prove what the page does.
"""
from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd
import xgboost as xgb

from src.models.phishing import PROCESSED

TYPICAL_PATH = PROCESSED / "typical.json"

LABELS = {
    "file_size": "Page size (characters)", "line_count": "Number of lines of code",
    "entropy": "Randomness of the code", "script_entropy": "Randomness of the scripts",
    "tag_count": "Number of HTML tags", "unique_tag_count": "Different kinds of HTML tags",
    "script_count": "Number of scripts", "form_count": "Number of forms", "iframe_count": "Embedded frames",
    "hidden_iframe_count": "Hidden frames", "mailto_link_count": "E-mail links",
    "base64_string_count": "Encoded (base64) blocks", "html_comment_count": "Comments in the code",
    "max_tag_nesting_depth": "Deepest nesting of tags", "eval_in_script_blocks": "Scripts that run text as code (eval)",
    "function_count": "Script functions", "total_script_characters": "Amount of script code",
    "suspicious_word_count": "Words such as login, verify, bank",
    "keywords_to_words_ratio": "Share of words such as login, verify, bank",
    "whitespace_ratio": "Share of spaces in the text", "escaped_char_count": "Disguised (escaped) characters",
    "hex_encoding_rate": "Share of disguised characters", "noscript_count": "'No script' fallbacks",
    "embedded_js_count": "Scripts written inside the page", "external_js_count": "Scripts loaded from files",
    "internal_link_count": "Links within the same site", "external_link_count": "Links to other sites",
    "img_count": "Number of images", "html_whitespace_ratio": "Share of spaces in the code",
    "redirect_mechanism_count": "Automatic redirections", "event_attachment_count": "Actions triggered by clicks etc.",
    "object_tag_count": "Embedded objects", "url_digit_count": "Digits in links",
    "url_punct_char_count": "Punctuation in links", "url_avg_length": "Average link length",
    "url_avg_subdomain_count": "Average dots in link host names",
    "hostname_digit_ratio_avg": "Share of digits in host names", "min_link_length": "Shortest link length",
    "max_link_length": "Longest link length", "x_n_password": "Password boxes", "x_n_input": "Input boxes",
    "x_n_hidden_input": "Hidden input fields", "x_n_email_input": "E-mail boxes", "x_n_submit": "Submit buttons",
    "x_form_abs": "Forms sending data to a full web address", "x_form_php": "Forms sending data to a .php script",
    "x_form_empty": "Forms with no destination", "x_title_len": "Title length",
    "x_text_len": "Visible text (characters)", "x_text_ratio": "Share of the page that is visible text",
    "x_null_href": "Links that go nowhere", "x_null_href_ratio": "Share of links that go nowhere",
    "x_n_ext_domains": "Different outside sites referenced", "x_top_domain_share": "Share of the most used outside site",
    "x_brands_title": "Brand names in the title", "x_brands_text": "Brand names in the text",
    "x_obf": "Code-hiding functions", "x_meta_refresh": "Page reloads or redirects by itself",
    "x_favicon": "Has a site icon", "x_copyright": "Has a copyright notice", "x_mirrored": "Marked as a copied site",
    "x_n_meta": "Page description tags", "x_n_og": "Social-media preview tags",
    "x_analytics": "Visitor statistics tool", "x_ldjson": "Search-engine data block", "x_n_css": "Style sheets",
}


@lru_cache(maxsize=1)
def typical_values() -> dict:
    """Median of every feature over the legitimate TRAINING pages (computed once, then cached)."""
    if not TYPICAL_PATH.exists():
        from src.models.phishing import feature_columns, load_data

        d = load_data()
        medians = d[(d.split == "train") & (d.label == 0)][feature_columns(d)].median()
        TYPICAL_PATH.write_text(json.dumps(medians.to_dict(), indent=1))
    return json.loads(TYPICAL_PATH.read_text())


def explain(model, row: pd.DataFrame, top: int = 8) -> list[dict]:
    """The `top` clues that moved the score of the one-row table `row` the most."""
    points = model.get_booster().predict(xgb.DMatrix(row), pred_contribs=True)[0][:-1]  # last one is the base value
    typical = typical_values()
    order = sorted(range(len(points)), key=lambda i: -abs(points[i]))[:top]
    return [{"clue": LABELS.get(row.columns[i], row.columns[i]), "value": float(row.iat[0, i]),
             "typical": typical[row.columns[i]], "points": round(float(points[i]), 3)} for i in order]
