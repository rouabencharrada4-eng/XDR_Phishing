"""Decision engine: turns the model's probability into a graded response (spec section 4.6).

  low score                                  -> log only
  medium score                               -> alert and monitor
  high score, or model + Suricata/Wazuh      -> temporary domain block with an expiry date

Safety rules:
  - a whitelisted domain is never blocked;
  - a very small or nearly text-less page is never blocked on the model alone (on the test set the
    model wrongly flagged about half of the benign pages under 2 KB);
  - a page that cannot be analysed raises an alert (it is not silently treated as safe).

The block threshold is chosen on the VAL pages only: the lowest score at which at most
MAX_BENIGN_BLOCKED of benign pages would be blocked.

    python -m src.decision.engine      # recompute data/processed/policy.json
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import joblib
import numpy as np

from src.models.phishing import MODEL_PATH, PROCESSED, load_data

POLICY_PATH = PROCESSED / "policy.json"
MAX_BENIGN_BLOCKED = 0.01
TRUSTED_PATH = PROCESSED / "trusted_domains.txt"
SMALL_PAGE_BYTES = 2000
SMALL_PAGE_TEXT = 60


@dataclass
class Policy:
    alert_threshold: float
    block_threshold: float
    block_hours: int = 24


@dataclass
class Decision:
    level: str  # low / medium / high / unknown
    action: str  # log / alert / block
    reasons: list[str]

    def as_dict(self) -> dict:
        return asdict(self)


def is_small_page(page_bytes: float, text_chars: float) -> bool:
    return page_bytes < SMALL_PAGE_BYTES or text_chars < SMALL_PAGE_TEXT


def load_trusted() -> frozenset[str]:
    lines = TRUSTED_PATH.read_text(encoding="utf-8").splitlines()
    return frozenset(s.strip().lower() for s in lines if s.strip() and not s.startswith("#"))


def is_trusted(domain: str | None, trusted: frozenset[str]) -> bool:
    """Exact host match, with or without "www."."""
    return bool(domain) and domain.removeprefix("www.") in trusted


def decide(policy: Policy, probability: float | None, *, has_url: bool, small_page: bool = False,
           whitelisted: bool = False, external_alerts: bool = False, already_blocked: bool = False,
           trusted: bool = False) -> Decision:
    if whitelisted:
        return Decision("low", "log", ["domain is on the whitelist"])
    if trusted:
        if external_alerts:
            return Decision("medium", "alert", ["well-known site, but Suricata/Wazuh raised an alert"])
        return Decision("low", "log", ["well-known site: the model's score is not used"])
    if already_blocked:
        return Decision("high", "block", ["domain is already on the blocklist"])
    if probability is None:
        return Decision("unknown", "alert", ["page could not be analysed"])

    reasons = [f"model phishing probability {probability:.3f}"]
    suspicious = probability >= policy.alert_threshold
    if suspicious and external_alerts:
        level, action = "high", "block"
        reasons.append("confirmed by Suricata/Wazuh alert")
    elif probability >= policy.block_threshold:
        level, action = "high", "block"
        if small_page:
            level, action = "medium", "alert"
            reasons.append("page too small to block on the model alone")
    elif suspicious:
        level, action = "medium", "alert"
    elif external_alerts:
        level, action = "medium", "alert"
        reasons.append("Suricata/Wazuh alert, although the model sees little risk")
    else:
        level, action = "low", "log"
    if action == "block" and not has_url:
        action = "alert"
        reasons.append("no URL given, so nothing can be blocked")
    return Decision(level, action, reasons)


def load_policy() -> Policy:
    return Policy(**json.loads(POLICY_PATH.read_text()))


def build_policy() -> Policy:
    bundle = joblib.load(MODEL_PATH)
    d = load_data()
    v = d[d.split == "val"]
    p = bundle["model"].predict_proba(v[bundle["features"]])[:, 1]
    benign = v.label.values == 0
    big = ~((v.file_size.values < SMALL_PAGE_BYTES) | (v.x_text_len.values < SMALL_PAGE_TEXT))
    threshold = next(t for t in np.arange(0.50, 1.0, 0.01) if ((p >= t) & big)[benign].mean() <= MAX_BENIGN_BLOCKED)
    policy = Policy(alert_threshold=float(bundle["threshold"]), block_threshold=round(float(threshold), 2))
    POLICY_PATH.write_text(json.dumps(asdict(policy), indent=2))
    blocked = (p >= policy.block_threshold) & big
    print(f"{policy}\nval: benign blocked {blocked[benign].mean():.2%} | phishing blocked {blocked[~benign].mean():.1%} "
          f"| phishing blocked or alerted {(p >= policy.alert_threshold)[~benign].mean():.1%}")
    return policy


if __name__ == "__main__":
    build_policy()
