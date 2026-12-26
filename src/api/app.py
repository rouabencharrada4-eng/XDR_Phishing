"""REST API of the phishing detector: model -> risk score -> decision engine -> response.

    python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
    interactive documentation: http://127.0.0.1:8000/docs

It listens on this computer only. Submitted pages are read as text: nothing is executed, no URL
is fetched, and the HTML itself is not stored.
Set the environment variable XDR_API_KEY to require an X-API-Key header for unblocking and
whitelist changes. XDR_DB changes where the database is kept.
"""
from __future__ import annotations

import math
import os
import secrets
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field

from src.api.analyzer import Analyzer
from src.api.store import Store, domain_of
from src.decision.engine import decide, is_small_page, is_trusted, load_policy, load_trusted
from src.models.phishing import MODEL_PATH, PROCESSED

MAX_HTML_CHARS = 8_000_000


class ExternalAlert(BaseModel):
    source: str = Field(pattern="^(suricata|wazuh)$")
    signature: str = Field(default="", max_length=300)


class PageRequest(BaseModel):
    html: str = Field(min_length=1, max_length=MAX_HTML_CHARS)
    url: str | None = Field(default=None, max_length=2048)
    external_alerts: list[ExternalAlert] = Field(default_factory=list, max_length=50)


class FeaturesRequest(BaseModel):
    features: dict[str, float]
    url: str | None = Field(default=None, max_length=2048)
    external_alerts: list[ExternalAlert] = Field(default_factory=list, max_length=50)


class DomainRequest(BaseModel):
    domain: str = Field(min_length=1, max_length=253)


def create_app(db_path=None, analysis_timeout: float = 10.0) -> FastAPI:
    state: dict = {}

    @asynccontextmanager
    async def lifespan(_app):
        state["policy"] = load_policy()
        state["trusted"] = load_trusted()
        state["model"] = joblib.load(MODEL_PATH)
        state["store"] = Store(db_path or os.environ.get("XDR_DB") or PROCESSED / "xdr.db")
        state["analyzer"] = Analyzer(analysis_timeout)
        state["analyzer"].start()
        yield
        state["analyzer"].stop()

    app = FastAPI(title="XDR phishing detector", version="1.0", lifespan=lifespan)
    # refuse other host names (protects a local service against DNS rebinding from a web page)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    def admin(x_api_key: str | None = Header(default=None)):
        key = os.environ.get("XDR_API_KEY")
        if key and not secrets.compare_digest(x_api_key or "", key):
            raise HTTPException(401, "missing or wrong X-API-Key")

    def respond(url, result, alerts) -> dict:
        store, policy = state["store"], state["policy"]
        domain = domain_of(url)
        probability = result.get("probability")
        trusted = is_trusted(domain, state["trusted"])
        if trusted and store.unblock(domain):
            store.log("unblock", domain, action="unblock", details=["well-known site"])
        decision = decide(
            policy, probability, has_url=domain is not None,
            small_page=probability is not None and is_small_page(result["page_bytes"], result["text_chars"]),
            whitelisted=store.is_whitelisted(domain), external_alerts=bool(alerts),
            already_blocked=store.is_blocked(domain), trusted=trusted)
        if "error" in result:
            decision.reasons.append(result["error"])
        details = decision.reasons + [f"{a.source}: {a.signature}" for a in alerts]
        if decision.action == "block" and not store.is_blocked(domain):
            store.block(domain, policy.block_hours, "; ".join(details)[:500])
        store.log("analysis", url, probability, decision.level, decision.action, details)
        return {"url": url, "domain": domain,
                "class": None if probability is None else
                         "phishing" if probability >= policy.alert_threshold else "benign",
                "risk_score": None if probability is None else round(probability * 100, 1),
                "probability": probability, **decision.as_dict(), "explanation": result.get("explanation", []),
                "blocked_for_hours": policy.block_hours if decision.action == "block" else None}

    @app.get("/health")
    def health():
        p = state["policy"]
        return {"status": "ok", "features": len(state["model"]["features"]),
                "alert_threshold": p.alert_threshold, "block_threshold": p.block_threshold}

    @app.post("/analyze")
    def analyze(req: PageRequest):
        """Analyse a page from its HTML (the normal use)."""
        return respond(req.url, state["analyzer"].analyze(req.html), req.external_alerts)

    @app.post("/analyze/features")
    def analyze_features(req: FeaturesRequest):
        """Score features already extracted by a pipeline."""
        names = state["model"]["features"]
        missing = [n for n in names if n not in req.features]
        if missing:
            raise HTTPException(422, f"{len(missing)} features missing, e.g. {missing[:5]}")
        row = {n: req.features[n] for n in names}
        if not all(math.isfinite(v) and v >= 0 for v in row.values()):
            raise HTTPException(422, "features must be finite and not negative")
        p = float(state["model"]["model"].predict_proba(pd.DataFrame([row]))[0, 1])
        return respond(req.url, {"probability": p, "page_bytes": row["file_size"], "text_chars": row["x_text_len"]},
                       req.external_alerts)

    @app.get("/events")
    def events(limit: int = Query(100, ge=1, le=1000)):
        return state["store"].events(limit)

    @app.get("/blocklist")
    def blocklist():
        return state["store"].blocklist()

    @app.delete("/blocklist/{domain}", dependencies=[Depends(admin)])
    def unblock(domain: str):
        """Undo a block (rollback)."""
        if not state["store"].unblock(domain.lower()):
            raise HTTPException(404, "domain is not blocked")
        state["store"].log("unblock", domain, action="unblock")
        return {"unblocked": domain.lower()}

    @app.get("/whitelist")
    def whitelist():
        return state["store"].whitelist()

    @app.post("/whitelist", dependencies=[Depends(admin)])
    def allow(req: DomainRequest):
        domain = domain_of(req.domain)
        if not domain or "." not in domain:
            raise HTTPException(422, "not a valid domain")
        state["store"].allow(domain)
        state["store"].log("whitelist_add", domain, action="allow")
        return {"whitelisted": domain}

    @app.delete("/whitelist/{domain}", dependencies=[Depends(admin)])
    def disallow(domain: str):
        if not state["store"].disallow(domain.lower()):
            raise HTTPException(404, "domain is not on the whitelist")
        state["store"].log("whitelist_remove", domain, action="remove")
        return {"removed": domain.lower()}

    return app


app = create_app()
