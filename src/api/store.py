"""SQLite storage for the audit log, the temporary blocklist and the whitelist.

A "block" is an entry in this blocklist. Enforcing it on the network (Suricata, Wazuh Active
Response, iptables) is a separate integration step; nothing here changes the computer's firewall.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse


def domain_of(value: str | None) -> str | None:
    """Host name of a URL or bare domain, lower-cased; None if there is none."""
    if not value or not value.strip():
        return None
    v = value.strip()
    try:
        host = urlparse(v if "//" in v else "//" + v).hostname
    except ValueError:
        return None
    return host.rstrip(".").lower() if host else None


def now() -> datetime:
    return datetime.now(timezone.utc)


class Store:
    def __init__(self, path: Path | str):
        self.path = str(path)
        self._run("""CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, time TEXT, kind TEXT,
                     url TEXT, domain TEXT, probability REAL, level TEXT, action TEXT, details TEXT)""")
        self._run("CREATE TABLE IF NOT EXISTS blocklist(domain TEXT PRIMARY KEY, created TEXT, expires TEXT, reason TEXT)")
        self._run("CREATE TABLE IF NOT EXISTS whitelist(domain TEXT PRIMARY KEY, created TEXT)")

    def _run(self, sql: str, args: tuple = ()) -> tuple[list[dict], int]:
        with closing(sqlite3.connect(self.path, timeout=10)) as con:
            con.row_factory = sqlite3.Row
            with con:
                cur = con.execute(sql, args)
                return [dict(r) for r in cur.fetchall()], cur.rowcount

    # ---- audit log
    def log(self, kind, url=None, probability=None, level=None, action=None, details=None):
        self._run("INSERT INTO events(time,kind,url,domain,probability,level,action,details) VALUES(?,?,?,?,?,?,?,?)",
                  (now().isoformat(), kind, url, domain_of(url), probability, level, action, json.dumps(details or [])))

    def events(self, limit: int = 100) -> list[dict]:
        rows, _ = self._run("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))
        return [{**r, "details": json.loads(r["details"])} for r in rows]

    # ---- blocklist
    def block(self, domain: str, hours: int, reason: str):
        self._run("INSERT OR REPLACE INTO blocklist VALUES(?,?,?,?)",
                  (domain, now().isoformat(), (now() + timedelta(hours=hours)).isoformat(), reason))

    def unblock(self, domain: str) -> bool:
        return self._run("DELETE FROM blocklist WHERE domain=?", (domain,))[1] > 0

    def blocklist(self) -> list[dict]:
        return self._run("SELECT * FROM blocklist WHERE expires > ? ORDER BY created DESC", (now().isoformat(),))[0]

    def is_blocked(self, domain: str | None) -> bool:
        return bool(domain) and any(r["domain"] == domain for r in self.blocklist())

    # ---- whitelist (a listed domain also covers its sub-domains)
    def whitelist(self) -> list[str]:
        return [r["domain"] for r in self._run("SELECT domain FROM whitelist ORDER BY domain")[0]]

    def allow(self, domain: str):
        self._run("INSERT OR REPLACE INTO whitelist VALUES(?,?)", (domain, now().isoformat()))
        self.unblock(domain)

    def disallow(self, domain: str) -> bool:
        return self._run("DELETE FROM whitelist WHERE domain=?", (domain,))[1] > 0

    def is_whitelisted(self, domain: str | None) -> bool:
        return bool(domain) and any(domain == w or domain.endswith("." + w) for w in self.whitelist())
