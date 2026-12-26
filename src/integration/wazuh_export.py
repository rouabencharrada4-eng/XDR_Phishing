"""Copy the detector's events to a JSON-lines file that Wazuh reads.

    python src/integration/wazuh_export.py
"""
import json
import time
from pathlib import Path

import httpx

API = "http://127.0.0.1:8000"
LOG_DIR = Path(__file__).resolve().parents[2] / "lab" / "logs"
LOG_FILE = LOG_DIR / "xdr_events.json"
STATE_FILE = LOG_DIR / "last_id.txt"


def to_line(event: dict) -> str:
    probability = event["probability"]
    return json.dumps({"xdr": {
        "app": "phishing",
        "event_id": str(event["id"]),
        "time": event["time"],
        "kind": event["kind"],
        "action": event["action"] or "none",
        "domain": event["domain"] or "unknown",
        "url": event["url"] or "",
        "score": "none" if probability is None else str(round(probability * 100, 1)),
        "details": "; ".join(event["details"]),
    }})


def export_new_events(last_id: int) -> int:
    response = httpx.get(f"{API}/events", params={"limit": 1000}, timeout=10)
    response.raise_for_status()
    events = response.json()
    if events and max(e["id"] for e in events) < last_id:  # the database was recreated
        last_id = 0
    new = sorted((e for e in events if e["id"] > last_id), key=lambda e: e["id"])
    if not new:
        return last_id
    with LOG_FILE.open("a", encoding="utf-8", newline="\n") as f:
        for event in new:
            f.write(to_line(event) + "\n")
    last_id = new[-1]["id"]
    STATE_FILE.write_text(str(last_id))
    print(f"Sent {len(new)} event(s) to Wazuh")
    return last_id


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    last_id = int(STATE_FILE.read_text()) if STATE_FILE.exists() else 0
    print("Watching for new events. Press Ctrl+C to stop.")
    while True:
        try:
            last_id = export_new_events(last_id)
        except httpx.HTTPError as error:
            print(f"API not reachable: {error}")
        time.sleep(3)


if __name__ == "__main__":
    main()