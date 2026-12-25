"""Page analysis in a separate process that can be killed.

The feature extractors use regular expressions that become extremely slow on some malformed
pages (an 80 KB crafted page took over 40 s), so anyone could stall the detector. Each analysis
therefore has a time limit; when it is exceeded the worker process is killed and restarted.
"""
from __future__ import annotations

import multiprocessing as mp
import threading


def _worker(conn):
    import joblib
    import pandas as pd

    from src.models.explain import explain
    from src.models.html_extra_features import extract_extra_features
    from src.models.html_features import extract_features
    from src.models.phishing import MODEL_PATH

    bundle = joblib.load(MODEL_PATH)
    conn.send("ready")
    while True:
        html = conn.recv()
        try:
            f = {**extract_features(html), **extract_extra_features(html)}
            row = pd.DataFrame([f])[bundle["features"]]
            p = float(bundle["model"].predict_proba(row)[0, 1])
            conn.send({"probability": p, "page_bytes": f["file_size"], "text_chars": f["x_text_len"],
                       "explanation": explain(bundle["model"], row)})
        except Exception as e:  # report it; the caller turns it into an alert
            conn.send({"error": f"{type(e).__name__}: {e}"[:200]})


class Analyzer:
    def __init__(self, timeout: float = 10.0):
        self.timeout = timeout
        self._lock = threading.Lock()
        self._proc = self._conn = None

    def start(self):
        ctx = mp.get_context("spawn")
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=_worker, args=(child,), daemon=True)
        self._proc.start()
        child.close()
        if not self._conn.poll(120) or self._conn.recv() != "ready":
            raise RuntimeError("analysis worker did not start")

    def stop(self):
        if self._proc is not None:
            self._proc.kill()
            self._proc.join(5)
            self._conn.close()
            self._proc = None

    def analyze(self, html: str) -> dict:
        """{'probability', 'page_bytes', 'text_chars', 'explanation'} or {'error'}."""
        with self._lock:
            if self._proc is None or not self._proc.is_alive():
                self.stop()
                self.start()
            self._conn.send(html)
            if not self._conn.poll(self.timeout):
                self.stop()
                self.start()
                return {"error": f"analysis exceeded {self.timeout:g} s"}
            try:
                return self._conn.recv()
            except EOFError:
                self.stop()
                return {"error": "analysis worker crashed"}
