"""Build the clean phishing dataset: data/processed/html_clean.csv.

Steps: drop the ID column, drop the redundant column external_links_count (identical to
external_link_count), remove feature vectors that carry both labels (contradictory), then remove
exact duplicate feature vectors (same page structure, mostly phishing-kit copies).
`source` keeps the original file name for traceability only; it is not a feature.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "raw" / "pages" / "HTML_All_Features.csv"
OUT = ROOT / "data" / "processed" / "html_clean.csv"


def build() -> pd.DataFrame:
    d = pd.read_csv(SRC)
    d["source"] = d.pop("file_path").str.extract(r"/((?:Malicious|Benign)-\d+/[^/]+)$")[0]
    d = d.drop(columns=["external_links_count"])
    feats = [c for c in d.columns if c not in ("label", "source")]
    n0 = len(d)
    conflict = d.groupby(feats).label.transform("nunique") > 1
    d = d[~conflict]
    n1 = len(d)
    d = d.drop_duplicates(subset=feats).reset_index(drop=True)
    print(f"raw {n0} | contradictory removed {n0 - n1} | duplicates removed {n1 - len(d)} | clean {len(d)}")
    print(d.label.value_counts().rename({0: "benign", 1: "phishing"}).to_dict())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT, index=False)
    return d


if __name__ == "__main__":
    build()
