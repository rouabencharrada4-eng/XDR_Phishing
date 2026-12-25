"""Freeze the 70/15/15 train/val/test split of data/processed/html_clean.csv.

Writes data/processed/split.csv with columns source,label,split. The test portion is the
15% held out during exploration (stratified, random_state=42) and must only be used once,
for the final evaluation. Validation (15% of all pages) is taken from the remaining 85%.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "data" / "processed" / "html_clean.csv"
OUT = ROOT / "data" / "processed" / "split.csv"
SEED = 42


def build() -> pd.DataFrame:
    d = pd.read_csv(CLEAN, usecols=["source", "label"])
    idx = np.arange(len(d))
    dev, test = train_test_split(idx, test_size=0.15, stratify=d.label, random_state=SEED)
    train, val = train_test_split(dev, test_size=0.15 / 0.85, stratify=d.label.iloc[dev], random_state=SEED)
    d["split"] = ""
    d.loc[train, "split"], d.loc[val, "split"], d.loc[test, "split"] = "train", "val", "test"
    d.to_csv(OUT, index=False)
    return d


def load_split() -> pd.DataFrame:
    return pd.read_csv(OUT)


if __name__ == "__main__":
    s = build()
    print(pd.crosstab(s.split, s.label, margins=True))
