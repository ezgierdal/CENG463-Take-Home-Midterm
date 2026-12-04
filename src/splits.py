"""Fixed, saved partitions for the classification study (Q1, Q2, Q4, Q5).

Order of operations (nothing is fitted before step 3):
  1. load + row-wise cleaning           (src.data.load_bank)
  2. drop exact duplicate rows          (so no row can appear in two partitions)
  3. stratified subsample to BANK_SUBSAMPLE_N rows (seeded, documented)
  4. stratified 60/20/20 train/val/test split (seeded)
  5. row ids of each partition saved to data/splits/bank_splits.json
Every later notebook calls `get_bank_splits()` and therefore uses identical rows.
"""
from __future__ import annotations

import json

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (SEED, SPLITS, BANK_TARGET, BANK_SUBSAMPLE_N,
                     TRAIN_FRAC, VAL_FRAC, TEST_FRAC)
from .data import load_bank

SPLIT_FILE = SPLITS / "bank_splits.json"


def prepare_bank_frame(keep_duration: bool = False) -> pd.DataFrame:
    """Steps 1-3. The returned index (`row_id`) refers to the original CSV row."""
    df = load_bank(keep_duration=True)
    df.index.name = "row_id"
    # Only exact full-row duplicates (all published columns incl. duration) are removed:
    # rows that differ only in `duration` are most likely different calls/clients that
    # share coarse attributes, so they are kept (and reported in the Q1 audit).
    df = df[~df.duplicated(keep="first")]
    if BANK_SUBSAMPLE_N is not None and len(df) > BANK_SUBSAMPLE_N:
        df, _ = train_test_split(df, train_size=BANK_SUBSAMPLE_N,
                                 stratify=df[BANK_TARGET], random_state=SEED)
        df = df.sort_index()
    if not keep_duration:
        df = df.drop(columns=["duration"])
    return df


def make_bank_splits(df: pd.DataFrame, seed: int = SEED) -> dict[str, list[int]]:
    y = df[BANK_TARGET]
    idx_train, idx_tmp = train_test_split(df.index, train_size=TRAIN_FRAC,
                                          stratify=y, random_state=seed)
    rel_val = VAL_FRAC / (VAL_FRAC + TEST_FRAC)
    idx_val, idx_test = train_test_split(idx_tmp, train_size=rel_val,
                                         stratify=y.loc[idx_tmp], random_state=seed)
    return {"train": sorted(map(int, idx_train)),
            "val": sorted(map(int, idx_val)),
            "test": sorted(map(int, idx_test))}


def get_bank_splits(keep_duration: bool = False, recreate: bool = False):
    """Return dict with X_train, X_val, X_test, y_train, y_val, y_test (+ ids)."""
    df = prepare_bank_frame(keep_duration=keep_duration)
    if recreate or not SPLIT_FILE.exists():
        ids = make_bank_splits(df)
        SPLIT_FILE.write_text(json.dumps({"seed": SEED, **ids}))
    ids = json.loads(SPLIT_FILE.read_text())
    out = {}
    for part in ("train", "val", "test"):
        sub = df.loc[ids[part]]
        out[f"X_{part}"] = sub.drop(columns=[BANK_TARGET])
        out[f"y_{part}"] = sub[BANK_TARGET]
    return out


# ----------------------------------------------------------------------------- Ames (Q3)
AMES_SPLIT_FILE = SPLITS / "ames_splits.json"


def get_ames_splits(recreate: bool = False):
    """60/20/20 split of Ames, stratified on SalePrice deciles (so every partition covers the
    whole price range). Decile edges are used only to assign rows, never as model input."""
    from .data import load_ames_clean, AMES_TARGET_COL
    df = load_ames_clean()
    df.index.name = "row_id"
    if recreate or not AMES_SPLIT_FILE.exists():
        strata = pd.qcut(df[AMES_TARGET_COL], q=10, labels=False)
        idx_train, idx_tmp = train_test_split(df.index, train_size=TRAIN_FRAC, stratify=strata,
                                              random_state=SEED)
        rel_val = VAL_FRAC / (VAL_FRAC + TEST_FRAC)
        idx_val, idx_test = train_test_split(idx_tmp, train_size=rel_val, stratify=strata.loc[idx_tmp],
                                             random_state=SEED)
        AMES_SPLIT_FILE.write_text(json.dumps({
            "seed": SEED, "stratified_on": "SalePrice deciles",
            "train": sorted(map(int, idx_train)), "val": sorted(map(int, idx_val)),
            "test": sorted(map(int, idx_test))}))
    ids = json.loads(AMES_SPLIT_FILE.read_text())
    out = {}
    for part in ("train", "val", "test"):
        sub = df.loc[ids[part]]
        out[f"X_{part}"] = sub.drop(columns=[AMES_TARGET_COL])
        out[f"y_{part}"] = sub[AMES_TARGET_COL].astype(float)
    return out
