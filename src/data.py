"""Dataset download + loading.

Bank Marketing (UCI id 222, Moro et al. 2014) -> file bank-additional-full.csv
Ames House Prices (De Cock 2011; OpenML data_id 42165, Kaggle 'train' version)

Loading functions only do *row-independent* cleaning (type fixes, mapping sentinel
codes to NaN). Nothing here is fitted on data, so it cannot leak across partitions.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from .config import DATA_RAW, BANK_TARGET

BANK_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
BANK_FILE = DATA_RAW / "bank-additional-full.csv"
AMES_FILE = DATA_RAW / "ames_house_prices.csv"

# Column groups for Bank Marketing (after `duration` is removed)
BANK_NUMERIC = ["age", "campaign", "pdays", "previous", "emp.var.rate",
                "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
BANK_CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan",
                    "contact", "month", "day_of_week", "poutcome"]
BANK_LEAKY = ["duration"]  # known only after the call ends -> excluded from valid models


# ----------------------------------------------------------------------------- download
def download_bank(force: bool = False) -> None:
    """Download the UCI zip (it contains nested zips) and extract the full CSV."""
    if BANK_FILE.exists() and not force:
        return
    with urllib.request.urlopen(BANK_URL, timeout=60) as r:
        outer = zipfile.ZipFile(io.BytesIO(r.read()))
    inner = zipfile.ZipFile(io.BytesIO(outer.read("bank-additional.zip")))
    member = next(n for n in inner.namelist() if n.endswith("bank-additional-full.csv"))
    BANK_FILE.write_bytes(inner.read(member))


def download_ames(force: bool = False) -> None:
    if AMES_FILE.exists() and not force:
        return
    from sklearn.datasets import fetch_openml
    df = fetch_openml(data_id=42165, as_frame=True, parser="auto").frame
    df.to_csv(AMES_FILE, index=False)


# ----------------------------------------------------------------------------- loaders
def load_bank_raw() -> pd.DataFrame:
    """The file exactly as published (';'-separated, 'unknown' strings, pdays=999)."""
    download_bank()
    return pd.read_csv(BANK_FILE, sep=";")


def load_bank(keep_duration: bool = False) -> pd.DataFrame:
    """Row-wise cleaned Bank Marketing frame.

    * 'unknown' in categorical columns -> NaN (it is a missing-value code).
    * pdays == 999 means 'never contacted before' -> NaN; the information is kept
      by the imputer's missing-indicator inside the pipeline.
    * target 'yes'/'no' -> 1/0.
    * `duration` dropped unless keep_duration=True (only for the leakage demo).
    """
    df = load_bank_raw()
    df[BANK_CATEGORICAL] = df[BANK_CATEGORICAL].replace("unknown", np.nan)
    df["pdays"] = df["pdays"].replace(999, np.nan).astype(float)
    df[BANK_TARGET] = (df[BANK_TARGET] == "yes").astype(int)
    if not keep_duration:
        df = df.drop(columns=BANK_LEAKY)
    return df


def load_ames() -> pd.DataFrame:
    download_ames()
    return pd.read_csv(AMES_FILE)


# ----------------------------------------------------------------------------- Ames (Q3)
AMES_TARGET_COL = "SalePrice"
_BSMT = ["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]
_GARAGE = ["GarageType", "GarageFinish", "GarageQual", "GarageCond"]
# NaN means "feature absent" (data documentation, De Cock 2011) only when the row-wise condition holds
AMES_ABSENT_RULES = {
    **{c: ("TotalBsmtSF", lambda d: d["TotalBsmtSF"] == 0) for c in _BSMT},
    **{c: ("GarageArea", lambda d: d["GarageArea"] == 0) for c in _GARAGE},
    "FireplaceQu": ("Fireplaces", lambda d: d["Fireplaces"] == 0),
    "PoolQC": ("PoolArea", lambda d: d["PoolArea"] == 0),
    "MasVnrType": ("MasVnrArea", lambda d: d["MasVnrArea"] == 0),
    "Alley": ("documentation", lambda d: pd.Series(True, index=d.index)),
    "Fence": ("documentation", lambda d: pd.Series(True, index=d.index)),
    "MiscFeature": ("documentation", lambda d: pd.Series(True, index=d.index)),
}


def load_ames_clean(return_report: bool = False):
    """Row-wise cleaning only (no statistics computed across rows):
    * drop the identifier `Id`,
    * NaN -> 'None' where the documentation says NA means 'feature absent' AND the row-wise
      condition confirms it (e.g. basement columns only when TotalBsmtSF == 0); every other NaN
      stays missing and is imputed inside the pipeline,
    * `MSSubClass` is a dwelling-type code -> categorical.
    """
    df = load_ames().drop(columns=["Id"])
    rows = []
    for col, (basis, rule) in AMES_ABSENT_RULES.items():
        before = int(df[col].isna().sum())
        mask = df[col].isna() & rule(df)
        df.loc[mask, col] = "None"
        rows.append({"column": col, "rule_basis": basis, "missing_raw": before,
                     "filled_as_None": int(mask.sum()), "still_missing": int(df[col].isna().sum())})
    df["MSSubClass"] = df["MSSubClass"].astype(str)
    if return_report:
        return df, pd.DataFrame(rows)
    return df


def ames_feature_types(df: pd.DataFrame):
    X = df.drop(columns=[AMES_TARGET_COL])
    categorical = X.select_dtypes(include="object").columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    return numeric, categorical
