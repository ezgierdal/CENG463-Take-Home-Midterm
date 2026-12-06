"""Saving helpers (tables -> .csv + .tex, figures -> .pdf + .png) and environment info."""
from __future__ import annotations

import os
import platform
import random
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd

from .config import TABLES, FIGURES, SEED


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def quiet_warnings() -> None:
    """numpy>=2 on macOS/Accelerate emits spurious 'divide by zero/overflow encountered
    in matmul' RuntimeWarnings inside sklearn's linear models; results are unaffected."""
    import warnings
    warnings.filterwarnings("ignore", message=".*encountered in matmul",
                            category=RuntimeWarning)
    # KBinsDiscretizer drops bins of (near) zero width on discrete features; expected here
    warnings.filterwarnings("ignore", message="Bins whose width are too small",
                            category=UserWarning)
    # joblib/loky: idle worker processes timing out between jobs; results are unaffected
    warnings.filterwarnings("ignore", message="A worker stopped while some jobs were given to the executor",
                            category=UserWarning)


def sample_sd_cv_results(res: pd.DataFrame) -> pd.DataFrame:
    """GridSearchCV reports the population SD (ddof=0) of the fold scores; replace every std_test_* /
    std_train_* column by the sample SD (ddof=1) so that all tables of the study use the same definition."""
    res = res.copy()
    for col in [c for c in res.columns if c.startswith(("std_test_", "std_train_"))]:
        kind, metric = col.split("_", 2)[1], col.split("_", 2)[2]
        splits = [c for c in res.columns if c.startswith("split") and c.endswith(f"_{kind}_{metric}")]
        if len(splits) > 1:
            res[col] = res[splits].std(axis=1, ddof=1)
    return res


def usd(x) -> str:
    """Dollar amounts in LaTeX tables: whole dollars with thousands separators."""
    return "--" if pd.isna(x) else f"{x:,.0f}"


def save_table(df: pd.DataFrame, name: str, index: bool = False,
               float_format: str = "%.4f", caption: str | None = None, formatters: dict | None = None) -> None:
    """Write `df` as .csv (raw values) and .tex (formatted; `formatters` maps column -> callable)."""
    df.to_csv(TABLES / f"{name}.csv", index=index)
    tex = df.to_latex(index=index, float_format=float_format, escape=True, na_rep="--",
                      caption=caption, label=f"tab:{name}" if caption else None, formatters=formatters)
    # characters that pandas does not escape but the T1 font encoding mis-renders
    tex = tex.replace("±", r"$\pm$").replace("`", "")
    (TABLES / f"{name}.tex").write_text(tex)


def save_fig(fig, name: str) -> None:
    # no creation timestamp in the files, so that re-running a notebook reproduces them byte for byte
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", dpi=150, metadata={"Software": None})


def environment_info() -> pd.DataFrame:
    pkgs = ["numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "seaborn",
            "imbalanced-learn"]
    rows = [("python", sys.version.split()[0]),
            ("platform", platform.platform()),
            ("processor", platform.processor() or platform.machine()),
            ("cpu_count", str(os.cpu_count()))]
    for p in pkgs:
        try:
            rows.append((p, version(p)))
        except Exception:
            rows.append((p, "not installed"))
    df = pd.DataFrame(rows, columns=["item", "value"])
    save_table(df, "environment")
    return df
