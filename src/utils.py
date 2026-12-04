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


def save_table(df: pd.DataFrame, name: str, index: bool = False,
               float_format: str = "%.4f", caption: str | None = None) -> None:
    df.to_csv(TABLES / f"{name}.csv", index=index)
    tex = df.to_latex(index=index, float_format=float_format, escape=True, na_rep="--",
                      caption=caption, label=f"tab:{name}" if caption else None)
    # characters that pandas does not escape but the T1 font encoding mis-renders
    tex = tex.replace("±", r"$\pm$").replace("`", "")
    (TABLES / f"{name}.tex").write_text(tex)


def save_fig(fig, name: str) -> None:
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", dpi=150)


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
