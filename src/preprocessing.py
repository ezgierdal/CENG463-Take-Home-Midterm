"""Leakage-safe preprocessing. Every transformer is returned UNFITTED and must be
placed inside an sklearn Pipeline, so that `.fit` only ever sees training rows
(or the training folds inside cross-validation)."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, OrdinalEncoder, StandardScaler

from .data import BANK_NUMERIC, BANK_CATEGORICAL


def numeric_block(scale: bool = True) -> Pipeline:
    # keep_empty_features: a column that is entirely missing in some training fold (e.g. `pdays` in the
    # earliest period of the file) is kept as a constant instead of being dropped silently
    steps = [("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)


def categorical_block(encoding: str = "onehot", min_frequency=None) -> Pipeline:
    # Missing categories become their own level ("missing") instead of the mode:
    # in Bank Marketing 'unknown' may itself carry information (not missing at random).
    impute = SimpleImputer(strategy="constant", fill_value="missing")
    if encoding == "onehot":
        # with min_frequency, levels rarer than that in the TRAINING data are pooled into one
        # 'infrequent' column, and unseen levels at prediction time are mapped to it
        enc = OneHotEncoder(handle_unknown="infrequent_if_exist" if min_frequency else "ignore",
                            min_frequency=min_frequency, sparse_output=False)
    elif encoding == "ordinal":
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    else:
        raise ValueError(encoding)
    return Pipeline([("impute", impute), ("encode", enc)])


def build_preprocessor(kind: str = "linear", numeric=BANK_NUMERIC, categorical=BANK_CATEGORICAL,
                       min_frequency=None) -> ColumnTransformer:
    """kind:
    'linear' : median impute (+indicator) -> StandardScaler ; constant impute -> one-hot
               (Logistic Regression, k-NN, Gaussian NB: scale-sensitive models)
    'tree'   : median impute (+indicator), NO scaling ; constant impute -> one-hot
               (Decision Tree, RF, AdaBoost, GB: split thresholds are scale-invariant)
    """
    if kind == "linear":
        num, cat = numeric_block(scale=True), categorical_block("onehot", min_frequency)
    elif kind == "tree":
        num, cat = numeric_block(scale=False), categorical_block("onehot", min_frequency)
    else:
        raise ValueError(kind)
    return ColumnTransformer([("num", num, list(numeric)),
                              ("cat", cat, list(categorical))],
                             remainder="drop", verbose_feature_names_out=False)


def build_binary_preprocessor(n_bins: int = 5, numeric=BANK_NUMERIC,
                              categorical=BANK_CATEGORICAL) -> ColumnTransformer:
    """Fully binary representation for Bernoulli Naive Bayes.

    numeric     : median impute -> quantile bins (edges learned on training rows) -> one-hot
    pdays       : explicit missing indicator ('never contacted before'), kept separately so that
                  binning cannot merge it away
    categorical : constant 'missing' level -> one-hot
    """
    num = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                    ("bin", KBinsDiscretizer(n_bins=n_bins, encode="onehot-dense", strategy="quantile",
                                             quantile_method="averaged_inverted_cdf", subsample=None))])
    miss = [c for c in numeric if c == "pdays"]
    parts = [("num_bin", num, list(numeric)),
             ("cat", categorical_block("onehot"), list(categorical))]
    if miss:
        parts.insert(1, ("num_missing", MissingIndicator(features="all"), miss))
    return ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False)
