"""Model factories shared by Q2, Q4 and Q5. Every model is a full pipeline
(preprocessing + estimator), so cross-validation never leaks preprocessing statistics."""
from __future__ import annotations

from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from .config import SEED
from .preprocessing import build_binary_preprocessor, build_preprocessor


def dummy_pipeline() -> Pipeline:
    return Pipeline([("pre", build_preprocessor("linear")),
                     ("clf", DummyClassifier(strategy="most_frequent"))])


def lr_pipeline(**params) -> Pipeline:
    return Pipeline([("pre", build_preprocessor("linear")),
                     ("clf", LogisticRegression(max_iter=5000, random_state=SEED, **params))])


def gnb_pipeline(**params) -> Pipeline:
    """Gaussian NB on the 'linear' representation (scaled numerics + one-hot)."""
    return Pipeline([("pre", build_preprocessor("linear")), ("clf", GaussianNB(**params))])


def bnb_pipeline(n_bins: int = 5, **params) -> Pipeline:
    """Bernoulli NB on a fully binarised representation (binned numerics + one-hot)."""
    return Pipeline([("pre", build_binary_preprocessor(n_bins=n_bins)), ("clf", BernoulliNB(**params))])


def knn_pipeline(oversample: bool = False, **params):
    """k-NN; with oversample=True a RandomOverSampler is applied to the TRAINING data only
    (imblearn pipelines skip samplers at predict time)."""
    steps = [("pre", build_preprocessor("linear"))]
    if oversample:
        steps.append(("ros", RandomOverSampler(random_state=SEED)))
    steps.append(("clf", KNeighborsClassifier(**params)))
    return ImbPipeline(steps)
