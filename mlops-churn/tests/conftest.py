"""Fixtures de test.

Les tests tournent en CI sans accès à Snowflake : on régénère un petit jeu de
données synthétique qui reproduit la logique du simulateur du lab (plus le
risque est élevé, moins de logins et plus de tickets), avec une graine fixe
pour que les résultats soient reproductibles.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from churn.features import FEATURES, LABEL

N = 20_000
SEED = 42


def _make_data(n=N, seed=SEED):
    rng = np.random.default_rng(seed)
    plan_tier = rng.integers(0, 3, n)                 # 0 BASIC, 1 STANDARD, 2 PREMIUM
    tenure = rng.integers(30, 1500, n)
    risk = np.clip(
        rng.uniform(0, 0.6, n) + np.where(plan_tier == 0, 0.2, 0)
        - np.minimum(tenure, 1000) / 5000,
        0.02, 0.9,
    )
    logins = rng.poisson(30 * (1 - 0.85 * risk) * 0.8)
    purchases = rng.poisson(6 * (1 - 0.85 * risk))
    tickets = rng.poisson(30 * (0.02 + 0.2 * risk) * (1 - 0.85 * risk) * 1.3)
    spend = purchases * rng.uniform(5, 150, n)
    churned = (rng.uniform(0, 1, n) < risk * 0.5).astype(int)
    return pd.DataFrame({
        "LOGINS_30D": logins,
        "PURCHASES_30D": purchases,
        "SPEND_30D": spend.round(2),
        "TICKETS_30D": tickets,
        "TENURE_DAYS": tenure,
        "PLAN_TIER": plan_tier,
        LABEL: churned,
    })


@pytest.fixture(scope="session")
def df():
    return _make_data()


@pytest.fixture(scope="session")
def split(df):
    cut = int(len(df) * 0.6)
    return df.iloc[:cut], df.iloc[cut:]


@pytest.fixture(scope="session")
def X(split):
    return split[1][FEATURES]


@pytest.fixture(scope="session")
def model(split):
    """Candidat : XGBoost régularisé dont le risque doit croître avec les tickets.

    Des arbres peu profonds généralisent mieux sur ce signal bruité (le lab l'a
    montré : xgb_d6 < xgb_d3 < baseline). Un candidat trop profond ferait
    échouer test_beats_champion, c'est le rôle de la porte.
    """
    train, _ = split
    mono = tuple(1 if c == "TICKETS_30D" else 0 for c in FEATURES)
    return XGBClassifier(
        max_depth=2, n_estimators=100, learning_rate=0.05,
        monotone_constraints=mono, random_state=0,
    ).fit(train[FEATURES], train[LABEL])


@pytest.fixture(scope="session")
def champion(split):
    """Champion en production : la régression logistique de base (V1)."""
    train, _ = split
    return LogisticRegression(max_iter=1000).fit(train[FEATURES], train[LABEL])


@pytest.fixture(scope="session")
def auc_new(model, split):
    test = split[1]
    return roc_auc_score(test[LABEL], model.predict_proba(test[FEATURES])[:, 1])


@pytest.fixture(scope="session")
def auc_champ(champion, split):
    test = split[1]
    return roc_auc_score(test[LABEL], champion.predict_proba(test[FEATURES])[:, 1])
