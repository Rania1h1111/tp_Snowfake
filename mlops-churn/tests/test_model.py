"""Tests ML : schéma des données, comportement attendu, porte de promotion."""
from churn.features import FEATURES


def test_schema(df):
    # Toutes les features attendues existent, sans valeur manquante
    assert set(FEATURES) <= set(df.columns)
    assert df[FEATURES].notna().all().all()


def test_more_tickets_more_risk(model, X):
    # Test de comportement : 5 tickets de plus ne doit pas faire baisser le risque
    worse = X.assign(TICKETS_30D=X.TICKETS_30D + 5)
    p0 = model.predict_proba(X)[:, 1]
    p1 = model.predict_proba(worse)[:, 1]
    assert (p1 >= p0 - 1e-6).mean() > 0.9


def test_beats_champion(auc_new, auc_champ):
    # Porte de promotion : le nouveau modèle ne doit pas être pire que le champion
    assert auc_new >= auc_champ - 0.005
