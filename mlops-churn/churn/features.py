"""Définition unique des features, partagée par l'entraînement, le scoring et les tests."""

FEATURES = [
    "LOGINS_30D",
    "PURCHASES_30D",
    "SPEND_30D",
    "TICKETS_30D",
    "TENURE_DAYS",
    "PLAN_TIER",
]
LABEL = "CHURNED"
