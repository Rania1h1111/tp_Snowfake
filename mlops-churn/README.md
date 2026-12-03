# Pipeline churn : CI/CD (étape 10 du lab MLOps)

- `churn/features.py` : définition unique des features
- `tests/` : tests ML exécutés sans Snowflake (données synthétiques à graine fixe)
  - `test_schema` : colonnes présentes, pas de valeur manquante
  - `test_more_tickets_more_risk` : test de comportement (monotonie)
  - `test_beats_champion` : porte de promotion (AUC du candidat >= champion - 0,005)
- `sql/pipeline.sql` : procédure `SCORE_SNAPSHOT` et tâches, déployées par la CD
- `.github/workflows/ml.yml` : CI sur pull request, CD sur push vers `main`

Lancer les tests en local :

    pip install -r requirements.txt
    pytest

Secrets GitHub nécessaires pour la CD : `SNOWFLAKE_ACCOUNT`, `SNOWFLAKE_USER`,
`SNOWFLAKE_PASSWORD`. Ne jamais les écrire dans un fichier du dépôt.
