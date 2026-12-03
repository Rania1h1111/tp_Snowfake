-- Pipeline déployé par la CD (étape 7 du lab) : procédure de scoring + tâches.
-- Idempotent : CREATE OR REPLACE. Les tâches restent SUSPENDUES (aucun coût).
USE ROLE MLOPS_ROLE;
USE WAREHOUSE MLOPS_WH;
USE SCHEMA MLOPS_LAB.ML;

CREATE OR REPLACE PROCEDURE MLOPS_LAB.ML.SCORE_SNAPSHOT(SNAP STRING)
  RETURNS STRING LANGUAGE PYTHON RUNTIME_VERSION = '3.11' HANDLER = 'run'
  PACKAGES = ('snowflake-snowpark-python', 'snowflake-ml-python') AS $$
from snowflake.ml.feature_store import FeatureStore
from snowflake.ml.registry import Registry
from snowflake.snowpark.functions import col, lit, current_timestamp

def run(session, snap):
    fs = FeatureStore(session, "MLOPS_LAB", "FEATURES", "MLOPS_WH")
    fvs = [fs.get_feature_view(n, "V1") for n in ("CUSTOMER_ACTIVITY", "CUSTOMER_PROFILE")]
    spine = session.sql(f"SELECT CUSTOMER_ID, '{snap}'::TIMESTAMP_NTZ AS SNAPSHOT_TS "
                        "FROM MLOPS_LAB.RAW.CUSTOMERS")
    feats = fs.retrieve_feature_values(spine, fvs, spine_timestamp_col="SNAPSHOT_TS")
    mv = Registry(session, database_name="MLOPS_LAB", schema_name="ML").get_model("CHURN_MODEL").default
    out = mv.run(feats, function_name="predict_proba")
    score = [c for c in out.columns if "OUTPUT_FEATURE_1" in c.upper()][0]
    out.select(*feats.columns, col(score).alias("CHURN_SCORE"),
               lit(mv.version_name).alias("MODEL_VERSION"),
               current_timestamp().alias("SCORED_AT")) \
       .write.mode("append").save_as_table("MLOPS_LAB.ML.INFERENCE_LOG")
    return f"{snap} scored with {mv.version_name}"
$$;

-- Tâche racine : la porte de qualité des données
CREATE OR REPLACE TASK MLOPS_LAB.ML.DQ_GATE WAREHOUSE = MLOPS_WH
  SCHEDULE = 'USING CRON 0 6 1 * * Europe/Paris'
AS EXECUTE IMMEDIATE $$
DECLARE
  dq_failed EXCEPTION (-20001, 'Data quality gate failed');
BEGIN
  LET n INTEGER := (SELECT COUNT_IF(NOT PASSED) FROM MLOPS_LAB.RAW.DQ_CHECKS);
  IF (n > 0) THEN RAISE dq_failed; END IF;
END;
$$;

-- Tâche enfant : ne tourne que si la porte réussit
CREATE OR REPLACE TASK MLOPS_LAB.ML.MONTHLY_SCORING WAREHOUSE = MLOPS_WH
  AFTER MLOPS_LAB.ML.DQ_GATE
AS CALL MLOPS_LAB.ML.SCORE_SNAPSHOT(TO_VARCHAR(DATE_TRUNC('month', CURRENT_DATE())));
