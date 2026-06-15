"""DAG orchestrant : ingestion -> transformation -> ML -> publication.
Tâches : ingest_raw, transform_silver, aggregate_gold, train_model, score_model."""
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator

SCRIPTS = "/opt/airflow/scripts"
SPARK_SUBMIT = "spark-submit --master local[*]"

default_args = {
    "owner": "etudiant",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

with DAG(
    dag_id="ecommerce_pipeline",
    description="Pipeline medallion E-Commerce avec ML KMeans RFM",
    default_args=default_args,
    start_date=datetime(2024, 1, 1),
    schedule_interval="@daily",
    catchup=False,
    tags=["fil-rouge", "spark", "ml"],
) as dag:

    ingest_raw = BashOperator(
        task_id="ingest_raw",
        bash_command=f"{SPARK_SUBMIT} {SCRIPTS}/ingest_raw.py",
    )

    transform_silver = BashOperator(
        task_id="transform_silver",
        bash_command=f"{SPARK_SUBMIT} {SCRIPTS}/transform_silver.py",
    )

    aggregate_gold = BashOperator(
        task_id="aggregate_gold",
        bash_command=f"{SPARK_SUBMIT} {SCRIPTS}/aggregate_gold.py",
    )

    train_model = BashOperator(
        task_id="train_model",
        bash_command=f"{SPARK_SUBMIT} {SCRIPTS}/train_model.py",
    )

    score_model = BashOperator(
        task_id="score_model",
        bash_command=f"{SPARK_SUBMIT} {SCRIPTS}/score_model.py",
    )

    ingest_raw >> transform_silver >> aggregate_gold >> train_model >> score_model