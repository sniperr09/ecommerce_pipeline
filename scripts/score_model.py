"""Scoring : applique le modèle et publie les segments clients (gold)."""
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import PipelineModel

GOLD_RFM = "/opt/airflow/data/gold/rfm"
MODEL_PATH = "/opt/airflow/data/models/kmeans_rfm"
SCORED_PATH = "/opt/airflow/data/gold/customer_segments"


def get_spark(app="score_model"):
    return SparkSession.builder.appName(app).getOrCreate()


def main():
    spark = get_spark()
    rfm = spark.read.parquet(GOLD_RFM)
    model = PipelineModel.load(MODEL_PATH)

    scored = model.transform(rfm).select(
        "CustomerID", "Recency", "Frequency", "Monetary",
        F.col("prediction").alias("segment"))

    scored.write.mode("overwrite").parquet(SCORED_PATH)

    print("[SCORE] répartition des segments :")
    scored.groupBy("segment").count().orderBy("segment").show()

    # Profil moyen par segment (interprétation business)
    (scored.groupBy("segment")
     .agg(F.round(F.avg("Recency"), 1).alias("avg_recency"),
          F.round(F.avg("Frequency"), 1).alias("avg_frequency"),
          F.round(F.avg("Monetary"), 1).alias("avg_monetary"))
     .orderBy("segment").show())
    spark.stop()


if __name__ == "__main__":
    main()