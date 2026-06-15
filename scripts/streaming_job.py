"""Streaming : Spark Structured Streaming depuis data/stream_input/ (fichiers JSON).
Calcule des KPIs temps réel par fenêtre + détection d'anomalies."""
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (StructType, StructField, StringType,
                               IntegerType, DoubleType, TimestampType)

STREAM_INPUT = "/opt/airflow/data/stream_input"
STREAM_OUTPUT = "/opt/airflow/data/gold/stream_kpis"
CHECKPOINT = "/opt/airflow/data/stream_input/_checkpoint"


def get_spark(app="streaming_job"):
    return SparkSession.builder.appName(app).getOrCreate()


def main():
    spark = get_spark()
    spark.sparkContext.setLogLevel("WARN")

    schema = StructType([
        StructField("InvoiceNo", StringType()),
        StructField("CustomerID", IntegerType()),
        StructField("Quantity", IntegerType()),
        StructField("UnitPrice", DoubleType()),
        StructField("InvoiceDate", TimestampType()),
    ])

    stream = (spark.readStream
              .schema(schema)
              .option("maxFilesPerTrigger", 1)
              .json(STREAM_INPUT))

    enriched = stream.withColumn("LineTotal", F.col("Quantity") * F.col("UnitPrice"))

    # KPI : CA par fenêtre de 1 minute
    kpis = (enriched
            .withWatermark("InvoiceDate", "2 minutes")
            .groupBy(F.window("InvoiceDate", "1 minute"))
            .agg(F.sum("LineTotal").alias("revenue"),
                 F.count("*").alias("nb_lines")))

    # Anomalies : quantités négatives (retours) -> alerte console
    anomalies = enriched.filter(F.col("Quantity") < 0)

    q1 = (kpis.writeStream
          .outputMode("update")
          .format("console")
          .option("truncate", False)
          .option("checkpointLocation", CHECKPOINT + "/kpis")
          .start())

    q2 = (anomalies.writeStream
          .outputMode("append")
          .format("console")
          .option("checkpointLocation", CHECKPOINT + "/anomalies")
          .start())

    q1.awaitTermination()
    q2.awaitTermination()


if __name__ == "__main__":
    main()