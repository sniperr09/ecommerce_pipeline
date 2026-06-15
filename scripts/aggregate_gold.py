"""Gold : tables analytiques. Construction des features RFM prêtes pour le ML."""
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

SILVER_PATH = "/opt/airflow/data/silver/ecommerce"
GOLD_RFM = "/opt/airflow/data/gold/rfm"
GOLD_SALES = "/opt/airflow/data/gold/daily_sales"


def get_spark(app="aggregate_gold"):
    return SparkSession.builder.appName(app).getOrCreate()


def main():
    spark = get_spark()
    df = spark.read.parquet(SILVER_PATH)

    # --- Table 1 : ventes journalières (reporting) ---
    daily = (df.groupBy("InvoiceDay")
             .agg(F.sum("LineTotal").alias("revenue"),
                  F.countDistinct("InvoiceNo").alias("nb_invoices"),
                  F.sum("Quantity").alias("total_qty"))
             .orderBy("InvoiceDay"))
    daily.write.mode("overwrite").parquet(GOLD_SALES)
    print(f"[GOLD] daily_sales écrit ({daily.count()} jours)")

    # --- Table 2 : features RFM par client (pour KMeans) ---
    max_date = df.agg(F.max("InvoiceDate")).collect()[0][0]

    rfm = (df.groupBy("CustomerID")
           .agg(
               F.datediff(F.lit(max_date), F.max("InvoiceDate")).alias("Recency"),
               F.countDistinct("InvoiceNo").alias("Frequency"),
               F.sum("LineTotal").alias("Monetary"))
           .filter(F.col("Monetary") > 0))

    rfm.write.mode("overwrite").parquet(GOLD_RFM)
    print(f"[GOLD] rfm écrit ({rfm.count()} clients)")
    rfm.show(5)
    spark.stop()


if __name__ == "__main__":
    main()