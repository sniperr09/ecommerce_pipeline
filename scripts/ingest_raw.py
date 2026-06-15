"""Bronze : import du dataset brut (CSV) -> zone bronze (Parquet brut)."""
from pyspark.sql import SparkSession

RAW_CSV = "/opt/airflow/data/raw/ecommerce.csv"
BRONZE_PATH = "/opt/airflow/data/bronze/ecommerce"


def get_spark(app="ingest_raw"):
    return (SparkSession.builder.appName(app)
            .config("spark.sql.shuffle.partitions", "8")
            .getOrCreate())


def main():
    spark = get_spark()
    df = (spark.read
          .option("header", True)
          .option("inferSchema", True)
          .option("encoding", "ISO-8859-1")  # le dataset Online Retail n'est pas en UTF-8
          .csv(RAW_CSV))

    print(f"[BRONZE] lignes lues : {df.count()}")
    df.printSchema()

    # On stocke tel quel, sans nettoyage (data lake brut)
    df.write.mode("overwrite").parquet(BRONZE_PATH)
    print(f"[BRONZE] écrit dans {BRONZE_PATH}")
    spark.stop()


if __name__ == "__main__":
    main()