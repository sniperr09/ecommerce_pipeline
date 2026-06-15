"""Silver : nettoyage + typage -> zone silver (Parquet).
Gestion valeurs nulles, doublons, incohérences (qualité des données).
Partitionnement par mois pour de meilleures performances."""
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

BRONZE_PATH = "/opt/airflow/data/bronze/ecommerce"
SILVER_PATH = "/opt/airflow/data/silver/ecommerce"


def get_spark(app="transform_silver"):
    return (SparkSession.builder.appName(app)
            .config("spark.sql.legacy.timeParserPolicy", "LEGACY")
            .getOrCreate())


def main():
    spark = get_spark()
    df = spark.read.parquet(BRONZE_PATH)

    # Normalisation des noms de colonnes
    for c in df.columns:
        df = df.withColumnRenamed(c, c.strip())

    # Typage numérique
    df = (df
          .withColumn("Quantity", F.col("Quantity").cast("int"))
          .withColumn("UnitPrice", F.col("UnitPrice").cast("double"))
          .withColumn("CustomerID", F.col("CustomerID").cast("int")))

    # Parsing de date tolérant : essaie plusieurs formats, garde le 1er qui marche
    df = df.withColumn(
        "InvoiceDate",
        F.coalesce(
            F.to_timestamp("InvoiceDate", "M/d/yyyy H:mm"),
            F.to_timestamp("InvoiceDate", "MM/dd/yyyy HH:mm"),
            F.to_timestamp("InvoiceDate", "d/M/yyyy H:mm"),
            F.to_timestamp("InvoiceDate", "dd/MM/yyyy HH:mm"),
            F.to_timestamp("InvoiceDate", "yyyy-MM-dd HH:mm:ss"),
            F.to_timestamp("InvoiceDate"),
        ))

    before = df.count()

    # Qualité : nulls critiques, doublons, incohérences
    df = (df
          .dropna(subset=["CustomerID", "InvoiceNo", "Quantity", "UnitPrice"])
          .dropDuplicates()
          .filter(F.col("Quantity") > 0)        # retire retours/incohérences
          .filter(F.col("UnitPrice") > 0))

    # Colonnes enrichies
    df = df.withColumn("LineTotal", F.col("Quantity") * F.col("UnitPrice"))
    df = df.withColumn("InvoiceDay", F.to_date("InvoiceDate"))
    df = df.withColumn("InvoiceMonth", F.date_format("InvoiceDate", "yyyy-MM"))

    after = df.count()
    print(f"[SILVER] {before} -> {after} lignes après nettoyage")

    # Garde-fou : DataFrame vide => on échoue proprement
    if after == 0:
        raise ValueError("[SILVER] Aucune ligne après nettoyage ! "
                         "Vérifie le format de date ou les noms de colonnes du CSV.")

    nb_dates_ok = df.filter(F.col("InvoiceMonth").isNotNull()).count()
    print(f"[SILVER] lignes avec date valide : {nb_dates_ok}/{after}")

    # Partitionnement par MOIS (~13 dossiers au lieu de ~300 jours => bien plus rapide)
    writer = df.write.mode("overwrite")
    if nb_dates_ok > 0:
        writer = writer.partitionBy("InvoiceMonth")
    writer.parquet(SILVER_PATH)

    print(f"[SILVER] écrit dans {SILVER_PATH}")
    spark.stop()


if __name__ == "__main__":
    main()