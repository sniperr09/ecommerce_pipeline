"""Machine Learning : KMeans sur features RFM, évaluation par Silhouette."""
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml import Pipeline

GOLD_RFM = "/opt/airflow/data/gold/rfm"
MODEL_PATH = "/opt/airflow/data/models/kmeans_rfm"


def get_spark(app="train_model"):
    return SparkSession.builder.appName(app).getOrCreate()


def main():
    spark = get_spark()
    rfm = spark.read.parquet(GOLD_RFM)

    features = ["Recency", "Frequency", "Monetary"]
    assembler = VectorAssembler(inputCols=features, outputCol="features_raw")
    scaler = StandardScaler(inputCol="features_raw", outputCol="features",
                            withMean=True, withStd=True)

    evaluator = ClusteringEvaluator(featuresCol="features",
                                    metricName="silhouette",
                                    distanceMeasure="squaredEuclidean")

    best_k, best_score, best_model = None, -1.0, None

    # Recherche du meilleur k (au moins 1 métrique quantitative exigée)
    for k in range(2, 7):
        km = KMeans(featuresCol="features", k=k, seed=42)
        pipe = Pipeline(stages=[assembler, scaler, km])
        model = pipe.fit(rfm)
        preds = model.transform(rfm)
        score = evaluator.evaluate(preds)
        print(f"[ML] k={k} -> silhouette={score:.4f}")
        if score > best_score:
            best_k, best_score, best_model = k, score, model

    print(f"[ML] MEILLEUR MODÈLE : k={best_k}, silhouette={best_score:.4f}")
    best_model.write().overwrite().save(MODEL_PATH)
    print(f"[ML] modèle sauvegardé dans {MODEL_PATH}")
    spark.stop()


if __name__ == "__main__":
    main()