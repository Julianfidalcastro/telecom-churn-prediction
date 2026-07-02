import os
import sys
import json

# ==========================================
# Forcefully use the portable Temurin JRE embedded in the project folder to prevent PySpark module errors
os.environ["JAVA_HOME"] = r"C:\Telee\jre17\jdk-17.0.10+7-jre"
os.environ["HADOOP_HOME"] = r"C:\Telee\winutils"
os.environ["PATH"] = os.environ["HADOOP_HOME"] + r"\bin;" + os.environ.get("PATH", "")
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml import Pipeline

# ==========================================
# CONFIGURATION
# ==========================================
DATA_PATH = "telecom_1M_dataset.csv"
MODEL_PATH = "file:///C:/Telee/best_churn_model"
SCORES_PATH = "model_scores.json"

def get_spark_session():
    print("[1/4] Initializing PySpark Session...")
    return SparkSession.builder \
        .appName("TelecomChurnTraining") \
        .master("local[*]") \
        .config("spark.driver.memory", "4g") \
        .config("spark.driver.host", "127.0.0.1") \
        .config("spark.driver.bindAddress", "127.0.0.1") \
        .getOrCreate()

def load_and_preprocess_spark(spark_session: SparkSession):
    print(f"[2/4] Loading and preprocessing dataset from {DATA_PATH}...")
    if not os.path.exists(DATA_PATH):
        print(f"ERROR: Dataset not found at `{DATA_PATH}`.")
        sys.exit(1)
        
    df = spark_session.read.csv(DATA_PATH, header=True, inferSchema=True)
    
    cols_to_drop = ["customer_id", "pincode", "date_of_registration"]
    existing_cols = df.columns
    df = df.drop(*[c for c in cols_to_drop if c in existing_cols])
    
    num_cols = ["age", "num_dependents", "estimated_salary", "calls_made", "sms_sent", "data_used"]
    cat_cols = ["telecom_partner", "gender", "state", "city"]
    
    df = df.fillna(0, subset=[c for c in num_cols if c in existing_cols])
    df = df.fillna("Unknown", subset=[c for c in cat_cols if c in existing_cols])
    
    if "churn" in df.columns:
        df = df.withColumn("churn", col("churn").cast("integer"))
    
        # Balance classes
        total_count = df.count()
        if total_count > 0:
            churn_count = df.filter(col("churn") == 1).count()
            non_churn_count = total_count - churn_count
            
            weight_0 = float(total_count) / (2 * non_churn_count) if non_churn_count > 0 else 1.0
            weight_1 = float(total_count) / (2 * churn_count) if churn_count > 0 else 1.0
            
            df = df.withColumn("weight", when(col("churn") == 1, weight_1).otherwise(weight_0))
            
    print("[2/4] Preprocessing complete.")
    return df

def train_and_save_models(spark):
    df = load_and_preprocess_spark(spark)
    
    print("[3/4] Designing ML Pipeline Stages...")
    cat_cols = ["telecom_partner", "gender", "state", "city"]
    num_cols = ["age", "num_dependents", "estimated_salary", "calls_made", "sms_sent", "data_used"]
    
    indexers = [StringIndexer(inputCol=c, outputCol=c+"_idx", handleInvalid="keep") for c in cat_cols]
    assembler_inputs = [c+"_idx" for c in cat_cols] + num_cols
    assembler = VectorAssembler(inputCols=assembler_inputs, outputCol="features")

    lr = LogisticRegression(featuresCol="features", labelCol="churn", weightCol="weight")
    rf = RandomForestClassifier(featuresCol="features", labelCol="churn", weightCol="weight", seed=42)
    gbt = GBTClassifier(featuresCol="features", labelCol="churn", weightCol="weight", seed=42)
    
    pipeline_lr = Pipeline(stages=indexers + [assembler, lr])
    pipeline_rf = Pipeline(stages=indexers + [assembler, rf])
    pipeline_gbt = Pipeline(stages=indexers + [assembler, gbt])
    
    print("[3/4] Data randomly split 80/20...")
    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
    evaluator = BinaryClassificationEvaluator(labelCol="churn", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
    
    scores = {}
    print("[3/4] Training LogisticRegression...")
    model_lr = pipeline_lr.fit(train_df)
    scores["Logistic Regression"] = evaluator.evaluate(model_lr.transform(test_df))
    
    print("[3/4] Training RandomForestClassifier...")
    model_rf = pipeline_rf.fit(train_df)
    scores["Random Forest"] = evaluator.evaluate(model_rf.transform(test_df))
    
    print("[3/4] Training GBTClassifier...")
    model_gbt = pipeline_gbt.fit(train_df)
    scores["GBT Classifier"] = evaluator.evaluate(model_gbt.transform(test_df))
    
    print("[3/4] Evaluation Complete. Scores:")
    for m, s in scores.items():
        print(f"   => {m}: AUC = {s:.4f}")
        
    best_model_name = max(scores, key=scores.get)
    if best_model_name == "Logistic Regression":
        best_model = model_lr
    elif best_model_name == "Random Forest":
        best_model = model_rf
    else:
        best_model = model_gbt
        
    print(f"[4/4] Best Model chosen: {best_model_name}")
    print(f"[4/4] Saving to {MODEL_PATH} ...")
    
    # Overwrite if exists
    best_model.write().overwrite().save(MODEL_PATH)
    
    with open(SCORES_PATH, "w") as f:
        json.dump(scores, f)
        
    print("[4/4] Training and saving finished successfully!")

if __name__ == "__main__":
    spark = get_spark_session()
    train_and_save_models(spark)
    spark.stop()
