import os
import time
import numpy as np
import pandas as pd

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from xgboost.spark import SparkXGBClassifier

# ============================================================
# BASE
# ============================================================
from config import BaseYear, PROJECT_ROOT
from pathlib import Path
PROJECT_ROOT = Path(PROJECT_ROOT)

# ============================================================
# SPARK
# ============================================================
cores = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))

spark = (
    SparkSession.builder
    .appName("AirlineXGBoost_FINAL")
    .master(f"local[{cores}]")
    .config("spark.sql.shuffle.partitions", str(max(64, cores * 4)))
    .config("spark.default.parallelism", str(max(64, cores * 4)))
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")
start_time = time.time()

# ============================================================
# LOAD
# ============================================================
base_path = os.path.join(PROJECT_ROOT, "final_ml_dataset", "*", "*", "*")

df = spark.read.parquet(base_path).withColumn("FL_DATE", F.to_date("FL_DATE"))
df = df.dropDuplicates(["FL_DATE"]).cache()

# ============================================================
# TIME FEATURES (MAJOR BOOST)
# ============================================================
w = Window.orderBy("FL_DATE")

# lag-1
df = df.withColumn("lag1_delay", F.lag("total_delay", 1).over(w))

# rolling means (KEY IMPROVEMENT)
df = df.withColumn("lag3_delay", F.avg("total_delay").over(w.rowsBetween(-3, -1)))
df = df.withColumn("lag7_delay", F.avg("total_delay").over(w.rowsBetween(-7, -1)))

# trend feature
df = df.withColumn("delay_trend", F.col("lag1_delay") - F.col("lag7_delay"))

df = df.fillna(0)

# ============================================================
# FEATURES
# ============================================================
feature_cols = [
    "num_nodes","num_edges","density",
    "cascade_intensity","cascade_size","cascade_spread","cascade_peak",
    "avg_cancel_airport","max_cancel_airport",
    "avg_route_delay","max_route_delay",
    "lag1_delay","lag3_delay","lag7_delay","delay_trend"
]

feature_cols = [c for c in feature_cols if c in df.columns]

assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
df = assembler.transform(df).cache()

# ============================================================
# SPLIT (TIME-AWARE)
# ============================================================
dates = df.select("FL_DATE").distinct().orderBy("FL_DATE").toPandas()["FL_DATE"].tolist()

train_cut = dates[int(len(dates)*0.6)]
val_cut   = dates[int(len(dates)*0.8)]

train_df = df.filter(F.col("FL_DATE") <= train_cut).cache()
val_df   = df.filter((F.col("FL_DATE") > train_cut) & (F.col("FL_DATE") <= val_cut)).cache()
test_df  = df.filter(F.col("FL_DATE") > val_cut).cache()

# ============================================================
# IMBALANCE
# ============================================================
counts = train_df.groupBy("IS_DISRUPTION_DAY").count().toPandas()
counts = dict(zip(counts["IS_DISRUPTION_DAY"], counts["count"]))

pos = counts.get(1,1)
neg = counts.get(0,1)

scale_pos_weight = (neg / pos) if pos > 0 else 1

print(f"\nPos: {pos}, Neg: {neg}, scale_pos_weight: {scale_pos_weight:.2f}")

# ============================================================
# MODEL (STABLE VERSION)
# ============================================================
xgb = SparkXGBClassifier(
    features_col="features",
    label_col="IS_DISRUPTION_DAY",
    eval_metric="auc",
    max_depth=3,
    eta=0.1,
    num_round=50,
    subsample=0.7,
    colsample_bytree=0.7,
    scale_pos_weight=scale_pos_weight
)

model = xgb.fit(train_df)

# ============================================================
# VALIDATION (BALANCED THRESHOLD)
# ============================================================
val_pdf = model.transform(val_df).select(
    F.col("IS_DISRUPTION_DAY").alias("label"),
    vector_to_array("probability")[1].alias("prob")
).toPandas()

best_score = 0
best_threshold = 0.5

for t in np.linspace(0.01, 0.99, 100):
    pred = (val_pdf["prob"] > t).astype(int)

    tp = ((pred==1)&(val_pdf["label"]==1)).sum()
    fp = ((pred==1)&(val_pdf["label"]==0)).sum()
    fn = ((pred==0)&(val_pdf["label"]==1)).sum()

    p = tp/(tp+fp) if tp+fp>0 else 0
    r = tp/(tp+fn) if tp+fn>0 else 0

    # 🎯 balanced objective
    score = 0.4*p + 0.6*r

    if score > best_score:
        best_score = score
        best_threshold = t

print(f"\nBest Threshold: {best_threshold:.3f}")

# ============================================================
# TEST
# ============================================================
test_pdf = model.transform(test_df).select(
    F.col("IS_DISRUPTION_DAY").alias("label"),
    vector_to_array("probability")[1].alias("prob")
).toPandas()

pred = (test_pdf["prob"] > best_threshold).astype(int)

tp = ((pred==1)&(test_pdf["label"]==1)).sum()
fp = ((pred==1)&(test_pdf["label"]==0)).sum()
fn = ((pred==0)&(test_pdf["label"]==1)).sum()
tn = ((pred==0)&(test_pdf["label"]==0)).sum()

precision = tp/(tp+fp) if tp+fp>0 else 0
recall    = tp/(tp+fn) if tp+fn>0 else 0
f1        = 2*precision*recall/(precision+recall) if precision+recall>0 else 0
accuracy  = (tp+tn)/len(test_pdf)

auc = BinaryClassificationEvaluator(
    labelCol="IS_DISRUPTION_DAY",
    metricName="areaUnderROC"
).evaluate(model.transform(test_df))

# ============================================================
# OUTPUT
# ============================================================
print("\nFINAL RESULTS")
print(f"AUC       : {auc:.4f}")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print(f"\nTotal Time: {time.time()-start_time:.2f}s")