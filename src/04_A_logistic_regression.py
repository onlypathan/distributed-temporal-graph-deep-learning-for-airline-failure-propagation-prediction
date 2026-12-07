import os
import time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark import StorageLevel

from config import PROJECT_ROOT
from pathlib import Path
PROJECT_ROOT = Path(PROJECT_ROOT)

start_time = time.time()

# =========================
# SPARK
# =========================
cores = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
shuffle_parts = max(64, cores * 4)

spark = SparkSession.builder \
    .appName("rf_fixed_sampling") \
    .master(f"local[{cores}]") \
    .config("spark.sql.shuffle.partitions", str(shuffle_parts)) \
    .config("spark.default.parallelism", str(shuffle_parts)) \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# =========================
# LOAD
# =========================
path = os.path.join(PROJECT_ROOT, "final_ml_dataset", "*", "*", "*")

df = spark.read.parquet(path).persist(StorageLevel.MEMORY_AND_DISK)
df.count()

df = df.withColumn("FL_DATE", F.to_date("FL_DATE"))

# =========================
# FEATURES
# =========================
features = [
    "num_nodes","num_edges","density",
    "propagation_coeff","stress_ratio",
    "avg_cancel_airport","max_cancel_airport",
    "cascade_intensity","cascade_size","cascade_spread",
    "cancel_rate"
]

feature_cols = [c for c in features if c in df.columns]

assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
df = assembler.transform(df)

# =========================
# TIME SPLIT
# =========================
dates = df.select("FL_DATE").distinct().orderBy("FL_DATE").collect()
total = len(dates)

train_cut = dates[int(total * 0.6)][0]
val_cut   = dates[int(total * 0.8)][0]

train_df = df.filter(F.col("FL_DATE") <= train_cut).persist()
val_df   = df.filter((F.col("FL_DATE") > train_cut) & (F.col("FL_DATE") <= val_cut)).persist()
test_df  = df.filter(F.col("FL_DATE") > val_cut).persist()

train_df.count(); val_df.count(); test_df.count()

# =========================
# FIXED UPSAMPLING (FLOAT)
# =========================
pos_df = train_df.filter(F.col("IS_DISRUPTION_DAY") == 1)
neg_df = train_df.filter(F.col("IS_DISRUPTION_DAY") == 0)

pos_count = pos_df.count()
neg_count = neg_df.count()

ratio = (neg_count / pos_count) if pos_count > 0 else 1.0  # must be float

train_balanced = neg_df.union(
    pos_df.sample(withReplacement=True, fraction=float(ratio), seed=42)
).persist()

train_balanced.count()

# =========================
# MODEL
# =========================
rf = RandomForestClassifier(
    featuresCol="features",
    labelCol="IS_DISRUPTION_DAY",
    numTrees=150,
    maxDepth=12,
    subsamplingRate=0.8,
    featureSubsetStrategy="sqrt"
)

model = rf.fit(train_balanced)

# =========================
# VALIDATION
# =========================
val_pred = model.transform(val_df).withColumn(
    "prob_1", vector_to_array("probability")[1]
).persist()

best_f1 = 0
best_threshold = 0.3

for t in [i/200 for i in range(10,150)]:
    tmp = val_pred.withColumn("pred", (F.col("prob_1") > t).cast("int"))

    agg = tmp.select(
        F.sum(F.when((F.col("pred")==1)&(F.col("IS_DISRUPTION_DAY")==1),1).otherwise(0)).alias("tp"),
        F.sum(F.when((F.col("pred")==1)&(F.col("IS_DISRUPTION_DAY")==0),1).otherwise(0)).alias("fp"),
        F.sum(F.when((F.col("pred")==0)&(F.col("IS_DISRUPTION_DAY")==1),1).otherwise(0)).alias("fn")
    ).collect()[0]

    tp, fp, fn = agg["tp"], agg["fp"], agg["fn"]

    precision = tp/(tp+fp) if tp+fp else 0
    recall    = tp/(tp+fn) if tp+fn else 0
    f1        = (2*precision*recall)/(precision+recall) if precision+recall else 0

    if recall >= 0.4 and f1 > best_f1:
        best_f1 = f1
        best_threshold = t

if best_f1 == 0:
    best_threshold = 0.25

# =========================
# TEST
# =========================
pred_df = model.transform(test_df).withColumn(
    "prob_1", vector_to_array("probability")[1]
).withColumn(
    "prediction_custom",
    (F.col("prob_1") > best_threshold).cast("double")
)

auc = BinaryClassificationEvaluator(
    labelCol="IS_DISRUPTION_DAY",
    metricName="areaUnderROC"
).evaluate(pred_df)

agg = pred_df.select(
    F.sum(F.when((F.col("prediction_custom")==1)&(F.col("IS_DISRUPTION_DAY")==1),1).otherwise(0)).alias("tp"),
    F.sum(F.when((F.col("prediction_custom")==1)&(F.col("IS_DISRUPTION_DAY")==0),1).otherwise(0)).alias("fp"),
    F.sum(F.when((F.col("prediction_custom")==0)&(F.col("IS_DISRUPTION_DAY")==1),1).otherwise(0)).alias("fn")
).collect()[0]

tp, fp, fn = agg["tp"], agg["fp"], agg["fn"]

precision = tp/(tp+fp) if tp+fp else 0
recall    = tp/(tp+fn) if tp+fn else 0
f1        = (2*precision*recall)/(precision+recall) if precision+recall else 0

print("\nFINAL RESULTS")
print(f"AUC       : {auc:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("\n=== SAVE THESE ===")
print(f"threshold = {best_threshold}")
print(f"upsample_ratio = {ratio}")

print(f"\nTime: {time.time() - start_time:.2f}s")