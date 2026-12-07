import os
import time
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import broadcast
from pyspark import StorageLevel

# ============================================================
# BASE YEAR / PROJECT ROOT
# ============================================================
from config import BaseYear, PROJECT_ROOT
PROJECT_ROOT = Path(PROJECT_ROOT)

# ============================================================
# SPARK SESSION
# ============================================================
start_time = time.time()

cores = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
shuffle_parts = max(128, cores * 8)
write_parts = max(64, cores * 4)

spark = (
    SparkSession.builder
    .appName("pipeline_11_12_13_fast")
    .master(f"local[{cores}]")
    .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "48g"))
    .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
    .config("spark.sql.shuffle.partitions", str(shuffle_parts))
    .config("spark.default.parallelism", str(shuffle_parts))
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
    .config("spark.sql.autoBroadcastJoinThreshold", "104857600")
    .config("spark.sql.files.ignoreHiddenFiles", "true")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# ============================================================
# PATHS
# ============================================================
graph_path = os.path.join(PROJECT_ROOT, "graph_metrics", "graph_level", "*", "*", "*")
flights_path = os.path.join(PROJECT_ROOT, "data_parquet", "flights_parquet_*", "*", "*")
node_path = os.path.join(PROJECT_ROOT, "graph_metrics", "node_metrics", "*", "*", "*")

label_output = os.path.join(PROJECT_ROOT, "graph_metrics", "disruption_labels")
sim_output = os.path.join(PROJECT_ROOT, "graph_metrics", "simulation")
final_output = os.path.join(PROJECT_ROOT, "final_ml_dataset")

os.makedirs(label_output, exist_ok=True)
os.makedirs(sim_output, exist_ok=True)
os.makedirs(final_output, exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================
graph_df = (
    spark.read.parquet(graph_path)
    .select("FL_DATE", "total_delay")
    .persist(StorageLevel.MEMORY_AND_DISK)
)

# Robust edges loader: find actual parquet files under edges folders
edges_root = PROJECT_ROOT / "graphs" / "daily_graphs"

if not edges_root.exists():
    raise FileNotFoundError(f"Edges root folder does not exist: {edges_root}")

edge_files = sorted(
    str(p)
    for p in edges_root.rglob("*.parquet")
    if "edges" in p.parts
)

if not edge_files:
    raise FileNotFoundError(
        f"No parquet files found under any edges folder inside: {edges_root}"
    )

edges_df = (
    spark.read.parquet(*edge_files)
    .select(
        "FL_DATE",
        "ORIGIN",
        "DEST",
        "avg_delay",
        "flight_count",
    )
    .persist(StorageLevel.MEMORY_AND_DISK)
)

flights_df = (
    spark.read.parquet(flights_path)
    .select(
        "FL_DATE",
        "CANCELLED",
        "CANCEL_RATE_AIRPORT",
        "ROUTE_AVG_DELAY",
    )
    .persist(StorageLevel.MEMORY_AND_DISK)
)

node_df = (
    spark.read.parquet(node_path)
    .select(
        "FL_DATE",
        "airport",
        "degree",
    )
    .persist(StorageLevel.MEMORY_AND_DISK)
)

# Materialize caches once
graph_df.count()
edges_df.count()
flights_df.count()
node_df.count()

# ============================================================
# DATE FIX
# ============================================================
graph_df = graph_df.withColumn("FL_DATE", F.to_date("FL_DATE"))
edges_df = edges_df.withColumn("FL_DATE", F.to_date("FL_DATE"))
flights_df = flights_df.withColumn("FL_DATE", F.to_date("FL_DATE"))
node_df = node_df.withColumn("FL_DATE", F.to_date("FL_DATE"))

# ============================================================
# ================= STEP 11 =================
# ============================================================
p90_total_delay = graph_df.approxQuantile("total_delay", [0.90], 0.01)[0]

airport_delay_df = edges_df.select(
    "FL_DATE",
    F.col("ORIGIN").alias("airport"),
    "avg_delay",
    "flight_count",
).unionByName(
    edges_df.select(
        "FL_DATE",
        F.col("DEST").alias("airport"),
        "avg_delay",
        "flight_count",
    )
)

airport_delay_df = (
    airport_delay_df.groupBy("FL_DATE", "airport")
    .agg(F.sum(F.col("avg_delay") * F.col("flight_count")).alias("airport_delay"))
)

p90_airport_delay = airport_delay_df.approxQuantile("airport_delay", [0.90], 0.01)[0]

airport_delay_df = airport_delay_df.withColumn(
    "is_stressed",
    F.when(F.col("airport_delay") > p90_airport_delay, 1).otherwise(0),
)

stress_df = airport_delay_df.groupBy("FL_DATE").agg(
    (F.sum("is_stressed") / F.count("*")).alias("stress_ratio")
)

cancel_df = flights_df.groupBy("FL_DATE").agg(
    (F.sum("CANCELLED") / F.count("*")).alias("cancel_rate")
)

label_df = (
    graph_df.join(broadcast(stress_df), ["FL_DATE"], "left")
    .join(broadcast(cancel_df), ["FL_DATE"], "left")
)

label_df = label_df.withColumn(
    "IS_DISRUPTION_DAY",
    F.when(
        (F.col("total_delay") > p90_total_delay)
        | (F.col("cancel_rate") > 0.05)
        | (F.col("stress_ratio") >= 0.20),
        1,
    ).otherwise(0),
)

label_df = (
    label_df.withColumn("year", F.year("FL_DATE"))
    .withColumn("month", F.format_string("%02d", F.month("FL_DATE")))
    .withColumn("date", F.col("FL_DATE"))
)

label_df = label_df.repartition(write_parts, "year", "month", "date")

label_df.write.mode("overwrite").partitionBy("year", "month", "date").parquet(label_output)

print("✅ Step 11 saved")

# ============================================================
# ================= STEP 12 =================
# ============================================================
total_airports = node_df.select("airport").distinct().count()
k = int(total_airports * 0.05)

top_airports = (
    node_df.groupBy("airport")
    .agg(F.avg("degree").alias("avg_degree"))
    .orderBy(F.desc("avg_degree"))
    .limit(k)
    .persist(StorageLevel.MEMORY_AND_DISK)
)

top_airports.count()

propagation_factor = 0.3
delay_threshold = 20

top_origin_df = top_airports.select(F.col("airport").alias("ORIGIN"))

edges_step1 = edges_df.join(
    broadcast(top_origin_df),
    "ORIGIN",
)

edges_step1 = edges_step1.withColumn(
    "delay",
    F.col("avg_delay") * F.col("flight_count") * propagation_factor,
).filter(F.col("delay") > delay_threshold)

step1_dest_df = edges_step1.select(F.col("DEST").alias("ORIGIN")).distinct()

edges_step2 = edges_df.join(
    broadcast(step1_dest_df),
    "ORIGIN",
)

edges_step2 = edges_step2.withColumn(
    "delay",
    F.col("avg_delay") * F.col("flight_count") * (propagation_factor * 0.5),
).filter(F.col("delay") > delay_threshold)

cascade_all = edges_step1.select(
    "FL_DATE",
    F.col("DEST").alias("airport"),
    "delay",
).unionByName(
    edges_step2.select(
        "FL_DATE",
        F.col("DEST").alias("airport"),
        "delay",
    )
)

sim_df = cascade_all.groupBy("FL_DATE").agg(
    F.sum("delay").alias("cascade_intensity"),
    F.countDistinct("airport").alias("cascade_size"),
    F.max("delay").alias("cascade_peak"),
)

sim_df = sim_df.withColumn(
    "cascade_spread",
    F.col("cascade_size") / F.lit(total_airports),
)

sim_df = (
    sim_df.withColumn("year", F.year("FL_DATE"))
    .withColumn("month", F.format_string("%02d", F.month("FL_DATE")))
    .withColumn("date", F.col("FL_DATE"))
)

sim_df = sim_df.repartition(write_parts, "year", "month", "date")

sim_df.write.mode("overwrite").partitionBy("year", "month", "date").parquet(sim_output)

print("✅ Step 12 saved")

# ============================================================
# ================= STEP 13 =================
# ============================================================
airport_features = flights_df.groupBy("FL_DATE").agg(
    F.avg("CANCEL_RATE_AIRPORT").alias("avg_cancel_airport"),
    F.max("CANCEL_RATE_AIRPORT").alias("max_cancel_airport"),
)

route_features = flights_df.groupBy("FL_DATE").agg(
    F.avg("ROUTE_AVG_DELAY").alias("avg_route_delay"),
    F.max("ROUTE_AVG_DELAY").alias("max_route_delay"),
)

final_df = (
    graph_df.join(
        broadcast(
            sim_df.select(
                "FL_DATE",
                "cascade_intensity",
                "cascade_size",
                "cascade_spread",
                "cascade_peak",
            )
        ),
        ["FL_DATE"],
        "inner",
    )
    .join(
        broadcast(
            label_df.select(
                "FL_DATE",
                "IS_DISRUPTION_DAY",
                "stress_ratio",
                "cancel_rate",
            )
        ),
        ["FL_DATE"],
        "inner",
    )
    .join(broadcast(airport_features), ["FL_DATE"], "left")
    .join(broadcast(route_features), ["FL_DATE"], "left")
)

final_df = (
    final_df.withColumn("year", F.year("FL_DATE"))
    .withColumn("month", F.format_string("%02d", F.month("FL_DATE")))
    .withColumn("date", F.col("FL_DATE"))
)

final_df = final_df.repartition(write_parts, "year", "month", "date")

final_df.write.mode("overwrite").partitionBy("year", "month", "date").parquet(final_output)

print("✅ Step 13 saved")

# ============================================================
# DONE
# ============================================================
graph_df.unpersist()
edges_df.unpersist()
flights_df.unpersist()
node_df.unpersist()
top_airports.unpersist()

spark.stop()

duration = time.time() - start_time
print("\n🎉 FULL PIPELINE DONE (Step 11+12+13)")
print(f"⏱ Time: {duration:.2f}s")