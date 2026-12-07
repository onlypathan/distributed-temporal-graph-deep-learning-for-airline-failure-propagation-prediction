# ============================================================
# ALL IMPORTS
# ============================================================
import os
import time
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark import StorageLevel

from config import BaseYear, PROJECT_ROOT

# ============================================================
# PROJECT ROOT
# ============================================================
project_root = Path(PROJECT_ROOT)

# If config.PROJECT_ROOT already includes BaseYear, keep it.
# Otherwise, append BaseYear once.
if project_root.name != BaseYear:
    project_root = project_root / BaseYear

print("PROJECT_ROOT:", project_root)

# ============================================================
# SPARK SESSION
# ============================================================
cores = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
shuffle_parts = max(16, cores * 2)

spark = (
    SparkSession.builder
    .appName("airline_metrics_fast")
    .master(f"local[{cores}]")
    .config("spark.sql.files.ignoreHiddenFiles", "true")
    .config("spark.sql.shuffle.partitions", str(shuffle_parts))
    .config("spark.default.parallelism", str(shuffle_parts))
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
    .config("spark.sql.files.maxPartitionBytes", "268435456")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# ============================================================
# PATHS
# ============================================================
edges_path = project_root / "graphs" / "daily_graphs" / "edges"
nodes_path = project_root / "graphs" / "daily_graphs" / "nodes"

node_metrics_output = project_root / "graph_metrics" / "node_metrics"
graph_metrics_output = project_root / "graph_metrics" / "graph_level"

node_metrics_output.mkdir(parents=True, exist_ok=True)
graph_metrics_output.mkdir(parents=True, exist_ok=True)

print("EDGES PATH:", edges_path)
print("NODES PATH:", nodes_path)
print("NODE METRICS OUT:", node_metrics_output)
print("GRAPH METRICS OUT:", graph_metrics_output)

# ============================================================
# LOAD DATA ONCE
# ============================================================
edges_df = spark.read.parquet(str(edges_path)).select(
    "FL_DATE", "ORIGIN", "DEST", "flight_count", "avg_delay"
)

nodes_df = spark.read.parquet(str(nodes_path)).select(
    "FL_DATE", "airport"
)

# ============================================================
# PREPARE DATE
# ============================================================
edges_df = edges_df.withColumn("FL_DATE", F.to_date("FL_DATE"))
nodes_df = nodes_df.withColumn("FL_DATE", F.to_date("FL_DATE"))

edges_df = edges_df.withColumn("year", F.year("FL_DATE")) \
                   .withColumn("month", F.format_string("%02d", F.month("FL_DATE")))

nodes_df = nodes_df.withColumn("year", F.year("FL_DATE")) \
                   .withColumn("month", F.format_string("%02d", F.month("FL_DATE")))

# ============================================================
# CACHE
# ============================================================
edges_df = edges_df.persist(StorageLevel.MEMORY_AND_DISK)
nodes_df = nodes_df.persist(StorageLevel.MEMORY_AND_DISK)

edges_df.count()
nodes_df.count()

# ============================================================
# STEP 9: NODE METRICS
# ============================================================
start_time = time.time()

out_degree = edges_df.groupBy("FL_DATE", "year", "month", "ORIGIN") \
    .agg(F.count("*").alias("out_degree")) \
    .withColumnRenamed("ORIGIN", "airport")

in_degree = edges_df.groupBy("FL_DATE", "year", "month", "DEST") \
    .agg(F.count("*").alias("in_degree")) \
    .withColumnRenamed("DEST", "airport")

degree_df = out_degree.join(
    in_degree,
    ["FL_DATE", "year", "month", "airport"],
    "outer"
).fillna(0)

degree_df = degree_df.withColumn(
    "degree", F.col("out_degree") + F.col("in_degree")
)

betweenness_df = edges_df.select(
    "FL_DATE", "year", "month",
    F.col("ORIGIN").alias("airport"),
    "flight_count"
).unionByName(
    edges_df.select(
        "FL_DATE", "year", "month",
        F.col("DEST").alias("airport"),
        "flight_count"
    )
).groupBy("FL_DATE", "year", "month", "airport") \
 .agg(F.sum("flight_count").alias("betweenness"))

features = degree_df.join(
    betweenness_df,
    ["FL_DATE", "year", "month", "airport"],
    "outer"
).fillna(0)

features = features.select(
    "airport", "degree", "betweenness", "FL_DATE", "year", "month"
)

features = features.withColumn("date", F.col("FL_DATE"))

features.write \
    .mode("overwrite") \
    .partitionBy("year", "month", "date") \
    .parquet(str(node_metrics_output))

print(f"✅ Step 9 completed ({time.time() - start_time:.2f}s)")

# ============================================================
# STEP 10: GRAPH LEVEL METRICS
# ============================================================
start_time = time.time()

edge_count = edges_df.groupBy("FL_DATE", "year", "month") \
    .agg(F.count("*").alias("num_edges"))

node_count = nodes_df.groupBy("FL_DATE", "year", "month") \
    .agg(F.countDistinct("airport").alias("num_nodes"))

graph_df = edge_count.join(node_count, ["FL_DATE", "year", "month"])

graph_df = graph_df.withColumn(
    "density",
    F.when(
        F.col("num_nodes") > 1,
        F.col("num_edges") / (F.col("num_nodes") * (F.col("num_nodes") - 1))
    ).otherwise(0)
)

delay_df = edges_df.groupBy("FL_DATE", "year", "month") \
    .agg(
        F.sum(F.col("avg_delay") * F.col("flight_count")).alias("total_delay"),
        F.sum("flight_count").alias("total_flights")
    )

delay_df = delay_df.withColumn(
    "propagation_coeff",
    F.when(
        F.col("total_flights") > 0,
        F.col("total_delay") / F.col("total_flights")
    ).otherwise(0)
)

final_df = graph_df.join(delay_df, ["FL_DATE", "year", "month"])

final_df = final_df.select(
    "FL_DATE",
    "year",
    "month",
    "num_nodes",
    "num_edges",
    "density",
    "total_delay",
    "propagation_coeff"
)

final_df = final_df.withColumn("date", F.col("FL_DATE"))

final_df.write \
    .mode("overwrite") \
    .partitionBy("year", "month", "date") \
    .parquet(str(graph_metrics_output))

print(f"✅ Step 10 completed ({time.time() - start_time:.2f}s)")

# ============================================================
# CLEANUP
# ============================================================
edges_df.unpersist()
nodes_df.unpersist()
spark.stop()