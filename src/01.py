# ============================================================
# ALL IMPORTS
# ============================================================
import os
import sqlite3
from pathlib import Path

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from config import BaseYear, PROJECT_ROOT

# ============================================================
# PATHS / CONFIG
# ============================================================
# Your config already sets PROJECT_ROOT to:
# AIRLINE_PROJECT_ROOT/<BaseYear>
# So do NOT append BaseYear again here.

PROJECT_ROOT = Path(PROJECT_ROOT)

DB_PATH = PROJECT_ROOT.parent / "airline_bulk_filtered" / f"airline_data_{BaseYear}_processed.db"
BASE_PATH = PROJECT_ROOT / "data_parquet"
GRAPH_PATH = PROJECT_ROOT / "graphs" / "daily_graphs"

BASE_PATH.mkdir(parents=True, exist_ok=True)
GRAPH_PATH.mkdir(parents=True, exist_ok=True)

print("PROJECT_ROOT:", PROJECT_ROOT)
print("DB_PATH:", DB_PATH)
print("BASE_PATH:", BASE_PATH)
print("GRAPH_PATH:", GRAPH_PATH)

if not DB_PATH.exists():
    raise FileNotFoundError(f"SQLite DB not found: {DB_PATH}")

# ============================================================
# STEP A: SQLITE -> PARQUET
# ============================================================
db_name = DB_PATH.name

if BaseYear in db_name:
    raw_folder_name = f"raw_parquet_{BaseYear}"
else:
    raw_folder_name = "raw_parquet_unknown"

RAW_PATH = BASE_PATH / raw_folder_name
RAW_PATH.mkdir(parents=True, exist_ok=True)

print(f"Output folder: {RAW_PATH}")
print("Starting SQLite -> Parquet...")

conn = sqlite3.connect(str(DB_PATH))

# Smaller chunks are safer on CARC memory
chunksize = 5_000_000
i = 0

for chunk in pd.read_sql_query("SELECT * FROM airline_data", conn, chunksize=chunksize):
    out_file = RAW_PATH / f"part_{i}.parquet"
    chunk.to_parquet(out_file, index=False)
    print(f"Saved chunk {i} -> {out_file}")
    i += 1

conn.close()
print("Step A completed")

# ============================================================
# STEP B: SPARK PARTITIONING
# ============================================================
spark = (
    SparkSession.builder
    .appName("CARC Airline Pipeline")
    .master("local[*]")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.default.parallelism", "8")
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
    .config("spark.sql.files.maxPartitionBytes", "134217728")
    .config("spark.driver.memory", "24g")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print(f"Reading raw path: {RAW_PATH}")
df = spark.read.parquet(str(RAW_PATH))

df = (
    df.withColumn("FL_DATE", F.to_date("FL_DATE"))
      .withColumn("year", F.year("FL_DATE"))
      .withColumn("month", F.format_string("%02d", F.month("FL_DATE")))
)

year_range = df.select(
    F.min("year").alias("min_year"),
    F.max("year").alias("max_year")
).first()

start_year = year_range["min_year"]
end_year = year_range["max_year"]

FINAL_PATH = BASE_PATH / f"flights_parquet_{start_year}_{end_year}"
print(f"Writing partitioned data to: {FINAL_PATH}")

df.write \
    .mode("overwrite") \
    .option("compression", "snappy") \
    .partitionBy("year", "month") \
    .parquet(str(FINAL_PATH))

print("Step B completed")

# ============================================================
# STEP C: DAILY GRAPH BUILD
#   CARC-safe version:
#   - no coalesce(1)
#   - no one-file-per-day write inside loop
#   - writes partitioned parquet outputs for edges and nodes
# ============================================================
print(f"Reading from: {FINAL_PATH}")
df = spark.read.parquet(str(FINAL_PATH))

df = df.select(
    "FL_DATE",
    "ORIGIN",
    "DEST",
    "ROUTE_AVG_DELAY",
    "IS_DELAYED",
    "IS_SEVERE_DELAY"
).fillna({
    "ROUTE_AVG_DELAY": 0,
    "IS_DELAYED": 0,
    "IS_SEVERE_DELAY": 0
})

df = (
    df.withColumn("FL_DATE", F.to_date("FL_DATE"))
      .withColumn("year", F.year("FL_DATE"))
      .withColumn("month", F.format_string("%02d", F.month("FL_DATE")))
      .withColumn("date", F.date_format("FL_DATE", "yyyy-MM-dd"))
)

edges = df.groupBy("FL_DATE", "year", "month", "date", "ORIGIN", "DEST").agg(
    F.count("*").alias("flight_count"),
    F.avg("ROUTE_AVG_DELAY").alias("avg_delay"),
    F.avg("IS_DELAYED").alias("delay_prob"),
    F.avg("IS_SEVERE_DELAY").alias("severe_delay_prob")
)

nodes = (
    df.select("FL_DATE", "year", "month", "date", F.col("ORIGIN").alias("airport"))
      .unionByName(
          df.select("FL_DATE", "year", "month", "date", F.col("DEST").alias("airport"))
      )
      .distinct()
)

EDGES_OUT = GRAPH_PATH / "edges"
NODES_OUT = GRAPH_PATH / "nodes"

print(f"Writing edges to: {EDGES_OUT}")
edges.write \
    .mode("overwrite") \
    .option("compression", "snappy") \
    .partitionBy("year", "month", "date") \
    .parquet(str(EDGES_OUT))

print(f"Writing nodes to: {NODES_OUT}")
nodes.write \
    .mode("overwrite") \
    .option("compression", "snappy") \
    .partitionBy("year", "month", "date") \
    .parquet(str(NODES_OUT))

print("Step C done")
spark.stop()