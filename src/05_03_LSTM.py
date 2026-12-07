import gc
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from pyspark.sql import SparkSession, functions as Fsql
from pyspark.storagelevel import StorageLevel
from sklearn.metrics import classification_report, roc_auc_score
from torch_geometric.data import Batch, Data
from torch_geometric.nn import SAGEConv, global_mean_pool

from config import BaseYear

# ============================================================
# CONFIG
# ============================================================

PROJECT_ROOT = Path(os.environ.get("AIRLINE_PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))) / str(BaseYear)
PARQUET_DIR = PROJECT_ROOT / "data_parquet" / f"raw_parquet_{BaseYear}"

# Keep cache beside the project root unless you explicitly want scratch.
CACHE_DIR = PROJECT_ROOT / "carc_graph_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

WINDOW = 7
EPOCHS = 20
LR = 1e-3
GRAPH_HIDDEN = 64
LSTM_HIDDEN = 64
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
RANDOM_SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if DEVICE.type == "cuda":
    torch.cuda.manual_seed_all(RANDOM_SEED)
    torch.backends.cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

TORCH_THREADS = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4)))
torch.set_num_threads(TORCH_THREADS)

# ============================================================
# SPARK SESSION
# ============================================================

cores = int(os.environ.get("SLURM_CPUS_PER_TASK", str(TORCH_THREADS)))
# Fewer partitions = fewer progress updates
shuffle_parts = max(64, cores * 2)

spark = (
    SparkSession.builder
    .appName("USC_CARC_Airline_GraphSAGE_LSTM")
    .master(f"local[{cores}]")
    .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "48g"))
    .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
    .config("spark.sql.shuffle.partitions", str(shuffle_parts))
    .config("spark.default.parallelism", str(shuffle_parts))
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
    .config("spark.sql.adaptive.skewJoin.enabled", "true")
    .config("spark.sql.autoBroadcastJoinThreshold", "104857600")
    .config("spark.sql.execution.arrow.pyspark.enabled", "false")
    .config("spark.sql.files.ignoreHiddenFiles", "true")
    .config("spark.sql.files.maxPartitionBytes", "134217728")
    .config("spark.ui.showConsoleProgress", "true")
    .config("spark.ui.consoleProgressUpdateInterval", "10000")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

# ============================================================
# COLUMNS
# ============================================================

carrier_cols = [
    "CARRIER_9E", "CARRIER_AA", "CARRIER_AS", "CARRIER_B6", "CARRIER_CO",
    "CARRIER_DH", "CARRIER_DL", "CARRIER_EV", "CARRIER_F9", "CARRIER_FL",
    "CARRIER_G4", "CARRIER_HA", "CARRIER_HP", "CARRIER_KH", "CARRIER_MQ",
    "CARRIER_NK", "CARRIER_NW", "CARRIER_OH", "CARRIER_OO", "CARRIER_QX",
    "CARRIER_TW", "CARRIER_TZ", "CARRIER_UA", "CARRIER_US", "CARRIER_VX",
    "CARRIER_WN", "CARRIER_XE", "CARRIER_YV", "CARRIER_YX",
]

required_cols = [
    "FL_DATE", "MONTH", "DAY_OF_WEEK", "DAY", "DEP_HOUR", "ARR_DELAY", "CANCELLED",
    "DATASET", "ORIGIN", "DEST", "ROUTE_AVG_DELAY", "CANCEL_RATE_AIRPORT",
]

optional_numeric_cols = [
    "DEP_DELAY", "DIVERTED", "DISTANCE", "CRS_ELAPSED_TIME",
    "DEP_TIME_SIN", "DEP_TIME_COS", "ARR_TIME_SIN", "ARR_TIME_COS",
    "FLIGHTS_SAME_HOUR",
] + carrier_cols

base_node_cols = [
    "flights", "avg_arr_delay", "avg_dep_delay", "cancel_rate",
    "divert_rate", "crs_elapsed_time", "distance", "dep_hour",
    "route_avg_delay", "cancel_rate_airport",
    "dep_time_sin", "dep_time_cos", "arr_time_sin", "arr_time_cos",
    "flights_same_hour",
]

node_feature_cols = base_node_cols + carrier_cols

meta_cols = [
    "mean_edge_delay", "total_delay", "num_edges", "num_nodes",
    "cascade_intensity", "cascade_size", "cascade_peak",
    "MONTH_SIN", "MONTH_COS", "DOW_SIN", "DOW_COS", "DAY_SIN", "DAY_COS",
    "DEP_HOUR_MEAN", "ROUTE_AVG_DELAY_MEAN", "CANCEL_RATE_AIRPORT_MEAN",
    "NUM_FLIGHTS", "AVG_ARR_DELAY", "AVG_DEP_DELAY", "CANCEL_RATE",
    "DIVERT_RATE", "MEAN_DISTANCE", "MEAN_CRS_ELAPSED",
]

# ============================================================
# HELPERS
# ============================================================

def save_json(path: Path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def ensure_columns(df, cols, default_value=0.0):
    for c in cols:
        if c not in df.columns:
            df = df.withColumn(c, Fsql.lit(default_value))
    return df


def as_day_key(x):
    return pd.to_datetime(x).normalize()


def normalize_pd_dates(df: pd.DataFrame) -> pd.DataFrame:
    if "FL_DATE" in df.columns and len(df) > 0:
        df["FL_DATE"] = pd.to_datetime(df["FL_DATE"]).dt.normalize()
    return df


def write_partitioned_cache(df, out_dir: Path):
    (
        df.write
        .mode("overwrite")
        .partitionBy("FL_DATE")
        .parquet(str(out_dir))
    )


def collect_small_table(sdf):
    return pd.DataFrame([r.asDict(recursive=True) for r in sdf.toLocalIterator()])


def build_airport_nodes(day_airport_df: pd.DataFrame) -> pd.DataFrame:
    node_df = day_airport_df.copy()
    for c in base_node_cols + carrier_cols:
        if c not in node_df.columns:
            node_df[c] = 0.0
    return node_df.fillna(0.0)


def make_daily_graph(
    day_airport_df: pd.DataFrame,
    edge_records: list,
    label: int,
    dataset_name: str,
    row: pd.Series,
) -> Optional[Data]:
    if day_airport_df is None or len(day_airport_df) == 0 or len(edge_records) == 0:
        return None

    edge_df = pd.DataFrame(edge_records)
    if len(edge_df) == 0:
        return None

    airports = pd.Index(
        pd.unique(pd.concat([edge_df["ORIGIN"], edge_df["DEST"]], ignore_index=True))
    ).dropna()

    if len(airports) == 0:
        return None

    airport_to_idx = {a: i for i, a in enumerate(airports)}

    node_df = day_airport_df.copy()
    node_df = node_df[node_df["airport"].isin(airports)].copy()
    node_df = node_df.set_index("airport").reindex(airports).reset_index()

    for c in node_feature_cols:
        if c not in node_df.columns:
            node_df[c] = 0.0
    node_df = node_df.fillna(0.0)

    x = torch.tensor(node_df[node_feature_cols].to_numpy(dtype=np.float32), dtype=torch.float32)
    src = edge_df["ORIGIN"].map(airport_to_idx).to_numpy()
    dst = edge_df["DEST"].map(airport_to_idx).to_numpy()
    edge_index = torch.tensor(np.vstack([src, dst]), dtype=torch.long)

    meta = torch.tensor(row[meta_cols].astype(np.float32).values, dtype=torch.float32).view(1, -1)
    y = torch.tensor([label], dtype=torch.float32)

    data = Data(x=x, edge_index=edge_index, y=y, meta=meta)
    data.dataset_name = str(dataset_name).upper().strip()
    data.DATASET = str(dataset_name).upper().strip()
    data.date = pd.Timestamp(row["FL_DATE"]).normalize()
    return data

# ============================================================
# LOAD DATA
# ============================================================

if not PARQUET_DIR.exists():
    raise FileNotFoundError(f"Raw parquet path not found: {PARQUET_DIR}")

sdf = spark.read.parquet(str(PARQUET_DIR))
missing_required = [c for c in required_cols if c not in sdf.columns]
if missing_required:
    raise ValueError(f"Missing required columns in parquet data: {missing_required}")

sdf = ensure_columns(sdf, optional_numeric_cols, default_value=0.0)
sdf = sdf.select(*(required_cols + optional_numeric_cols))
sdf = sdf.withColumn("FL_DATE", Fsql.to_date("FL_DATE"))
sdf = sdf.withColumn("DATASET", Fsql.upper(Fsql.trim(Fsql.col("DATASET"))))

for c in [
    "ARR_DELAY", "DEP_HOUR", "ROUTE_AVG_DELAY", "CANCEL_RATE_AIRPORT",
    "DEP_DELAY", "DIVERTED", "DISTANCE", "CRS_ELAPSED_TIME",
    "DEP_TIME_SIN", "DEP_TIME_COS", "ARR_TIME_SIN", "ARR_TIME_COS",
    "FLIGHTS_SAME_HOUR", "CANCELLED",
] + carrier_cols:
    sdf = sdf.withColumn(c, Fsql.col(c).cast("double"))

for c in ["MONTH", "DAY_OF_WEEK", "DAY"]:
    sdf = sdf.withColumn(c, Fsql.col(c).cast("int"))

sdf = sdf.dropna(subset=["FL_DATE", "ORIGIN", "DEST", "ARR_DELAY", "CANCELLED"]).persist(StorageLevel.DISK_ONLY)
_ = sdf.count()

# ============================================================
# SPARK AGGREGATIONS
# ============================================================

edges = (
    sdf.groupBy("FL_DATE", "ORIGIN", "DEST")
    .agg(
        Fsql.avg("ARR_DELAY").alias("avg_delay"),
        Fsql.count("ARR_DELAY").alias("flight_count"),
        Fsql.avg("CANCELLED").alias("cancel_rate"),
    )
    .persist(StorageLevel.DISK_ONLY)
)
_ = edges.count()

graph = edges.groupBy("FL_DATE").agg(
    Fsql.avg("avg_delay").alias("mean_edge_delay"),
    Fsql.count("DEST").alias("num_edges"),
)

weighted_delay = (
    edges.select("FL_DATE", (Fsql.col("avg_delay") * Fsql.col("flight_count")).alias("weighted_delay"))
    .groupBy("FL_DATE")
    .agg(Fsql.sum("weighted_delay").alias("total_delay"))
)

node_counts = (
    edges.select("FL_DATE", Fsql.col("ORIGIN").alias("airport"))
    .unionByName(edges.select("FL_DATE", Fsql.col("DEST").alias("airport")))
    .groupBy("FL_DATE")
    .agg(Fsql.countDistinct("airport").alias("num_nodes"))
)

graph = graph.join(weighted_delay, on="FL_DATE", how="left").join(node_counts, on="FL_DATE", how="left")
p90_total_delay = graph.approxQuantile("total_delay", [0.90], 0.001)[0]

airport_delay = (
    edges.select("FL_DATE", Fsql.col("ORIGIN").alias("airport"), "avg_delay", "flight_count")
    .unionByName(edges.select("FL_DATE", Fsql.col("DEST").alias("airport"), "avg_delay", "flight_count"))
    .withColumn("airport_delay", Fsql.col("avg_delay") * Fsql.col("flight_count"))
    .groupBy("FL_DATE", "airport")
    .agg(Fsql.sum("airport_delay").alias("airport_delay"))
)

p90_airport_delay = airport_delay.approxQuantile("airport_delay", [0.90], 0.001)[0]

stress_df = (
    airport_delay.withColumn("is_stressed", (Fsql.col("airport_delay") > Fsql.lit(p90_airport_delay)).cast("int"))
    .groupBy("FL_DATE")
    .agg(Fsql.avg("is_stressed").alias("stress_ratio"))
)

cancel_df = sdf.groupBy("FL_DATE").agg(Fsql.avg("CANCELLED").alias("cancel_rate"))

label_df = (
    graph.select("FL_DATE", "total_delay")
    .join(stress_df, on="FL_DATE", how="left")
    .join(cancel_df, on="FL_DATE", how="left")
    .fillna({"stress_ratio": 0.0, "cancel_rate": 0.0})
    .withColumn(
        "IS_DISRUPTION_DAY",
        (
            (Fsql.col("total_delay") > Fsql.lit(p90_total_delay)) |
            (Fsql.col("cancel_rate") > Fsql.lit(0.05)) |
            (Fsql.col("stress_ratio") >= Fsql.lit(0.20))
        ).cast("int")
    )
)

cascade_daily = (
    edges.filter(Fsql.col("avg_delay") > 15)
    .groupBy("FL_DATE")
    .agg(
        Fsql.sum("flight_count").alias("cascade_intensity"),
        Fsql.countDistinct("DEST").alias("cascade_size"),
        Fsql.max("avg_delay").alias("cascade_peak"),
    )
)

dataset_daily = sdf.groupBy("FL_DATE").agg(Fsql.first("DATASET", ignorenulls=True).alias("DATASET"))

meta_daily = sdf.groupBy("FL_DATE").agg(
    Fsql.first("MONTH", ignorenulls=True).alias("MONTH"),
    Fsql.first("DAY_OF_WEEK", ignorenulls=True).alias("DAY_OF_WEEK"),
    Fsql.first("DAY", ignorenulls=True).alias("DAY"),
    Fsql.avg("DEP_HOUR").alias("DEP_HOUR_MEAN"),
    Fsql.avg("ROUTE_AVG_DELAY").alias("ROUTE_AVG_DELAY_MEAN"),
    Fsql.avg("CANCEL_RATE_AIRPORT").alias("CANCEL_RATE_AIRPORT_MEAN"),
    Fsql.count("ARR_DELAY").alias("NUM_FLIGHTS"),
    Fsql.avg("ARR_DELAY").alias("AVG_ARR_DELAY"),
    Fsql.avg("DEP_DELAY").alias("AVG_DEP_DELAY"),
    Fsql.avg("CANCELLED").alias("CANCEL_RATE"),
    Fsql.avg("DIVERTED").alias("DIVERT_RATE"),
    Fsql.avg("DISTANCE").alias("MEAN_DISTANCE"),
    Fsql.avg("CRS_ELAPSED_TIME").alias("MEAN_CRS_ELAPSED"),
)

carrier_daily = sdf.groupBy("FL_DATE").agg(*[Fsql.avg(c).alias(c) for c in carrier_cols])

# ============================================================
# COLLECT SMALL TABLES
# ============================================================

graph_pd = normalize_pd_dates(collect_small_table(graph))
cascade_pd = normalize_pd_dates(collect_small_table(cascade_daily))
label_pd = normalize_pd_dates(collect_small_table(label_df.select("FL_DATE", "IS_DISRUPTION_DAY")))
dataset_pd = normalize_pd_dates(collect_small_table(dataset_daily))
meta_pd = normalize_pd_dates(collect_small_table(meta_daily))
carrier_pd = normalize_pd_dates(collect_small_table(carrier_daily))

final_pd = (
    graph_pd.merge(cascade_pd, on="FL_DATE", how="left")
    .merge(label_pd, on="FL_DATE", how="left")
    .merge(dataset_pd, on="FL_DATE", how="left")
    .merge(meta_pd, on="FL_DATE", how="left")
    .merge(carrier_pd, on="FL_DATE", how="left")
    .fillna(0)
    .sort_values("FL_DATE")
    .reset_index(drop=True)
)

final_pd["DATASET"] = final_pd["DATASET"].fillna("").astype(str).str.upper().str.strip()
final_pd["IS_DISRUPTION_DAY"] = pd.to_numeric(final_pd["IS_DISRUPTION_DAY"], errors="coerce").fillna(0).astype(int)

for c in ["MONTH", "DAY_OF_WEEK", "DAY"]:
    final_pd[c] = pd.to_numeric(final_pd[c], errors="coerce").fillna(0)

final_pd["DOW_SIN"] = np.sin(2 * np.pi * final_pd["DAY_OF_WEEK"] / 7.0)
final_pd["DOW_COS"] = np.cos(2 * np.pi * final_pd["DAY_OF_WEEK"] / 7.0)
final_pd["MONTH_SIN"] = np.sin(2 * np.pi * final_pd["MONTH"] / 12.0)
final_pd["MONTH_COS"] = np.cos(2 * np.pi * final_pd["MONTH"] / 12.0)
final_pd["DAY_SIN"] = np.sin(2 * np.pi * final_pd["DAY"] / 31.0)
final_pd["DAY_COS"] = np.cos(2 * np.pi * final_pd["DAY"] / 31.0)

for c in meta_cols + carrier_cols:
    if c in final_pd.columns:
        final_pd[c] = pd.to_numeric(final_pd[c], errors="coerce").fillna(0.0)

print("Final daily table shape:", final_pd.shape)
print(final_pd[["FL_DATE", "DATASET", "IS_DISRUPTION_DAY"]].head())
final_pd.to_parquet(CACHE_DIR / "daily_table.parquet", index=False)

# ============================================================
# BUILD DAILY GRAPHS IN MEMORY ONLY
# ============================================================

airport_daily_sdf = (
    sdf.groupBy("FL_DATE", "ORIGIN").agg(
        Fsql.count("*").alias("flights"),
        Fsql.avg("ARR_DELAY").alias("avg_arr_delay"),
        Fsql.avg("DEP_DELAY").alias("avg_dep_delay"),
        Fsql.avg("CANCELLED").alias("cancel_rate"),
        Fsql.avg("DIVERTED").alias("divert_rate"),
        Fsql.avg("CRS_ELAPSED_TIME").alias("crs_elapsed_time"),
        Fsql.avg("DISTANCE").alias("distance"),
        Fsql.avg("DEP_HOUR").alias("dep_hour"),
        Fsql.avg("ROUTE_AVG_DELAY").alias("route_avg_delay"),
        Fsql.avg("CANCEL_RATE_AIRPORT").alias("cancel_rate_airport"),
        Fsql.avg("DEP_TIME_SIN").alias("dep_time_sin"),
        Fsql.avg("DEP_TIME_COS").alias("dep_time_cos"),
        Fsql.avg("ARR_TIME_SIN").alias("arr_time_sin"),
        Fsql.avg("ARR_TIME_COS").alias("arr_time_cos"),
        Fsql.avg("FLIGHTS_SAME_HOUR").alias("flights_same_hour"),
        *[Fsql.avg(c).alias(c) for c in carrier_cols],
    ).withColumnRenamed("ORIGIN", "airport")
    .unionByName(
        sdf.groupBy("FL_DATE", "DEST").agg(
            Fsql.count("*").alias("flights"),
            Fsql.avg("ARR_DELAY").alias("avg_arr_delay"),
            Fsql.avg("DEP_DELAY").alias("avg_dep_delay"),
            Fsql.avg("CANCELLED").alias("cancel_rate"),
            Fsql.avg("DIVERTED").alias("divert_rate"),
            Fsql.avg("CRS_ELAPSED_TIME").alias("crs_elapsed_time"),
            Fsql.avg("DISTANCE").alias("distance"),
            Fsql.avg("DEP_HOUR").alias("dep_hour"),
            Fsql.avg("ROUTE_AVG_DELAY").alias("route_avg_delay"),
            Fsql.avg("CANCEL_RATE_AIRPORT").alias("cancel_rate_airport"),
            Fsql.avg("DEP_TIME_SIN").alias("dep_time_sin"),
            Fsql.avg("DEP_TIME_COS").alias("dep_time_cos"),
            Fsql.avg("ARR_TIME_SIN").alias("arr_time_sin"),
            Fsql.avg("ARR_TIME_COS").alias("arr_time_cos"),
            Fsql.avg("FLIGHTS_SAME_HOUR").alias("flights_same_hour"),
            *[Fsql.avg(c).alias(c) for c in carrier_cols],
        ).withColumnRenamed("DEST", "airport")
    )
    .groupBy("FL_DATE", "airport")
    .agg(
        Fsql.sum("flights").alias("flights"),
        Fsql.avg("avg_arr_delay").alias("avg_arr_delay"),
        Fsql.avg("avg_dep_delay").alias("avg_dep_delay"),
        Fsql.avg("cancel_rate").alias("cancel_rate"),
        Fsql.avg("divert_rate").alias("divert_rate"),
        Fsql.avg("crs_elapsed_time").alias("crs_elapsed_time"),
        Fsql.avg("distance").alias("distance"),
        Fsql.avg("dep_hour").alias("dep_hour"),
        Fsql.avg("route_avg_delay").alias("route_avg_delay"),
        Fsql.avg("cancel_rate_airport").alias("cancel_rate_airport"),
        Fsql.avg("dep_time_sin").alias("dep_time_sin"),
        Fsql.avg("dep_time_cos").alias("dep_time_cos"),
        Fsql.avg("arr_time_sin").alias("arr_time_sin"),
        Fsql.avg("arr_time_cos").alias("arr_time_cos"),
        Fsql.avg("flights_same_hour").alias("flights_same_hour"),
        *[Fsql.avg(c).alias(c) for c in carrier_cols],
    )
)

edge_daily_sdf = sdf.groupBy("FL_DATE", "ORIGIN", "DEST").agg(
    Fsql.avg("ARR_DELAY").alias("avg_delay"),
    Fsql.count("*").alias("flight_count"),
    Fsql.avg("CANCELLED").alias("cancel_rate"),
)

# collect small daily tables only
airport_cache_pdf = normalize_pd_dates(collect_small_table(airport_daily_sdf))
edge_cache_pdf = normalize_pd_dates(collect_small_table(edge_daily_sdf))

airport_by_day: Dict[pd.Timestamp, pd.DataFrame] = {
    pd.Timestamp(day).normalize(): grp.copy()
    for day, grp in airport_cache_pdf.groupby("FL_DATE")
}
edge_by_day: Dict[pd.Timestamp, pd.DataFrame] = {
    pd.Timestamp(day).normalize(): grp.copy()
    for day, grp in edge_cache_pdf.groupby("FL_DATE")
}

del airport_daily_sdf, edge_daily_sdf, airport_cache_pdf, edge_cache_pdf
spark.catalog.clearCache()
gc.collect()

graph_store: List[Data] = []
graph_index: List[Dict] = []
graph_sum = None
graph_sumsq = None
graph_count = 0

for _, row in final_pd.iterrows():
    day = as_day_key(row["FL_DATE"])
    day_airport_df = airport_by_day.get(day)
    day_edge_df = edge_by_day.get(day)

    if day_airport_df is None or day_edge_df is None:
        continue
    if len(day_airport_df) == 0 or len(day_edge_df) == 0:
        continue

    g = make_daily_graph(
        day_airport_df=build_airport_nodes(day_airport_df),
        edge_records=day_edge_df.to_dict("records"),
        label=int(row["IS_DISRUPTION_DAY"]),
        dataset_name=str(row["DATASET"]),
        row=row,
    )
    if g is None:
        continue

    graph_store.append(g)
    graph_idx = len(graph_store) - 1

    graph_index.append({
        "date": day,
        "dataset_name": str(row["DATASET"]).upper().strip(),
        "label": int(row["IS_DISRUPTION_DAY"]),
        "graph_id": graph_idx,
    })

    if str(row["DATASET"]).upper().strip() == "TRAIN":
        x = g.x.detach().cpu()
        if graph_sum is None:
            graph_sum = torch.zeros(x.size(1), dtype=torch.float64)
            graph_sumsq = torch.zeros(x.size(1), dtype=torch.float64)
        graph_sum += x.double().sum(dim=0)
        graph_sumsq += (x.double() ** 2).sum(dim=0)
        graph_count += x.size(0)

    del g, day_airport_df, day_edge_df
    gc.collect()

print("Number of daily graphs:", len(graph_index))
if len(graph_index) == 0:
    raise ValueError("No daily graphs were created.")

graph_index = sorted(graph_index, key=lambda x: x["date"])

if graph_count == 0:
    raise ValueError("No TRAIN graphs found after graph construction.")

feat_mean = graph_sum / float(graph_count)
feat_var = (graph_sumsq / float(graph_count)) - (feat_mean ** 2)
feat_var = torch.clamp(feat_var, min=1e-12)
feat_std = torch.sqrt(feat_var)

# normalize in memory only
for g in graph_store:
    g.x = (g.x.double() - feat_mean.unsqueeze(0)) / feat_std.unsqueeze(0)
    g.x = g.x.float()

save_json(CACHE_DIR / "feature_stats.json", {
    "feat_mean": feat_mean.tolist(),
    "feat_std": feat_std.tolist(),
    "window": WINDOW,
})

# ============================================================
# STOP SPARK
# ============================================================

spark.stop()

# ============================================================
# BUILD WINDOWED SAMPLES
# ============================================================

samples = []
for i in range(WINDOW, len(graph_index)):
    samples.append({
        "seq_ids": [graph_index[j]["graph_id"] for j in range(i - WINDOW, i)],
        "y": int(graph_index[i]["label"]),
        "DATASET": str(graph_index[i]["dataset_name"]).upper().strip(),
        "date": graph_index[i]["date"],
    })

train_samples = [s for s in samples if s["DATASET"] == "TRAIN"]
val_samples = [s for s in samples if s["DATASET"] == "VALIDATION"]
test_samples = [s for s in samples if s["DATASET"] == "TEST"]

if len(train_samples) == 0 or len(val_samples) == 0 or len(test_samples) == 0:
    print("Dataset split invalid after windowing. Falling back to time-based split.")
    seq_dates = pd.to_datetime(pd.Series([s["date"] for s in samples]))
    unique_dates = np.sort(seq_dates.unique())
    if len(unique_dates) < 3:
        raise ValueError("Not enough sequence dates for time-based split.")
    train_cut = unique_dates[int(len(unique_dates) * 0.6)]
    val_cut = unique_dates[int(len(unique_dates) * 0.8)]
    train_samples = [s for s in samples if pd.Timestamp(s["date"]) <= pd.Timestamp(train_cut)]
    val_samples = [s for s in samples if (pd.Timestamp(s["date"]) > pd.Timestamp(train_cut)) and (pd.Timestamp(s["date"]) <= pd.Timestamp(val_cut))]
    test_samples = [s for s in samples if pd.Timestamp(s["date"]) > pd.Timestamp(val_cut)]

print("Train / Validation / Test:", len(train_samples), len(val_samples), len(test_samples))
if len(train_samples) == 0 or len(val_samples) == 0 or len(test_samples) == 0:
    raise ValueError("One of the sequence splits is empty.")

# ============================================================
# FULL GPU-BATCHED DATASET
# ============================================================

class SequenceDataset(Dataset):
    def __init__(self, samples_list: List[Dict]):
        self.samples = samples_list

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_sequence_batch(batch_samples: List[Dict]) -> Tuple[List[Batch], torch.Tensor]:
    seq_batches: List[Batch] = []
    for t in range(WINDOW):
        graphs_t = [graph_store[sample["seq_ids"][t]] for sample in batch_samples]
        seq_batches.append(Batch.from_data_list(graphs_t))
    y = torch.tensor([sample["y"] for sample in batch_samples], dtype=torch.float32)
    return seq_batches, y


train_loader = DataLoader(
    SequenceDataset(train_samples),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda"),
    collate_fn=collate_sequence_batch,
)

val_loader = DataLoader(
    SequenceDataset(val_samples),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda"),
    collate_fn=collate_sequence_batch,
)

test_loader = DataLoader(
    SequenceDataset(test_samples),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda"),
    collate_fn=collate_sequence_batch,
)

# ============================================================
# MODEL
# ============================================================

class GraphSAGEEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.conv1 = SAGEConv(input_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)

    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index)
        x = Fnn.relu(x)
        x = Fnn.dropout(x, p=0.2, training=self.training)
        x = self.conv2(x, edge_index)
        x = Fnn.relu(x)
        return global_mean_pool(x, batch)


class GraphSAGE_LSTM(nn.Module):
    def __init__(self, node_input_dim: int, meta_dim: int, gnn_hidden_dim: int = 64, lstm_hidden_dim: int = 64):
        super().__init__()
        self.encoder = GraphSAGEEncoder(node_input_dim, gnn_hidden_dim)
        self.lstm = nn.LSTM(input_size=gnn_hidden_dim + meta_dim, hidden_size=lstm_hidden_dim, batch_first=True)
        self.fc = nn.Linear(lstm_hidden_dim, 1)

    def forward(self, seq_batches: List[Batch]):
        day_vectors = []
        for batch in seq_batches:
            batch = batch.to(DEVICE)
            g_emb = self.encoder(batch.x, batch.edge_index, batch.batch)
            meta = batch.meta.view(batch.num_graphs, -1)
            day_vec = torch.cat([g_emb, meta], dim=-1)
            day_vectors.append(day_vec)
        seq_tensor = torch.stack(day_vectors, dim=1)
        out, _ = self.lstm(seq_tensor)
        return self.fc(out[:, -1, :]).squeeze(-1)


model = GraphSAGE_LSTM(
    node_input_dim=len(node_feature_cols),
    meta_dim=len(meta_cols),
    gnn_hidden_dim=GRAPH_HIDDEN,
    lstm_hidden_dim=LSTM_HIDDEN,
).to(DEVICE)

train_y = np.array([s["y"] for s in train_samples], dtype=np.float32)
pos = train_y.sum()
neg = len(train_y) - pos
pos_weight = torch.tensor([neg / (pos + 1e-8)], dtype=torch.float32, device=DEVICE)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scaler = GradScaler(enabled=(DEVICE.type == "cuda"))

# ============================================================
# EVAL
# ============================================================

def run_eval(loader):
    model.eval()
    probs = []
    ys = []
    with torch.no_grad():
        for seq_batches, y_true in loader:
            y_true = y_true.to(DEVICE)
            with autocast(enabled=(DEVICE.type == "cuda")):
                logits = model(seq_batches)
            probs.extend(torch.sigmoid(logits).detach().cpu().numpy().tolist())
            ys.extend(y_true.detach().cpu().numpy().tolist())
    return np.array(probs), np.array(ys)

# ============================================================
# TRAINING
# ============================================================

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for seq_batches, y_true in train_loader:
        y_true = y_true.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=(DEVICE.type == "cuda")):
            logits = model(seq_batches)
            loss = criterion(logits, y_true)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * y_true.size(0)

    if epoch % 5 == 0:
        avg_loss = total_loss / max(len(train_samples), 1)
        print(f"Epoch {epoch:02d} | Loss: {avg_loss:.4f}")

# ============================================================
# VALIDATION / TEST
# ============================================================

val_probs, y_val = run_eval(val_loader)
best_f1 = 0.0
best_t = 0.5
for t in np.linspace(0.2, 0.8, 61):
    preds = (val_probs > t).astype(int)
    tp = ((preds == 1) & (y_val == 1)).sum()
    fp = ((preds == 1) & (y_val == 0)).sum()
    fn = ((preds == 0) & (y_val == 1)).sum()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    if f1 > best_f1:
        best_f1 = f1
        best_t = t

print("Best threshold:", best_t)
print("Best validation F1:", best_f1)

test_probs, y_test = run_eval(test_loader)
test_preds = (test_probs > best_t).astype(int)
print("\nClassification Report")
print(classification_report(y_test, test_preds, zero_division=0))
# ============================================================
# SAVE EVALUATION DATA FOR PLOTTING
# ============================================================

import pandas as pd
from sklearn.metrics import confusion_matrix

eval_df = pd.DataFrame({
    "y_true": y_test.astype(int),
    "y_prob": test_probs.astype(float),
    "y_pred": test_preds.astype(int),
})

eval_path = CACHE_DIR / "evaluation_results.parquet"
eval_df.to_parquet(eval_path, index=False)

cm = confusion_matrix(y_test, test_preds)
cm_df = pd.DataFrame(cm, columns=["Pred_0", "Pred_1"], index=["True_0", "True_1"])

cm_path = CACHE_DIR / "confusion_matrix.csv"
cm_df.to_csv(cm_path)

print(f"\nSaved evaluation results to: {eval_path}")
print(f"Saved confusion matrix to: {cm_path}")

if len(np.unique(y_test)) > 1:
    print("AUC:", roc_auc_score(y_test, test_probs))
else:
    print("AUC: not defined because test set has only one class")

# ============================================================
# SAVE ARTIFACTS
# ============================================================

torch.save(model.state_dict(), CACHE_DIR / "graphsage_lstm.pt")
save_json(CACHE_DIR / "feature_columns.json", {
    "node_feature_cols": node_feature_cols,
    "meta_cols": meta_cols,
    "window": WINDOW,
})
save_json(CACHE_DIR / "graph_index.json", graph_index)
print("\nDone.")
