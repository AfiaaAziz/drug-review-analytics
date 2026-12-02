"""
config.py
---------
Shared settings for every pipeline step:
  * project paths (local folders for processed data, models, outputs)
  * where the raw CSV files are read from (HDFS or local disk)
  * one function, get_spark(), that builds a memory-safe local SparkSession

Tuned for the project VM: 8 GB RAM, 4 CPU cores, Spark 3.5 in local mode.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Project root = the folder that contains src/, app/, data/ ...
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
LOCAL_RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

for _d in (PROCESSED_DIR, MODELS_DIR, OUTPUTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Where the raw CSVs are read from.
#   * Default: the local copy in data/raw/
#   * To read from HDFS instead, set an environment variable before running, e.g.
#       export DRUG_RAW_DIR=hdfs://localhost:9000/user/oop/drug_reviews/raw
#     (check your NameNode address with:  hdfs getconf -confKey fs.defaultFS)
RAW_DIR = os.environ.get("DRUG_RAW_DIR", LOCAL_RAW_DIR.as_uri())

TRAIN_FILE = "drugsComTrain_raw.csv"
TEST_FILE = "drugsComTest_raw.csv"

# Main cleaned dataset produced by step 01 and read by every later step
CLEAN_REVIEWS_PATH = str(PROCESSED_DIR / "reviews_clean.parquet")

RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# Spark session
# ---------------------------------------------------------------------------
def get_spark(app_name: str = "DrugReviewAnalytics", driver_memory: str = "4g"):
    """
    Build a local SparkSession with settings that avoid OutOfMemory errors
    on an 8 GB machine.

    In local mode the driver JVM also runs the executors, so
    spark.driver.memory is the total heap Spark gets. 4g leaves ~4 GB for
    Ubuntu, the HDFS daemons and Python.
    """
    # Silences the "hostname resolves to a loopback address" warning.
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")

    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[4]")                                # use all 4 VM cores
        .config("spark.driver.memory", driver_memory)      # total heap in local mode
        .config("spark.driver.maxResultSize", "1g")        # cap data collected to Python
        .config("spark.sql.shuffle.partitions", "16")      # default 200 is far too many for one machine
        .config("spark.default.parallelism", "8")
        .config("spark.sql.adaptive.enabled", "true")      # let Spark merge tiny partitions
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")  # faster toPandas()
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark
