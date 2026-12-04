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
# Per-review side-effect flags produced by step 04 and read by step 05
SIDE_EFFECTS_PATH = str(PROCESSED_DIR / "review_side_effects.parquet")

RANDOM_SEED = 42
STABLE_PARTITIONS = 16


def stable_order(df, *cols):
    """
    Put every row in a fixed partition and a fixed position.

    randomSplit, TrainValidationSplit and online LDA draw their random numbers
    partition by partition, so a fixed seed only gives the same result if the
    rows sit in the same partitions in the same order. That is not guaranteed:
    re-running step 01 rewrites the Parquet and changes the row order (our first
    two full runs chose different LDA k / tuning settings for close cases).
    Hash-partitioning on the review text and sorting makes every run identical.
    """
    return df.repartition(STABLE_PARTITIONS, cols[0]).sortWithinPartitions(*cols)


def dedup(df, keys):
    """
    Keep one row per value of `keys`: the row with the smallest uniqueID.

    df.dropDuplicates(keys) keeps an arbitrary row, which can differ between runs.
    That matters because a few identical texts carry different ratings (the same
    text posted twice), so the kept row's label/rating could change from run to run.
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as F
    w = Window.partitionBy(*keys).orderBy("uniqueID")
    return df.withColumn("_rn", F.row_number().over(w)).filter("_rn = 1").drop("_rn")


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

    # Hide two harmless, very noisy warnings:
    #   "Broadcasting large task binary with size X MiB"   (DAGScheduler)
    #   "Stage N contains a task of very large size"       (TaskSetManager)
    # They appear on every optimizer iteration because the model weights
    # (vocabulary x classes) are > 1 MB. Real errors are still shown.
    try:
        jvm = spark.sparkContext._jvm
        level = jvm.org.apache.logging.log4j.Level.ERROR
        configurator = jvm.org.apache.logging.log4j.core.config.Configurator
        for logger in ("org.apache.spark.scheduler.DAGScheduler",
                       "org.apache.spark.scheduler.TaskSetManager"):
            configurator.setLevel(logger, level)
    except Exception:
        pass  # logging tweak only; never stop the pipeline because of it

    return spark
