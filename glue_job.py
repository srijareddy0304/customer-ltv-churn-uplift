"""AWS Glue (PySpark) feature ETL - TEMPLATE. Replace bucket names / schemas with your own."""
import sys

from awsglue.context import GlueContext
from awsglue.job import Job
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from pyspark.sql import functions as F

args = getResolvedOptions(sys.argv, ["JOB_NAME", "RAW_PATH", "FEATURE_PATH"])
glue = GlueContext(SparkContext.getOrCreate())
job = Job(glue)
job.init(args["JOB_NAME"], args)
spark = glue.spark_session

orders = spark.read.parquet(args["RAW_PATH"] + "/orders/")
customers = spark.read.parquet(args["RAW_PATH"] + "/customers/")

rfm = (
    orders.groupBy("customer_id")
    .agg(
        F.datediff(F.current_date(), F.max("order_date")).alias("recency_days"),
        F.count("*").alias("frequency"),
        F.avg("order_value").alias("avg_order_value"),
    )
)
features = customers.join(rfm, "customer_id", "left").fillna(0)
features.write.mode("overwrite").parquet(args["FEATURE_PATH"])
job.commit()
