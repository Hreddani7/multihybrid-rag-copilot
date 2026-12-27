"""Optional PySpark batch ingestion for large document corpora.
For the 12-document demo corpus pandas/sqlite is the honest tool; this module
is the scale-out path (same chunk schema) when corpora reach GB scale.
Requires: pip install pyspark  (not in core requirements)."""
def chunk_with_spark(spark, input_path, output_path):
    from pyspark.sql import functions as F
    df = spark.read.text(input_path, wholetext=True)
    chunks = (df.withColumn("chunk", F.explode(F.split(F.col("value"), r"\n## ")))
                .select(F.col("chunk").alias("text")))
    chunks.write.mode("overwrite").json(output_path)
    return chunks.count()
