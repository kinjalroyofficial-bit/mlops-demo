from pyspark.sql.functions import *

def build_features(df):

    df_gold = df \
        .withColumn("log_revenue", log1p(col("revenue_million"))) \
        .withColumn("log_users", log1p(col("product_traction_users"))) \
        .withColumn("log_market_size", log1p(col("market_size_billion"))) \
        .withColumn("log_burn_rate", log1p(col("burn_rate_million"))) \
        .withColumn("revenue_per_user", col("revenue_million") / (col("product_traction_users") + 1)) \
        .withColumn("burn_revenue_ratio", col("burn_rate_million") / (col("revenue_million") + 1)) \
        .withColumn("users_per_round", col("product_traction_users") / (col("funding_rounds") + 1)) \
        .withColumn("revenue_per_round", col("revenue_million") / (col("funding_rounds") + 1)) \
        .withColumn("experience_per_employee", col("founder_experience_years") / (col("team_size") + 1)) \
        .withColumn("users_market_ratio", col("product_traction_users") / (col("market_size_billion") + 1)) \
        .withColumn("traction_market_interaction", col("product_traction_users") * col("market_size_billion"))

    return df_gold