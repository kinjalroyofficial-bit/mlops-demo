from pyspark.sql.functions import *

def clean_data(df):

    numeric_cols = [
        "funding_rounds",
        "founder_experience_years",
        "team_size",
        "market_size_billion",
        "product_traction_users",
        "burn_rate_million",
        "revenue_million"
    ]

    for c in numeric_cols:
        df = df.withColumn(
            c,
            regexp_replace(col(c).cast("string"), "[^0-9.]", "")
        )

    for c in numeric_cols:
        df = df.withColumn(
            c,
            when(trim(col(c)) == "", None)
            .otherwise(col(c))
            .cast("double")
        )

    df_clean = df.fillna(0, subset=numeric_cols)

    categorical_cols = ["investor_type", "sector", "founder_background"]

    for c in categorical_cols:
        df_clean = df_clean.withColumn(c, lower(trim(col(c))))

    for c in categorical_cols:
        df_clean = df_clean.fillna({c: "unknown"})

    df_clean = df_clean.withColumn(
        "investor_type",
        when(col("investor_type").isin("angel"), "angel")
        .when(col("investor_type").isin("none"), "none")
        .when(col("investor_type").isin("tier1_vc"), "tier1_vc")
        .when(col("investor_type").isin("tier2_vc"), "tier2_vc")
        .otherwise("unknown")
    )

    df_clean = df_clean.withColumn(
        "sector",
        when(col("sector").isin("ai"), "ai")
        .when(col("sector").isin("climate"), "climate")
        .when(col("sector").isin("crypto"), "crypto")
        .when(col("sector").isin("ecommerce"), "ecommerce")
        .when(col("sector").isin("fintech"), "fintech")
        .when(col("sector").isin("health"), "health")
        .when(col("sector").isin("saas"), "saas")
        .otherwise("unknown")
    )

    df_clean = df_clean.withColumn(
        "founder_background",
        when(col("founder_background").isin("academic"), "academic")
        .when(col("founder_background").isin("ex_bigtech"), "ex_bigtech")
        .when(col("founder_background").isin("first_time"), "first_time")
        .when(col("founder_background").isin("serial_founder"), "serial_founder")
        .otherwise("unknown")
    )

    df_clean = df_clean.dropDuplicates()

    df_clean = df_clean.filter(col("team_size") >= 0)
    df_clean = df_clean.filter(col("funding_rounds") >= 0)

    df_clean = df_clean.filter(col("outcome").isNotNull())

    df_clean = df_clean.withColumn(
        "success",
        when(lower(col("outcome")).isin("acquisition", "ipo"), 1).otherwise(0)
    )

    return df_clean