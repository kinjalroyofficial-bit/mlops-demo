import pytest
from pyspark.sql import SparkSession
from src.feature_engineering import build_features

@pytest.fixture(scope="session")
def spark():
    return SparkSession.builder.master("local[*]").appName("test").getOrCreate()


def test_feature_columns_created(spark):
    data = [
        (1, 5, 10, 100, 1000, 10, 50)
    ]

    columns = [
        "funding_rounds", "founder_experience_years", "team_size",
        "market_size_billion", "product_traction_users",
        "burn_rate_million", "revenue_million"
    ]

    df = spark.createDataFrame(data, columns)

    result = build_features(df)

    expected_cols = [
        "log_revenue", "log_users", "log_market_size",
        "log_burn_rate", "revenue_per_user", "burn_revenue_ratio"
    ]

    for col in expected_cols:
        assert col in result.columns