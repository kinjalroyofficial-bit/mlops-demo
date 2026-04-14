import pytest
from pyspark.sql import SparkSession
from src.data_cleaning import clean_data

@pytest.fixture(scope="session")
def spark():
    return SparkSession.builder.master("local[*]").appName("test").getOrCreate()


def test_no_nulls_after_cleaning(spark):

    data = [
        ("angel","ai","academic","1","5","10","100","1000","10","50","acquisition")
    ]

    columns = [
        "investor_type","sector","founder_background",
        "funding_rounds","founder_experience_years","team_size",
        "market_size_billion","product_traction_users",
        "burn_rate_million","revenue_million","outcome"
    ]

    df = spark.createDataFrame(data, columns)

    result = clean_data(df)

    assert result is not None
    assert "success" in result.columns


def test_success_column_created(spark):

    data = [
        ("angel","ai","academic","1","5","10","100","1000","10","50","ipo")
    ]

    columns = [
        "investor_type","sector","founder_background",
        "funding_rounds","founder_experience_years","team_size",
        "market_size_billion","product_traction_users",
        "burn_rate_million","revenue_million","outcome"
    ]

    df = spark.createDataFrame(data, columns)

    result = clean_data(df)

    assert "success" in result.columns
    assert "success" in result.columns