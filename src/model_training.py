from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.sql.functions import col, lit, coalesce, concat_ws, sha2
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator

import mlflow
import mlflow.spark
from mlflow.models import infer_signature


def build_feature_table(df, feature_cols):

    hash_expr_cols = [
        coalesce(col(c).cast("string"), lit("NULL"))
        for c in feature_cols
    ]

    df_feature = (
        df.select(*feature_cols)
        .withColumn("startup_id", sha2(concat_ws("||", *hash_expr_cols), 256))
    )

    # Ensure key is not null
    df_feature = df_feature.filter(col("startup_id").isNotNull())

    return df_feature


def train_model(train_df, feature_cols, categorical_cols):

    indexers = [
        StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
        for c in categorical_cols
    ]

    encoders = [
        OneHotEncoder(inputCol=f"{c}_idx", outputCol=f"{c}_ohe")
        for c in categorical_cols
    ]

    from pyspark.sql.functions import col
    from pyspark.sql.types import DoubleType

    # ✅ FORCE numeric columns to DOUBLE
    numeric_cols = [c for c in feature_cols if c not in categorical_cols]

    # ✅ ONLY keep columns that actually exist in dataframe
    existing_numeric_cols = [c for c in numeric_cols if c in train_df.columns]

    for c in existing_numeric_cols:
        train_df = train_df.withColumn(c, col(c).cast(DoubleType()))

    final_feature_cols = existing_numeric_cols + [f"{c}_ohe" for c in categorical_cols]

    assembler = VectorAssembler(inputCols=final_feature_cols, outputCol="features")

    model = RandomForestClassifier(
        featuresCol="features",
        labelCol="success",
        seed=42
    )

    pipeline = Pipeline(stages=indexers + encoders + [assembler, model])

    paramGrid = (
        ParamGridBuilder()
        .addGrid(model.numTrees, [10])
        .addGrid(model.maxDepth, [5])
        .build()
    )

    evaluator = BinaryClassificationEvaluator(
        labelCol="success",
        metricName="areaUnderROC"
    )

    crossval = CrossValidator(
        estimator=pipeline,
        estimatorParamMaps=paramGrid,
        evaluator=evaluator,
        numFolds=2
    )

    cv_model = crossval.fit(train_df)
    pipeline_model = cv_model.bestModel

    train_data, test_data = train_df.randomSplit([0.8, 0.2], seed=42)

    cv_model = crossval.fit(train_data)
    pipeline_model = cv_model.bestModel

    predictions = pipeline_model.transform(test_data)
    auc = evaluator.evaluate(predictions)

    return pipeline_model, auc