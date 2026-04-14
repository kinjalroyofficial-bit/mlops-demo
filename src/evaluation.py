from mlflow.tracking import MlflowClient
import mlflow


def evaluate_and_promote(client, model_name, version, env, allow_prod,
                         staging_threshold, prod_threshold):

    model = next(
        v for v in client.search_model_versions(f"name = '{model_name}'")
        if int(v.version) == version
    )

    run = mlflow.get_run(model.run_id)
    auc = run.data.metrics.get("auc")

    if auc is None:
        raise Exception("AUC not found")

    # Get current prod
    try:
        prod_model = client.get_model_version_by_alias(model_name, "champion")
        prod_auc = mlflow.get_run(prod_model.run_id).data.metrics.get("auc", 0)
    except:
        prod_auc = 0

    if env == "dev":
        return "skip"

    elif env == "staging":
        if auc >= staging_threshold:
            client.set_registered_model_alias(
                name=model_name,
                alias="staging",
                version=version
            )
            return "staging_promoted"

    elif env == "prod":
        if allow_prod != "true":
            raise Exception("Production blocked")

        if auc >= prod_threshold and auc > prod_auc:
            client.set_registered_model_alias(
                name=model_name,
                alias="champion",
                version=version
            )
            return "prod_promoted"

    return "no_promotion"