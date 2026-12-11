"""Promote an existing model version in MLflow."""

import os

from mlflow.tracking import MlflowClient

def promote_model() -> None:
    """Point TO_ALIAS to the same model version as FROM_ALIAS."""
    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
    model_name = os.environ["MLFLOW_MODEL_NAME"]
    source_alias = os.environ["FROM_ALIAS"]
    destination_alias = os.environ["TO_ALIAS"]

    client = MlflowClient(tracking_uri=tracking_uri)
    version_number = client.get_model_version_by_alias(model_name, source_alias).version
    client.set_registered_model_alias(
        name=model_name,
        alias=destination_alias,
        version=version_number,
    )
    print(
        f"Promoted {model_name} version {version_number} "
        f"from @{source_alias} to @{destination_alias}"
    )


if __name__ == "__main__":
    promote_model()
