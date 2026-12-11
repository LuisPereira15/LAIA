"""Inference API settings read from environment variables at import time."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Immutable settings for model loading, monitoring, and request capture."""

    mlflow_tracking_uri: str | None = os.getenv('MLFLOW_TRACKING_URI')
    model_name: str | None = os.getenv('MLFLOW_MODEL_NAME')
    model_alias: str | None = os.getenv('MODEL_ALIAS')

    # Existing deployment settings. Both must be integers at import time.
    max_instances: int = int(os.getenv('API_MAX_INSTANCES'))
    batch_size: int = int(os.getenv('API_BATCH_SIZE'))

    # A database path enables the SQLite journal for predictions and feedback.
    monitor_db: str | None = os.getenv('MONITOR_DB')

    # Capture is enabled only with CAPTURE_RAW_REQUESTS=1.
    capture_raw_requests: bool = os.getenv('CAPTURE_RAW_REQUESTS') == '1'
    # Limit for each of the /classify and /labels endpoints.
    capture_raw_max: int = int(os.getenv('CAPTURE_RAW_MAX', '5'))


settings = Settings()
