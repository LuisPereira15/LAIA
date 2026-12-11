"""Build a training CSV from flights with matched delay labels in SQLite. Uses live feedback by default.

Reads flights whose true labels have arrived and matched, maps the stored raw
BTS fields to the EDA training schema, and writes them as a CSV increment and an
MLflow artifact. A later retrain merges this increment with the base dataset so
the target-rate and traffic tables learn from recently observed flights.

Only pre-departure fields plus the real delay category are written; no
post-departure outcome is ever kept. Sandbox feedback is excluded by default
because its sample is fixed and repeated, which would overweight a few flights.
"""

from __future__ import annotations

import argparse
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import pandas as pd

from src.monitoring.store import read_batch
from src.preprocessing.pipeline import base_feature_columns
from src.training.train import load_config


def matched_flights(db: sqlite3.Connection, mode: str) -> list[tuple[dict, str]]:
    """Pair the stored BTS fields with each flight's matched true label."""
    batches = db.execute("""
        SELECT DISTINCT round_id, identifiable, request_id
        FROM events
        WHERE kind = 'prediction' AND mode = ?
    """, (mode,)).fetchall()
    flight_label_pairs: list[tuple[dict, str]] = []
    for round_id, identifiable, request_id in batches:
        try:
            prediction, _, matches, _ = read_batch(
                db,
                mode,
                request_id,
                round_id=round_id or None,
                identifiable=bool(identifiable),
            )
        except LookupError:
            continue

        for row_index, true_label in matches.items():
            raw_fields = prediction['rows'][row_index].get('raw')
            if raw_fields:  # Older journal entries may lack the raw flight fields.
                flight_label_pairs.append((raw_fields, true_label))
    return flight_label_pairs


def to_training_rows(pairs: list[tuple[dict, str]], config: dict) -> pd.DataFrame:
    """Convert labeled flights to complete, unique rows in the EDA training schema."""
    features = config['features']
    column_mapping = features['bts_to_eda_mapping']
    target_column = features['target']
    valid_labels = features['target_classes']
    training_columns = ['YEAR', *base_feature_columns(config), target_column]

    raw_flights = pd.DataFrame([raw_fields for raw_fields, _ in pairs])
    raw_flights[target_column] = [true_label for _, true_label in pairs]

    flight_dates = pd.to_datetime(raw_flights.get('FL_DATE'), format='%Y-%m-%d', errors='coerce')
    raw_flights['YEAR'] = flight_dates.dt.year
    raw_flights['MONTH'] = flight_dates.dt.month
    raw_flights['DAY_OF_WEEK'] = flight_dates.dt.day_of_week + 1  # BTS counts Monday as 1.

    raw_flights = raw_flights.rename(columns=column_mapping)
    for column in training_columns:
        if column not in raw_flights.columns:
            raw_flights[column] = pd.NA

    training_rows = raw_flights[training_columns].copy()
    for column in features['categorical']:
        values = training_rows[column]
        if column == 'AIRLINE_ID':
            training_rows[column] = pd.to_numeric(values, errors='coerce').astype('Int64')
        else:
            training_rows[column] = values.astype('string').str.strip().str.upper()

    has_valid_label = training_rows[target_column].isin(valid_labels)
    complete_rows = training_rows.loc[has_valid_label].dropna(subset=training_columns)
    return complete_rows.drop_duplicates().reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', required=True, help='Monitoring SQLite journal (events.sqlite)')
    parser.add_argument('--mode', default='live', choices=['live', 'sandbox'])
    parser.add_argument('--output', type=Path, required=True, help='Where to write the CSV increment')
    parser.add_argument(
        '--log-mlflow', action='store_true', help='Also log the increment as an MLflow artifact'
    )
    args = parser.parse_args()

    config = load_config()
    database_uri = Path(args.db).resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(database_uri, uri=True)) as db:
        flight_label_pairs = matched_flights(db, args.mode)

    if flight_label_pairs:
        training_rows = to_training_rows(flight_label_pairs, config)
    else:
        training_rows = pd.DataFrame(columns=['YEAR'])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    training_rows.to_csv(args.output, index=False)
    row_count = len(training_rows)
    print(f'Wrote {row_count} continuous-training rows to {args.output}')

    if not args.log_mlflow or row_count == 0:
        return

    mlflow.set_tracking_uri(config['mlflow']['tracking_uri'])
    mlflow.set_experiment('flight-delay-continuous-training')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    with mlflow.start_run(run_name=f'ct-increment-{stamp}'):
        mlflow.log_param('mode', args.mode)
        mlflow.log_metric('rows', row_count)
        mlflow.log_artifact(str(args.output), artifact_path='continuous_training')


if __name__ == '__main__':
    main()
