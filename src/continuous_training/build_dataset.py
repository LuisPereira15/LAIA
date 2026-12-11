"""Build a continuous-training dataset increment from the monitoring journal.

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
    """Return (raw_bts_fields, true_label) for every matched flight in one mode."""
    batches = db.execute("""
        SELECT DISTINCT round_id, identifiable, request_id
        FROM events WHERE kind='prediction' AND mode=?
    """, (mode,)).fetchall()
    pairs: list[tuple[dict, str]] = []
    for round_id, identifiable, request_id in batches:
        try:
            prediction, _, matches, _ = read_batch(
                db, mode, request_id, round_id=round_id or None, identifiable=bool(identifiable))
        except LookupError:
            continue
        for position, label in matches.items():
            raw = prediction['rows'][position].get('raw')
            if raw:  # None for rows stored before raw capture (pre peça 1)
                pairs.append((raw, label))
    return pairs


def to_training_rows(pairs: list[tuple[dict, str]], config: dict) -> pd.DataFrame:
    """Map raw BTS flights + labels to the EDA training schema, dropping bad rows."""
    mapping = config['features']['bts_to_eda_mapping']
    target = config['features']['target']
    classes = config['features']['target_classes']
    columns = ['YEAR'] + base_feature_columns(config) + [target]

    raws = pd.DataFrame([raw for raw, _ in pairs])
    raws[target] = [label for _, label in pairs]

    # Calendar features from FL_DATE, same convention as FlightInputAdapter.
    dates = pd.to_datetime(raws.get('FL_DATE'), format='%Y-%m-%d', errors='coerce')
    raws['YEAR'] = dates.dt.year
    raws['MONTH'] = dates.dt.month
    raws['DAY_OF_WEEK'] = dates.dt.day_of_week + 1  # BTS counts Monday as 1

    # Rename the BTS base fields to their EDA names.
    raws = raws.rename(columns={bts: eda for bts, eda in mapping.items() if bts in raws})

    # Any required column the leaderboard never sent (e.g. AIRLINE_ID) is absent.
    for col in set(columns) - set(raws.columns):
        raws[col] = pd.NA

    frame = raws[columns].copy()

    # Match the training data's categorical cleaning.
    for col in config['features']['categorical']:
        if col == 'AIRLINE_ID':
            frame[col] = pd.to_numeric(frame[col], errors='coerce').astype('Int64')
        else:
            frame[col] = frame[col].astype('string').str.strip().str.upper()

    # Keep only complete rows with a valid label; drop duplicates.
    frame = frame[frame[target].isin(classes)]
    frame = frame.dropna(subset=columns).drop_duplicates().reset_index(drop=True)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', required=True, help='Monitoring SQLite journal (events.sqlite)')
    parser.add_argument('--mode', default='live', choices=['live', 'sandbox'])
    parser.add_argument('--output', type=Path, required=True, help='Where to write the CSV increment')
    parser.add_argument('--log-mlflow', action='store_true', help='Also log the increment as an MLflow artifact')
    args = parser.parse_args()

    config = load_config()
    uri = Path(args.db).resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as db:
        pairs = matched_flights(db, args.mode)
    frame = to_training_rows(pairs, config) if pairs else pd.DataFrame(columns=['YEAR'])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(f'Wrote {len(frame)} continuous-training rows to {args.output}')

    if args.log_mlflow and len(frame):
        mlflow.set_tracking_uri(config['mlflow']['tracking_uri'])
        mlflow.set_experiment('flight-delay-continuous-training')
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        with mlflow.start_run(run_name=f'ct-increment-{stamp}'):
            mlflow.log_param('mode', args.mode)
            mlflow.log_metric('rows', len(frame))
            mlflow.log_artifact(str(args.output), artifact_path='continuous_training')


if __name__ == '__main__':
    main()