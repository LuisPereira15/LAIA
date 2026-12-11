"""Historical training inputs and held-out performance of the evaluation model."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from src.monitoring.drift import LATE_DEPARTURE_END, LATE_DEPARTURE_START, distance_baseline
from src.monitoring.flights import input_groups
from src.monitoring.json_io import write_json
from src.monitoring.profile import Profile
from src.preprocessing.pipeline import base_feature_columns

EVALUATION_BATCH_SIZE = 10_000
INPUT_GROUP_COLUMNS = ['ORIGIN_AIRPORT', 'AIRLINE_ID', 'DISTANCE']
REFERENCE_ARTIFACT = 'monitoring/reference.json'


def build_reference(model, train, test, config, expected_f1):
    """Build the reference using training inputs and performance on the test set."""
    profile = Profile()
    for start in range(0, len(test), EVALUATION_BATCH_SIZE):
        test_batch = test.iloc[start:start + EVALUATION_BATCH_SIZE]
        predictions = model.predict(test_batch[base_feature_columns(config)])
        observed_columns = [*INPUT_GROUP_COLUMNS, config['features']['target']]
        flights = test_batch[observed_columns].itertuples(index=False, name=None)
        for (origin, carrier, miles, truth), prediction in zip(flights, predictions, strict=True):
            profile.add({**input_groups(origin, carrier, miles), 'prediction': prediction}, truth)

    reference = profile.export()
    f1_macro = reference['groups']['all']['f1_macro']
    if abs(f1_macro - expected_f1) > 1e-8:
        raise ValueError('Historical reference does not reproduce test_f1_macro')
    return with_training_inputs(reference, train, config)


def distance_baselines(train):
    """Build distance references for all training flights and for late departures."""
    late_distances = []
    if 'DEPARTURE_TIME' in train:
        late_departures = train['DEPARTURE_TIME'].between(LATE_DEPARTURE_START, LATE_DEPARTURE_END)
        late_distances = train.loc[late_departures, 'DISTANCE']
    return {
        'distance_baseline': distance_baseline(train['DISTANCE']),
        'late_distance_baseline': distance_baseline(late_distances),
    }


def with_training_inputs(result, train, config):
    """Add input counts and distance baselines from the training sample."""
    reference = result.copy()
    training_inputs = {feature: Counter() for feature in reference['inputs']}
    for origin, carrier, miles in train[INPUT_GROUP_COLUMNS].itertuples(index=False, name=None):
        for feature, value in input_groups(origin, carrier, miles).items():
            training_inputs[feature][value] += 1
    reference['inputs'] = training_inputs
    reference.update(distance_baselines(train))
    reference['source'] = {
        'inputs_partition': 'train',
        'inputs_year': config['data']['train_year'],
        'inputs_rows': len(train),
        'performance_partition': 'test',
        'performance_year': config['data']['test_year'],
        'performance_rows': reference['groups']['all']['matched'],
        'performance_model': 'evaluation_before_production_refit',
        'production_refitted': config['training'].get('refit_on_train_and_test', False),
    }
    return reference


def _load_saved_reference(client, model_version):
    """Read the run's reference and verify that it belongs to the requested version."""
    run_id = model_version.run_id
    artifacts = client.list_artifacts(run_id, 'monitoring')
    if not any(item.path == REFERENCE_ARTIFACT for item in artifacts):
        return None

    reference = mlflow.artifacts.load_dict(f'runs:/{run_id}/{REFERENCE_ARTIFACT}')
    if str(reference['version']) != str(model_version.version) or reference['run_id'] != run_id:
        raise ValueError('Reference belongs to a different model version')
    return reference


def _write_full_reference(path, reference):
    write_json(path, reference)
    print(path, json.dumps(reference['groups']['all']))


def main() -> None:
    from src.training.train import dataset_sha256, load_dataset, sample_partition

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=os.getenv('MLFLOW_MODEL_NAME', 'flight-delay-classifier'))
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument('--alias', default='production')
    selector.add_argument('--version', help='Use a fixed registered version')
    parser.add_argument(
        '--distance-only', action='store_true',
        help='Export distance profiles from training inputs without scoring the registered model',
    )
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    client = MlflowClient()
    if args.version:
        model_version = client.get_model_version(args.model, args.version)
    else:
        model_version = client.get_model_version_by_alias(args.model, args.alias)
    run_id = model_version.run_id
    run = client.get_run(run_id)
    version_number = model_version.version

    output_path = args.output_dir / f'reference-{version_number}.json'
    if not args.distance_only:
        saved_reference = _load_saved_reference(client, model_version)
        if saved_reference is not None:
            _write_full_reference(output_path, saved_reference)
            return

    config = mlflow.artifacts.load_dict(f'runs:/{run_id}/config.json')
    if not args.distance_only and config['training'].get('refit_on_train_and_test', False):
        raise ValueError('Missing held-out reference. The registered model used the test year in its refit.')
    fingerprint = dataset_sha256(args.csv)
    if fingerprint != run.data.tags['dataset_sha256']:
        raise ValueError('The CSV fingerprint differs from the training run')
    config['data']['processed_path'] = str(args.csv.resolve())
    dataset = load_dataset(config)
    train = sample_partition(dataset, config, 'train', config['data']['sample_size'])
    identity = {
        'version': str(version_number),
        'run_id': run_id,
        'dataset_sha256': fingerprint,
        'model': args.model,
    }
    if args.distance_only:
        reference = {
            **identity,
            **distance_baselines(train),
            'source': {
                'scope': 'distance_input_only',
                'inputs_partition': 'train',
                'inputs_year': config['data']['train_year'],
                'inputs_rows': len(train),
            },
        }
        output_path = args.output_dir / f'distance-reference-{version_number}.json'
        write_json(output_path, reference)
        print(output_path)
        return

    test = sample_partition(dataset, config, 'test', config['data']['test_sample_size'])
    model = mlflow.sklearn.load_model(f'models:/{args.model}/{version_number}')
    reference = build_reference(model, train, test, config, run.data.metrics['test_f1_macro'])
    reference.update(identity, test_year=config['data']['test_year'])
    _write_full_reference(output_path, reference)


if __name__ == '__main__':
    main()
