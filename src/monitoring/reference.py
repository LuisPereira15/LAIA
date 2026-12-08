"""Historical training inputs and held-out performance of the evaluation model."""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from src.monitoring.profile import Profile
from src.monitoring.flights import input_groups
from src.monitoring.json_io import write_json
from src.preprocessing.pipeline import base_feature_columns


def build_reference(model, train, test, config, expected_f1):
    profile = Profile()
    for start in range(0, len(test), 10000):
        part = test.iloc[start:start + 10000]
        predictions = model.predict(part[base_feature_columns(config)])
        values = part[['ORIGIN_AIRPORT', 'AIRLINE_ID', 'DISTANCE', config['features']['target']]]
        for (origin, carrier, miles, truth), prediction in zip(values.itertuples(index=False, name=None),
                                                              predictions, strict=True):
            profile.add({**input_groups(origin, carrier, miles), 'prediction': prediction}, truth)
    result = profile.export()
    if abs(result['groups']['all']['f1_macro'] - expected_f1) > 1e-8:
        raise ValueError('Historical reference does not reproduce test_f1_macro')
    return with_training_inputs(result, train, config)


def with_training_inputs(result, train, config):
    """Keep held-out performance and describe inputs using the training partition."""
    result = result.copy()
    inputs = {key: Counter() for key in result['inputs']}
    for row in train[['ORIGIN_AIRPORT', 'AIRLINE_ID', 'DISTANCE']].itertuples(index=False, name=None):
        for key, value in input_groups(*row).items():
            inputs[key][value] += 1
    result['inputs'] = inputs
    result['source'] = {
        'inputs_partition': 'train', 'inputs_year': config['data']['train_year'], 'inputs_rows': len(train),
        'performance_partition': 'test', 'performance_year': config['data']['test_year'],
        'performance_rows': result['groups']['all']['matched'], 'performance_model': 'evaluation_before_production_refit',
        'production_refitted': config['training'].get('refit_on_train_and_test', False),
    }
    return result


def main():
    from src.training.train import dataset_sha256, load_dataset, sample_partition
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=os.getenv('MLFLOW_MODEL_NAME', 'flight-delay-classifier'))
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument('--alias', default='production')
    selector.add_argument('--version', help='Use a fixed registered version')
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    client = MlflowClient()
    if args.version:
        version = client.get_model_version(args.model, args.version)
    else:
        version = client.get_model_version_by_alias(args.model, args.alias)
    run = client.get_run(version.run_id)
    out = args.output_dir / f'reference-{version.version}.json'
    if any(item.path == 'monitoring/reference.json' for item in client.list_artifacts(version.run_id, 'monitoring')):
        profile = mlflow.artifacts.load_dict(f'runs:/{version.run_id}/monitoring/reference.json')
        if str(profile['version']) != str(version.version) or profile['run_id'] != version.run_id:
            raise ValueError('Reference belongs to a different model version')
        write_json(out, profile)
        print(out, json.dumps(profile['groups']['all']))
        return
    config = mlflow.artifacts.load_dict(f'runs:/{version.run_id}/config.json')
    if config['training'].get('refit_on_train_and_test', False):
        raise ValueError('Missing held-out reference. The registered model used the test year in its refit.')
    fingerprint = dataset_sha256(args.csv)
    if fingerprint != run.data.tags['dataset_sha256']:
        raise ValueError('The CSV fingerprint differs from the training run')
    config['data']['processed_path'] = str(args.csv.resolve())
    data = load_dataset(config)
    train = sample_partition(data, config, 'train', config['data']['sample_size'])
    test = sample_partition(data, config, 'test', config['data']['test_sample_size'])
    model = mlflow.sklearn.load_model(f'models:/{args.model}/{version.version}')
    profile = build_reference(model, train, test, config, run.data.metrics['test_f1_macro'])
    profile.update(version=str(version.version), run_id=version.run_id, dataset_sha256=fingerprint,
                   test_year=config['data']['test_year'], model=args.model)
    write_json(out, profile)
    print(out, json.dumps(profile['groups']['all']))


if __name__ == '__main__':
    main()
