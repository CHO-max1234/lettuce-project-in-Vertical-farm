"""Validate the released E05 Blend and its prediction inputs."""

import hashlib
import json
from pathlib import Path

MODEL_TAG = 'e05_blend50'
SEEDS = (260725, 260726, 260727)
ENVIRONMENT_FEATURES = [
    'capped_gdd_cum', 'capped_gdd_day', 'past_7d_capped_gdd_sum',
    'heat_hours_28_ratio', 'heat_degree_hours_28', 'vpd_hours_ratio_1_8',
    'vpd_degree_hours_1_8', 'hot_dry_load_28_1_8', 'past_7d_hot_dry_load_sum',
    'daily_average_ec', 'water_air_gap_day', 'water_air_gap_day_abs',
]


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def file_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def environment_contract():
    return {
        'schema': 'e05_manuscript12',
        'features': ENVIRONMENT_FEATURES,
        'daily_cutoff': 'Previous completed calendar day and preceding seven completed days',
        'missing_value': 'NaN, handled by the released CatBoost fits',
        'external_cycle_2': 'All 12 inputs missing',
        'external_cycle_3': 'Observed temperature, humidity and EC. Both daytime water-air inputs missing.',
    }


def component_contracts(root):
    """Read the ordered 303/302 inputs and model hashes from the E05 receipt."""
    root = Path(root)
    receipt = root / 'run.json'
    run = read_json(receipt)
    if not run['complete'] or tuple(run['random_seeds']) != SEEDS:
        raise ValueError('Unexpected E05 training receipt or seed list')
    catalog = run['feature_catalog']
    result = {}
    for mode, tag, count in (('direct_stacking', 'stacking', 303), ('residual', 'residual', 302)):
        features = [row['column'] for row in catalog if row['used'][tag]]
        environment = [row['column'] for row in catalog if row['used'][tag] and row['group'] == '환경']
        if len(features) != count or len(set(features)) != count or environment != ENVIRONMENT_FEATURES:
            raise ValueError(f'{mode}: E05 feature catalog differs from the manuscript contract')
        fits = {item['seed']: item for item in run['seed_results'] if item['tag'] == tag}
        if set(fits) != set(SEEDS):
            raise ValueError(f'{mode}: incomplete E05 model ensemble')
        members = [fits[seed] for seed in SEEDS]
        if any(member['features'] != count or member['model'] != f"{tag}_{member['seed']}.cbm"
               for member in members):
            raise ValueError(f'{mode}: invalid E05 model record')
        result[mode] = (root / 'models', {
            'features': features, 'seeds': members, 'receipt': receipt, 'catboost': run['catboost'],
        })
    if result['direct_stacking'][1]['features'] != result['residual'][1]['features'] + ['pred_weight_cnn']:
        raise ValueError('E05 Stacking must add exactly the baseline CNN fresh-weight prediction')
    return result


def validate_harvest_rule(path, original):
    """Check the applied E05 rule against the archived validation selection."""
    rule = read_json(path)
    source = read_json(original)
    choice = rule['selected']['fusion_selected']
    source_choice = source['selected'][source['primary_rule']]
    if (rule['weight_model'] != MODEL_TAG or rule['selection_split'] != 'valid'
            or rule['test_read_for_selection'] is not False
            or source['selection_split'] != 'valid' or source['test_read_for_selection'] is not False
            or rule['target_definition'] != source['target_definition']
            or rule['frozen_utc'] != source['frozen_utc']
            or rule['threshold_source_sha256'] != file_digest(original)
            or rule['threshold_source_weight_model'] != source['weight_model']
            or choice['strategy'] != 'fusion_selected'
            or (choice['p4_threshold'], choice['weight_threshold_g']) != (0.30, 120.0)
            or any(choice[k] != source_choice[k] for k in ('p4_threshold', 'weight_threshold_g'))):
        raise ValueError('The E05 harvest rule differs from the frozen validation thresholds')
    return rule


def inspect_artifacts(root, expected_model_tag=MODEL_TAG, model_root=None, rule_path=None):
    """Check the active pipeline artifacts without image inference or file writes."""
    root = Path(root).resolve()
    main = Path(__file__).resolve().parents[1]
    model_root = Path(model_root) if model_root is not None else main.parent / 'evaluation' / 'data' / 'mva' / 'e5'
    rule_path = Path(rule_path) if rule_path is not None else main / 'artifacts' / 'mva_harvest_rule.json'
    missing, mismatched, seen = [], [], set()
    total_bytes = 0

    def check(path, digest, size=None):
        nonlocal total_bytes
        path = path.resolve()
        if not path.is_file():
            missing.append(str(path))
            return
        actual_size = path.stat().st_size
        total_bytes += actual_size
        if (size is not None and actual_size != size) or file_digest(path) != digest:
            mismatched.append(str(path))

    manifest_path = root / 'manifest.json'
    manifest = read_json(manifest_path) if manifest_path.is_file() else {'files': []}
    if not manifest_path.is_file():
        missing.append(str(manifest_path))
    for item in manifest['files']:
        name = item['path']
        path = (root / name).resolve()
        if not path.is_relative_to(root) or name in seen:
            raise ValueError(f'Invalid or duplicate artifact path: {name}')
        seen.add(name)
        if not name.startswith('c_step/'):
            check(path, item['sha256'], item['bytes'])
    counts, model_error = {}, None
    try:
        components = component_contracts(model_root)
        for mode, (folder, metadata) in components.items():
            counts[mode] = len(metadata['features'])
            for item in metadata['seeds']:
                check(folder / item['model'], item['model_sha256'])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        model_error = str(exc)
    rule_error = None
    try:
        if expected_model_tag != MODEL_TAG:
            raise ValueError(f'Unexpected active Blend: {expected_model_tag}')
        validate_harvest_rule(rule_path, root / 'harvest_rule.json')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        rule_error = str(exc)

    ready = bool(seen) and not (missing or mismatched or model_error or rule_error)
    return dict(
        status='FILES_VERIFIED' if ready else 'FILES_INCOMPLETE',
        files_checked=sum(not name.startswith('c_step/') for name in seen) + (6 if counts else 0),
        total_bytes=total_bytes, missing=missing, mismatched=mismatched, pipeline_ready=ready,
        c_step=dict(model=MODEL_TAG, compatible=not model_error, feature_counts=counts,
                    environment=environment_contract(), error=model_error),
        harvest_rule=dict(compatible=not rule_error, error=rule_error),
        classification=dict(standalone='single_refitted_reference', operational='five_paired_stage_weight_folds',
                            matched_comparison='E07'),
        model_inference=False, writes=0,
    )

