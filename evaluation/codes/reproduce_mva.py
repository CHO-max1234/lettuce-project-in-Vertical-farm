"""Recalculate the MVA table values from the accompanying evaluation records."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation_metrics import binary_metrics, regression_metrics, sha256

DATA = Path(__file__).resolve().parents[1] / 'data'
MVA = DATA / 'mva'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def tracking_tables():
    methods = read_json(MVA / 'e02_counts.json')
    assignments = pd.DataFrame(methods)
    assert (assignments.n == 304).all()
    assignments['correct_rate'] = assignments.correct / assignments.n
    assignments['overlap_correct_rate'] = assignments.overlap_correct / assignments.overlap_n
    assignments['wrong_rate'] = assignments.wrong / assignments.n
    assignments['usable_rate'] = assignments.usable / assignments.n
    assignments['calendar_adjacent_anomaly_rate'] = assignments.anomalies / assignments.adjacent_pairs
    e03 = read_json(MVA / 'e03_evidence.json')
    cycles = pd.DataFrame(e03['paper']).set_index('cycle', verify_integrity=True)
    scoring = pd.read_csv(MVA / 'e03_external_scoring.csv')
    outcomes = {
        '정배정': 'correct', '오배정': 'wrong', '미할당': 'unassigned',
        '대조 보류': 'match_hold', '원본 판정불가': 'raw_unknown',
    }
    external_counts = pd.crosstab(scoring.cycle, scoring.outcome).rename(columns=outcomes)
    expected_counts = cycles.loc[external_counts.index, list(outcomes.values())]
    pd.testing.assert_frame_equal(
        external_counts.loc[:, expected_counts.columns], expected_counts,
        check_names=False,
    )
    pd.testing.assert_series_equal(
        scoring.groupby('cycle').frame.nunique(), cycles.loc[external_counts.index, 'frames'],
        check_names=False,
    )
    assert (cycles[['correct','wrong','unassigned','match_hold']].sum(axis=1) == cycles.N).all()
    cycles['correct_rate'] = cycles.correct / cycles.N
    cycles['wrong_rate'] = cycles.wrong / cycles.N
    cycles['unassigned_rate'] = cycles.unassigned / cycles.N
    cycles['calendar_adjacent_anomaly_rate'] = cycles.area_count / cycles.area_total
    return {'Table_04': assignments, 'Table_10': cycles.reset_index()}


def classification_rows(experiment, variants):
    frame = pd.read_csv(MVA / experiment / 'test_predictions.csv').set_index('uid',verify_integrity=True)
    assert len(frame) == 668 and frame.bed.nunique() == 19
    target = frame[[f'soft_{i}' for i in range(5)]].to_numpy()
    reference = frame.stage.to_numpy()
    rows = []
    for variant in variants:
        probability = frame[[f'{variant}_p{i}' for i in range(5)]].to_numpy()
        predicted = frame[f'{variant}_pred_stage'].to_numpy()
        np.testing.assert_array_equal(probability.argmax(axis=1), predicted)
        stages = [binary_metrics(reference == i, predicted == i) for i in range(5)]
        count = int((np.abs(reference-predicted) >= 2).sum())
        rows.append({
            'model': variant, 'n': len(frame), 'beds': frame.bed.nunique(),
            'accuracy': float(np.mean(reference == predicted)),
            'macro_f1': np.mean([stage['f1'] for stage in stages]),
            'stage3_recall': stages[3]['recall'], 'stage4_recall': stages[4]['recall'],
            'large_errors': count, 'large_error_rate': count/len(frame),
            'expected_stage_mae': np.abs((probability-target)@np.arange(5)).mean(),
            'soft_ce': -(target*np.log(probability.clip(min=1e-15))).sum(axis=1).mean(),
        })
    return pd.DataFrame(rows)


def load_e5():
    folder = MVA/'e5'
    run = read_json(folder/'run.json')
    for record in run['outputs'].values():
        if sha256(folder/record['path']) != record['sha256']:
            raise ValueError(f"Archived input hash changed: {record['path']}")
    frame = pd.read_csv(folder/'predictions.csv', float_precision='round_trip')
    return frame.loc[frame.split.eq('test')].set_index('manifest_row_id',verify_integrity=True), run


def replay_models(frame, run):
    from catboost import CatBoostRegressor

    folder = MVA/'e5'
    with np.load(folder/'design.npz', allow_pickle=False) as archive:
        test = archive['split']=='test'
        frame = frame.loc[archive['manifest_row_id'][test]]
        feature_names = archive['feature_names'].tolist()
        feature_indices = {name:index for index,name in enumerate(feature_names)}
        for fit in run['seed_results']:
            path = folder/'models'/fit['model']
            if sha256(path) != fit['model_sha256']:
                raise ValueError(f'Saved model hash changed: {path.name}')
            model = CatBoostRegressor()
            model.load_model(str(path))
            positions = [feature_indices[name] for name in model.feature_names_]
            prediction = model.predict(archive['X'][test][:,positions])
            tag, seed = fit['tag'], fit['seed']
            if tag == 'residual':
                prediction += archive['base_prediction'][test]
            np.testing.assert_allclose(prediction, frame[f'pred_seed_{tag}_{seed}'], rtol=0, atol=1e-9)
        for case in run['cases']:
            tag = case['tag']
            seed_columns = [f'pred_seed_{tag}_{seed}' for seed in run['random_seeds']]
            np.testing.assert_allclose(frame[seed_columns].mean(axis=1), frame[f'pred_{tag}'], rtol=0, atol=1e-9)
        np.testing.assert_allclose(
            (frame.pred_stacking + frame.pred_residual) / 2, frame.pred_blend,
            rtol=0, atol=1e-9,
        )
    print(f"Verified {len(run['seed_results'])} saved CatBoost fits on {len(frame)} test records.")


def regression_tables(frame,run):
    assert len(frame)==268
    feature_counts = {
        tag: sum(field['used'][tag] for field in run['feature_catalog'])
        for tag in ('current','current_env','current_history','stacking','direct','residual')
    }
    assert (feature_counts['direct'],feature_counts['residual'],feature_counts['stacking']) == (302,302,303)
    def row(tag):
        return {'model':tag, **regression_metrics(frame.fresh_weight_g,frame[f'pred_{tag}'])}

    feature_comparison = [dict(row(tag),features=feature_counts[tag])
                          for tag in ('current','current_env','current_history','stacking')]
    model_comparison = [row(tag) for tag in ('cnn','direct','stacking','residual','blend')]
    return {'Table_06': pd.DataFrame(feature_comparison), 'Table_07': pd.DataFrame(model_comparison)}


def heading_macro_f1(cycle, evaluated, saved):
    if cycle == 'Cycle 1':
        # This receipt reports the separate refitted reference classifier.
        return saved['macro_f1']
    cycle_number = int(cycle.split()[-1])
    archived = pd.read_csv(
        DATA / f'Cycle_external_legacy_cycle{cycle_number}_predictions.csv',
        dtype={'sample_id': 'string'},
    ).set_index('sample_id', verify_integrity=True).loc[evaluated.sample_id]
    np.testing.assert_array_equal(archived.human_stage, evaluated.actual_stage)
    if len(archived) != saved['n']:
        raise ValueError(f'Archived heading-stage sample count changed for {cycle}')
    per_stage = [
        binary_metrics(archived.human_stage.eq(stage), archived.cnn_pred_stage.eq(stage))['f1']
        for stage in saved['labels']
    ]
    result = float(np.mean(per_stage))
    np.testing.assert_allclose(result, saved['macro_f1'], atol=1e-12, rtol=0)
    return result


def decision_tables():
    external = pd.read_csv(MVA/'external_predictions.csv',dtype={'sample_id':'string'},float_precision='round_trip')
    receipt = read_json(MVA/'external_receipt.json')
    if sha256(MVA/'external_predictions.csv') != receipt['predictions']['sha256']:
        raise ValueError('External prediction archive hash changed')
    p4 = receipt['thresholds']['p4_min']
    weight_g = receipt['thresholds']['predicted_weight_min_g']
    eligible = external.loc[external.included]
    for tag in ('stacking', 'residual'):
        seeds = [f'e5_seed_{tag}_{seed}_g' for seed in receipt['seed_ids']]
        np.testing.assert_allclose(eligible[seeds].mean(axis=1), eligible[f'e5_{tag}_g'], atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        (eligible.e5_stacking_g + eligible.e5_residual_g) / 2,
        eligible.e5_blend_g, atol=1e-9, rtol=0,
    )
    main = external.loc[external.cycle.eq('Cycle 1') & external.included].set_index('sample_id',verify_integrity=True)
    old = pd.read_csv(DATA/'Cycle1_harvest_legacy_predictions.csv',dtype={'sample_id':'string'}).set_index('sample_id',verify_integrity=True)
    old = old.loc[main.index]
    np.testing.assert_allclose(old.cnn_p4,main.p4,rtol=0,atol=1e-10)
    reference = main.actual_stage.eq(4) & main.fresh_weight_g.ge(weight_g)
    stage_gate = main.p4.ge(p4)
    weight_gate = main.e5_blend_g.ge(weight_g)
    rules = [
        ('p4_only',stage_gate), ('weight_only',weight_gate),
        ('argmax_and_weight',old.cnn_pred_stage.eq(4) & weight_gate),
        ('p4_and_weight',stage_gate & weight_gate),
    ]
    harvest = pd.DataFrame([{'rule': name, **binary_metrics(reference,prediction)}
                            for name,prediction in rules])
    validation = []
    for cycle, attempted in external.groupby('cycle',sort=True):
        evaluated = attempted.loc[attempted.included]
        row = {'cycle': cycle,'target':len(attempted),'valid':len(evaluated)}
        for name, column in (('cnn','baseline_weight_g'),('blend','e5_blend_g')):
            value = regression_metrics(evaluated.fresh_weight_g,evaluated[column])
            row.update({f'{name}_{k}':v for k,v in value.items() if k != 'n'})
        reference = evaluated.actual_stage.eq(4) & evaluated.fresh_weight_g.ge(weight_g)
        predicted = evaluated.p4.ge(p4) & evaluated.e5_blend_g.ge(weight_g)
        result = binary_metrics(reference,predicted)
        if result['actual_positives']==0:
            result['f1']=None
        row.update({f'harvest_{k}':v for k,v in result.items() if k != 'n'})
        row['heading_macro_f1'] = heading_macro_f1(
            cycle, evaluated, receipt['cycles'][cycle]['heading_stage'],
        )
        validation.append(row)
    return {'Table_08': harvest, 'Table_11': pd.DataFrame(validation)}


def front_view_table():
    frame = pd.read_csv(MVA/'Table_S08_predictions.csv')
    if not frame.manifest_row_id.is_unique or not frame.top_timestamp.eq(frame.front_timestamp).all():
        raise ValueError('E09 records must be unique simultaneous image pairs')
    np.testing.assert_array_equal(frame.in_primary, frame.front_pair_status.eq('KEY_MATCHED'))
    primary = frame.loc[frame.in_primary]
    assert len(primary)==61 and len(frame)==81
    for model in ('pred_top_303', 'pred_top_front_305'):
        seed_columns = [col for col in frame if col.startswith(f'{model}_')]
        if len(seed_columns) != 3:
            raise ValueError(f'Expected three E09 fits for {model}')
        np.testing.assert_allclose(frame[seed_columns].mean(axis=1), frame[model], atol=1e-9, rtol=0)
    rows = [{'cohort':name,'features':features,**regression_metrics(part.fresh_weight_g,part[column])}
            for name,part in (('primary',primary),('all_pairs',frame))
            for features,column in ((303,'pred_top_303'),(305,'pred_top_front_305'))]
    result = pd.DataFrame(rows)
    result['delta_mae_g'] = result.groupby('cohort').mae_g.diff()
    return result


def feature_inventory(run):
    groups = {
        '현재 임베딩':'Current image embedding',
        '현재 영상':'Current image features',
        '영상 이력':'Image history',
        '임베딩 이력':'Embedding history',
        '현재 단계 CNN':'CNN current and history',
        'CNN 이력':'CNN current and history',
        '환경':'Environmental',
        '추적·시간':'Tracking and temporal',
        '현재 생체중 CNN':'CNN-predicted weight',
    }
    rows = pd.DataFrame([
        {'feature_group':groups[field['group']], **{tag:field['used'][tag] for tag in ('direct','residual','stacking')}}
        for field in run['feature_catalog']
    ])
    counts = rows.groupby('feature_group',sort=False).sum()
    counts.loc['Total'] = counts.sum()
    assert counts.loc['Total'].tolist() == [302,302,303]
    return counts.reset_index()


def main(selected=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path, default=DATA.parent/'outputs'/'mva')
    parser.add_argument('--replay-models',action='store_true')
    args=parser.parse_args()
    tables={}
    if selected in (None,'Table_04','Table_10'):
        tables.update(tracking_tables())
    if selected in (None,'Table_05'):
        tables['Table_05'] = classification_rows('e7',('hard_ce','soft_ce'))
    if selected in (None,'Table_02','Table_06','Table_07') or args.replay_models:
        frame,run = load_e5()
        tables['Table_02'] = feature_inventory(run)
        tables.update(regression_tables(frame,run))
        if args.replay_models:
            replay_models(frame,run)
    if selected in (None,'Table_08','Table_11'):
        tables.update(decision_tables())
    if selected in (None,'Table_S07'):
        tables['Table_S07'] = classification_rows('e8',('soft_ce','soft_ordinal'))
    if selected in (None,'Table_S08'):
        tables['Table_S08'] = front_view_table()
    if selected is not None:
        tables={selected:tables[selected]}
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for table,values in tables.items():
        values.to_csv(args.output_dir/f'{table}.csv',index=False)
    print(f'Recalculated {len(tables)} tables in {args.output_dir}.')


if __name__=='__main__':
    main()
