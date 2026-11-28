"""Apply the fixed E05 harvest rule and score the 89 reviewed third-cycle targets."""

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'pipeline')]
import settings as CYCLE
from runtime import load_shared


def evaluate_targets(target_archive, decisions_path):
    targets = pd.read_csv(target_archive, dtype={'record_id': str})
    decisions = pd.read_csv(decisions_path, dtype={'record_id': str}, low_memory=False)
    decision_columns = [column for column in decisions if column.startswith('d_step_')]
    if len(targets) != 89 or not targets.record_id.is_unique or not decisions.record_id.is_unique:
        raise ValueError('The reviewed targets or harvest decisions have invalid record IDs')
    if not targets.record_id.isin(decisions.record_id).all():
        raise ValueError('A reviewed target is missing from the C-step decisions')
    rows = targets.merge(decisions[['record_id', *decision_columns]], on='record_id',
                         how='left', sort=False, validate='one_to_one')
    valid = rows.d_step_status.eq('OK')
    eligible = rows.Stage_human.eq(4) & rows.fresh_weight_g.ge(120)
    predicted = rows.loc[valid, 'd_step_harvest_ornot'].astype(bool)
    reference = eligible[valid]
    tp = int((reference & predicted).sum())
    tn = int((~reference & ~predicted).sum())
    fp = int((~reference & predicted).sum())
    fn = int((reference & ~predicted).sum())
    rows['reference_harvest_eligible'] = eligible
    return rows, {
        'target': len(rows), 'valid': int(valid.sum()), 'unavailable': int((~valid).sum()),
        'reference_eligible': int(reference.sum()), 'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'precision': tp / (tp + fp) if tp + fp else None,
        'recall': tp / (tp + fn) if tp + fn else None,
        'f1': 2 * tp / (2 * tp + fp + fn) if tp + fn else None,
        'probability_source': 'five_paired_stage_weight_folds',
        'predicted_weight_source': CYCLE.C_MODEL_TAG,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--c-run', type=Path, required=True)
    parser.add_argument('--target-evaluation', type=Path, required=True)
    args = parser.parse_args()
    shared = load_shared('cycle3_e05_harvest', 'model/4. Decide_harvest.py')
    output = CYCLE.MODEL_OUTPUT / '07_D-step'
    run = shared.main([
        '--c-run', str(args.c_run), '--output-dir', str(output), '--season-id', CYCLE.SEASON_ID,
        '--selection', str(CYCLE.HARVEST_RULE), '--model-scope', 'e05_external_cycle3',
    ])
    rows, metrics = evaluate_targets(args.target_evaluation, run / '01_D_step_harvest_decisions.csv')
    rows.to_csv(run / 'target_predictions.csv', index=False, encoding='utf-8-sig')
    (run / 'target_harvest_metrics.json').write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    pointer = output / 'latest_completed.json'
    temporary = pointer.with_suffix('.writing')
    temporary.write_text(json.dumps({'run': str(run)}, indent=2) + '\n', encoding='utf-8')
    temporary.replace(pointer)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()

