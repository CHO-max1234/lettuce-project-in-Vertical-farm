"""Reconstruct Table 3 counts and compare saved mask-validation training logs."""
from pathlib import Path
import argparse
import pandas as pd
from table_review import compare,write_review,sha256

from segmentation_review import EPOCHS, PAPER_VALUES, validation_row

DATA=Path(__file__).resolve().parent.parent/'data'

def calculate(data_dir):
    names=['Table_03_crop_inventory.csv','Table_03_paired_inventory.csv','Table_S01_training_metadata.json']+[
        f'Table_S01_{model}_training_log.csv' for model in ['bed_top','bed_front','lettuce']]
    inputs={data_dir/n:sha256(data_dir/n) for n in names}
    crops=pd.read_csv(data_dir/names[0],dtype=str)
    pairs=pd.read_csv(data_dir/names[1],dtype=str)
    if crops.duplicated(['pair_id','camera']).any() or pairs.pair_id.duplicated().any():
        raise ValueError('Duplicate crop or pair key')
    counts=crops.groupby('pair_id').size()
    if (counts>2).any():raise ValueError('Unexpected camera multiplicity')
    front=set(crops.loc[crops.camera.eq('cam2'),'pair_id'])
    top=set(crops.loc[crops.camera.isin(['cam0','cam1']),'pair_id'])
    if set(pairs.pair_id)!=front&top:raise ValueError('Pair inventory differs from camera intersection')
    start=pd.to_datetime(pairs.capture_date.min(),format='%Y%m%d')
    end=pd.to_datetime(pairs.capture_date.max(),format='%Y%m%d')
    rows=[];details={}
    for model, values in PAPER_VALUES.items():
        validation, source, _ = validation_row(data_dir, model)
        details[model] = {'validation_epoch': EPOCHS[model], 'source': source}
        for metric, value in zip(('map50','map50_95'), values[2:]):
            compare(rows,model,metric,float(validation[metric]),value,3,source)
    assigned=int(crops.assignment_status.eq('ASSIGNED').sum())
    operational=dict(assigned=assigned,eligible=len(crops),assigned_percent=100*assigned/len(crops),
        paired=len(pairs),available_front=len(front),paired_percent=100*len(pairs)/len(front),
        plants=len(pairs[['bed_id','physical_slot']].drop_duplicates()),observations=len(pairs),
        calendar_span_days=(end-start).days+1)
    reported=dict(assigned=58018,eligible=64596,assigned_percent=89.8,paired=28953,available_front=32847,
        paired_percent=88.1,plants=858,observations=28953,calendar_span_days=58)
    for key,value in reported.items():compare(rows,'operational',key,operational[key],value,1 if 'percent' in key else 0,'saved crop/pair inventory')
    ocr = data_dir / 'mva' / 'e04_ocr_counts.csv'
    ocr_digest = sha256(ocr)
    rows_ocr = pd.read_csv(ocr)
    combined = rows_ocr.loc[rows_ocr.period.eq('combined')].iloc[0]
    periods = rows_ocr.loc[rows_ocr.period.ne('combined')]
    exact_matches = int(periods.agreement.sum())
    eligible_readings = int(periods.valid_human.sum())
    if (exact_matches, eligible_readings) != (combined.agreement, combined.valid_human):
        raise ValueError('The combined OCR counts differ from the period totals')
    compare(rows, 'OCR', 'matching_bed_numbers', exact_matches, 12720, 0, 'archived CAM1 visual comparison')
    compare(rows, 'OCR', 'eligible_visual_readings', eligible_readings, 13252, 0, 'archived CAM1 visual comparison')
    compare(rows, 'OCR', 'exact_agreement_with_recorded_visual_reading_percent',
            100 * exact_matches / eligible_readings, 96.0, 1, 'archived CAM1 visual comparison')
    details.update(date_min=start.strftime('%Y-%m-%d'),date_max=end.strftime('%Y-%m-%d'),
        observed_dates=int(pairs.capture_date.nunique()),calendar_span_days=(end-start).days+1,
        longitudinal_identity='unique bed_id + physical_slot in the paired dataset',
        limitations='Training-log comparison does not recompute AP from images/masks. OCR counts were retained from the archived CAM1 comparison.')
    return rows, {**inputs, ocr: ocr_digest}, details

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=DATA)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    rows,inputs,details=calculate(args.data_dir)
    write_review('Table_03',rows,inputs,args.output_dir,
        'Operational-count reconstruction and training-log comparison; missing evidence remains UNVERIFIED.',details)

if __name__=='__main__':main()

