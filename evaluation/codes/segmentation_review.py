"""Select the validation rows documented in the revised manuscript."""

import json
import pandas as pd

EPOCHS = {'bed_top': 23, 'bed_front': 93, 'lettuce': 40}
PAPER_VALUES = {
    'bed_top': (.995,.990,.994,.866),
    'bed_front': (.986,.981,.986,.802),
    'lettuce': (.859,.877,.935,.726),
}
MASK_METRICS = ('precision','recall','map50','map50_95')


def validation_row(data_dir, model):
    logs = pd.read_csv(data_dir/f'Table_S01_{model}_training_log.csv')
    epoch = EPOCHS[model]
    selected = logs.set_index('epoch',verify_integrity=True).loc[epoch]
    if model == 'lettuce':
        metadata = json.loads((data_dir/'Table_S01_training_metadata.json').read_text(encoding='utf-8'))
        saved = metadata['lettuce']['retained_checkpoint']['train_metrics']
        if not all(abs(selected[key]-saved[key]) < 1e-10 for key in MASK_METRICS):
            raise ValueError('Epoch 40 and retained lettuce checkpoint metrics differ')
        source = 'retained post-training validation and epoch 40 archive log'
    else:
        source = f'archived validation log epoch {epoch}'
    return selected, source, len(logs)
