"""Use the shared E05 environmental formulas for the third-cycle sensor records."""

from runtime import load_shared

_e5 = load_shared('cycle3_e05_environment', 'model/3. Fuse_growth_history.py')
ENV_COLS = _e5.ENV_COLS
RAW = _e5.RAW
derive = _e5.derive
join_current = _e5.join_current
component_contracts = _e5.component_contracts
