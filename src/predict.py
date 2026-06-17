"""Load saved XGBoost model and predict test set."""
import gc, sys, time
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import engineer_features, compute_v4_features

ID_COL = 'id'
TARGET_COL = 'flag'
DATA_DIR = Path('data')
OUTPUT_DIR = Path('output')
MODELS_DIR = Path('models')
CACHE_DIR = Path('features')


def main():
    for d in [OUTPUT_DIR]:
        d.mkdir(exist_ok=True)

    print('=' * 60)
    print('  XGBoost v4 — Inference')
    print('=' * 60)
    t_start = time.time()

    # Step 1: Load features
    cache_test_v3 = CACHE_DIR / 'test_v3.parquet'
    if cache_test_v3.exists():
        print('\n[1] Loading cached test features...', flush=True)
        test = pl.read_parquet(cache_test_v3)
    else:
        print('\n[1] Engineering test features from raw data...', flush=True)
        t0 = time.time()
        test = engineer_features(DATA_DIR / 'test_data.parquet', is_train=False)
        print(f'  Test: {test.shape} [{time.time()-t0:.0f}s]', flush=True)
        gc.collect()

    # Step 2: Compute v4 features
    print('\n[2] Computing v4 time-series features...', flush=True)
    t0 = time.time()
    v4_test = compute_v4_features(DATA_DIR / 'test_data.parquet')
    test = test.join(v4_test, on=ID_COL, how='left')
    del v4_test; gc.collect()
    print(f'  [{time.time()-t0:.0f}s]', flush=True)

    # Step 3: Load model
    model_path = MODELS_DIR / 'xgb_v4.model'
    if not model_path.exists():
        print(f'  ERROR: model not found at {model_path}', flush=True)
        return
    model = xgb.Booster()
    model.load_model(str(model_path))
    print(f'\n[3] Model loaded: {model_path}', flush=True)

    # Step 4: Align feature columns with model
    feature_cols = [c for c in test.columns if c not in (ID_COL, TARGET_COL)]
    test_ids = test[ID_COL].to_numpy()
    X_test = test[feature_cols].to_numpy().astype(np.float32)
    del test; gc.collect()
    X_test = np.nan_to_num(X_test, nan=0.0)

    print('\n[4] Predicting test...', flush=True)
    t0 = time.time()
    test_preds = model.predict(xgb.DMatrix(X_test))
    del X_test; gc.collect()

    import pandas as pd
    output_path = OUTPUT_DIR / 'submission.csv'
    pd.DataFrame({'id': test_ids, 'flag': test_preds}).to_csv(output_path, index=False)
    print(f'  Saved: {output_path}  [{time.time()-t0:.0f}s]', flush=True)

    total = time.time() - t_start
    print('\n' + '=' * 60)
    print(f'  DONE — total: {total:.0f}s')
    print('=' * 60)


if __name__ == '__main__':
    main()
