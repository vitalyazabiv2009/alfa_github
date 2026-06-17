"""Train XGBoost with v3 + v4 features and save model."""
import gc, sys, time
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import engineer_features, compute_v4_features

ID_COL = 'id'
TARGET_COL = 'flag'
SEED = 42
DATA_DIR = Path('data')
OUTPUT_DIR = Path('output')
MODELS_DIR = Path('models')
CACHE_DIR = Path('features')

XGB_PARAMS = {
    'objective': 'binary:logistic', 'eval_metric': 'auc', 'tree_method': 'hist',
    'max_depth': 7, 'eta': 0.03, 'subsample': 0.8, 'colsample_bytree': 0.8,
    'min_child_weight': 5, 'gamma': 0, 'scale_pos_weight': 10, 'seed': SEED,
    'verbosity': 1,
}
N_ROUNDS = 1500
EARLY_STOP = 50


def main():
    for d in [OUTPUT_DIR, MODELS_DIR, CACHE_DIR]:
        d.mkdir(exist_ok=True)

    print('=' * 60)
    print('  XGBoost v4 — v3 + time-series features')
    print('=' * 60)
    t_start = time.time()

    # Step 1: Feature engineering
    cache_v3 = CACHE_DIR / 'train_v3.parquet'
    cache_test_v3 = CACHE_DIR / 'test_v3.parquet'

    if cache_v3.exists() and cache_test_v3.exists():
        print('\n[1] Loading cached features...', flush=True)
        train = pl.read_parquet(cache_v3)
        test = pl.read_parquet(cache_test_v3)
    else:
        print('\n[1] Engineering features from raw data...', flush=True)
        t0 = time.time()
        train = engineer_features(DATA_DIR / 'train_data.parquet', is_train=True)
        train.write_parquet(cache_v3)
        print(f'  Train: {train.shape} [{time.time()-t0:.0f}s]', flush=True)

        t0 = time.time()
        test = engineer_features(DATA_DIR / 'test_data.parquet', is_train=False)
        test.write_parquet(cache_test_v3)
        print(f'  Test: {test.shape} [{time.time()-t0:.0f}s]', flush=True)
        gc.collect()

    # Step 2: V4 time-series features
    print('\n[2] Computing v4 time-series features...', flush=True)
    t0 = time.time()
    v4_train = compute_v4_features(DATA_DIR / 'train_data.parquet')
    v4_test = compute_v4_features(DATA_DIR / 'test_data.parquet')
    train = train.join(v4_train, on=ID_COL, how='left')
    test = test.join(v4_test, on=ID_COL, how='left')
    del v4_train, v4_test; gc.collect()
    print(f'  [{time.time()-t0:.0f}s]', flush=True)

    # Step 3: Prepare data
    print('\n[3] Preparing data...', flush=True)
    feature_cols = [c for c in train.columns if c not in (ID_COL, TARGET_COL)]
    test_ids = test[ID_COL].to_numpy()

    X = train[feature_cols].to_numpy().astype(np.float32)
    y = train[TARGET_COL].to_numpy().astype(np.float32)
    X_test = test[feature_cols].to_numpy().astype(np.float32)
    del train, test; gc.collect()

    X = np.nan_to_num(X, nan=0.0)
    X_test = np.nan_to_num(X_test, nan=0.0)
    print(f'  Features: {len(feature_cols)}, NaNs → 0', flush=True)

    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    del X, y; gc.collect()
    print(f'  Train: {len(y_tr)}, Val: {len(y_va)}', flush=True)

    dtrain = xgb.DMatrix(X_tr, label=y_tr)
    dval = xgb.DMatrix(X_va, label=y_va)
    del X_tr, y_tr; gc.collect()

    # Step 4: Train
    print('\n[4] Training...', flush=True)
    t0 = time.time()
    model = xgb.train(XGB_PARAMS, dtrain, num_boost_round=N_ROUNDS,
                      evals=[(dtrain, 'train'), (dval, 'val')],
                      early_stopping_rounds=EARLY_STOP, verbose_eval=100)
    best = model.best_iteration + 1 if model.best_iteration else N_ROUNDS
    va = roc_auc_score(y_va, model.predict(dval, iteration_range=(0, best)))
    print(f'  Best: {best}  Val AUC: {va:.5f}  [{time.time()-t0:.0f}s]', flush=True)
    del dtrain, dval, y_va; gc.collect()

    # Step 5: Save model
    model_path = MODELS_DIR / 'xgb_v4.model'
    model.save_model(str(model_path))
    print(f'  Model saved: {model_path}', flush=True)

    # Step 6: Predict test
    print('\n[5] Predicting test...', flush=True)
    t0 = time.time()
    test_preds = model.predict(xgb.DMatrix(X_test), iteration_range=(0, best))
    del X_test; gc.collect()

    import pandas as pd
    output_path = OUTPUT_DIR / 'submission.csv'
    pd.DataFrame({'id': test_ids, 'flag': test_preds}).to_csv(output_path, index=False)
    print(f'  Saved: {output_path}  [{time.time()-t0:.0f}s]', flush=True)

    total = time.time() - t_start
    print('\n' + '=' * 60)
    print(f'  DONE — total: {total:.0f}s')
    print(f'  Val AUC:   {va:.5f}')
    print(f'  Best:      {best} rounds')
    print(f'  Features:  {len(feature_cols)}')
    print('=' * 60)


if __name__ == '__main__':
    main()
