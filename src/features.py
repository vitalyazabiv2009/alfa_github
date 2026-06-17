"""Feature engineering from raw sequential data: basic aggs + creative + enhanced + ratios."""
import polars as pl
import numpy as np
from pathlib import Path

ID_COL = 'id'
RN_COL = 'rn'
TARGET_COL = 'flag'

CATEGORICAL_COLS = ['enc_loans_account_holder_type', 'enc_loans_credit_status',
                    'enc_loans_credit_type', 'enc_loans_account_cur']
PAYMENT_COLS = [f'enc_paym_{i}' for i in range(25)]
OVERDUE_COLS = ['pre_loans5', 'pre_loans530', 'pre_loans3060', 'pre_loans6090', 'pre_loans90']
MONETARY_BASES = ['pre_loans_credit_limit', 'pre_loans_outstanding', 'pre_loans_next_pay_summ',
                  'pre_loans_total_overdue', 'pre_loans_max_overdue_sum', 'pre_loans_credit_cost_rate',
                  'pre_util', 'pre_over2limit', 'pre_maxover2limit']
TIMING_COLS = ['pre_since_opened', 'pre_since_confirmed', 'pre_pterm', 'pre_fterm',
               'pre_till_pclose', 'pre_till_fclose']

ALL_FEATURE_COLS = list(dict.fromkeys(
    TIMING_COLS + MONETARY_BASES + OVERDUE_COLS +
    [f'is_zero_{c}' for c in ['loans5', 'loans530', 'loans3060', 'loans6090', 'loans90']] +
    [f'is_zero_{c}' for c in ['util', 'over2limit', 'maxover2limit']] +
    PAYMENT_COLS + CATEGORICAL_COLS + ['pclose_flag', 'fclose_flag']
))


def build_basic_aggs():
    aggs = [pl.len().cast(pl.UInt16).alias('n_observations')]
    for col in ALL_FEATURE_COLS:
        aggs += [pl.col(col).last().cast(pl.Float32).alias(f'{col}_last'),
                 pl.col(col).mean().cast(pl.Float32).alias(f'{col}_mean'),
                 pl.col(col).std().cast(pl.Float32).fill_null(0.0).alias(f'{col}_std'),
                 pl.col(col).min().cast(pl.Float32).alias(f'{col}_min'),
                 pl.col(col).max().cast(pl.Float32).alias(f'{col}_max'),
                 pl.col(col).first().cast(pl.Float32).alias(f'{col}_first')]
        n, sx, sr = pl.len().cast(pl.Float64), pl.col(col).cast(pl.Float64).sum(), pl.col(RN_COL).cast(pl.Float64).sum()
        sxr = (pl.col(col).cast(pl.Float64) * pl.col(RN_COL).cast(pl.Float64)).sum()
        sr2 = (pl.col(RN_COL).cast(pl.Float64) ** 2).sum()
        aggs.append(((n * sxr - sx * sr) / (n * sr2 - sr ** 2)).fill_nan(0.0).fill_null(0.0).cast(pl.Float32).alias(f'{col}_trend'))
    for col in ALL_FEATURE_COLS:
        if col in CATEGORICAL_COLS:
            aggs.append(pl.col(col).n_unique().cast(pl.UInt8).alias(f'{col}_n_unique'))
        elif col in TIMING_COLS:
            aggs.append((pl.col(col).last() - pl.col(col).first()).cast(pl.Float32).alias(f'{col}_delta'))
        elif col in OVERDUE_COLS:
            aggs.append((pl.col(col) > 0).sum().cast(pl.UInt16).alias(f'{col}_n_positive'))
    return aggs


def creative_aggs():
    a = []
    for c in MONETARY_BASES + OVERDUE_COLS:
        a.append(pl.corr(pl.col(c).shift(1), pl.col(c)).cast(pl.Float32).fill_null(0.0).alias(f'{c}_autocorr'))
    for c in MONETARY_BASES + OVERDUE_COLS:
        a.append(pl.col(c).tail(3).mean().cast(pl.Float32).alias(f'{c}_recent3_mean'))
    for c in MONETARY_BASES:
        a.append(pl.col(c).tail(3).std().cast(pl.Float32).fill_null(0.0).alias(f'{c}_recent3_std'))
    for c in MONETARY_BASES:
        a.append((pl.col(c).cast(pl.Float64) * pl.col(RN_COL).cast(pl.Float64)).sum()
                 / pl.col(RN_COL).cast(pl.Float64).sum().cast(pl.Float32).alias(f'{c}_wavg'))
    for c in MONETARY_BASES:
        a.append((pl.col(c).tail(3).std() / pl.col(c).tail(3).mean().clip(lower_bound=1e-8))
                 .cast(pl.Float32).fill_null(0.0).alias(f'{c}_recent_cv'))
    a.append(pl.max_horizontal([(pl.col(c) > 0).cast(pl.Int8) * (i + 1) for i, c in enumerate(OVERDUE_COLS)]
                                ).max().cast(pl.UInt8).alias('worst_overdue_bucket'))
    a.append(pl.max_horizontal([pl.col(c) > 0 for c in OVERDUE_COLS]).sum().cast(pl.UInt16).alias('n_overdue_events'))
    a.append(pl.max_horizontal([pl.col(c) > 0 for c in OVERDUE_COLS]).mean().cast(pl.Float32).alias('overdue_obs_frac'))
    for c in OVERDUE_COLS:
        a.append(((pl.col(c).shift(1) > 0) & (pl.col(c) == 0)).sum().cast(pl.UInt16).alias(f'{c}_recoveries'))
        a.append(((pl.col(c).shift(1) == 0) & (pl.col(c) > 0)).sum().cast(pl.UInt16).alias(f'{c}_new_overdues'))
    return a


def enhanced_features(df):
    cols = set(df.columns)
    paym_mean_cols = sorted([c for c in cols if c.startswith('enc_paym_') and c.endswith('_mean')])
    paym_std_cols = sorted([c for c in cols if c.startswith('enc_paym_') and c.endswith('_std')])
    if paym_mean_cols:
        m = df.select(paym_mean_cols).to_numpy()
        p = np.maximum(m, 1e-10); p /= p.sum(axis=1, keepdims=True)
        df = df.with_columns(pl.Series('paym_entropy', (-np.sum(p * np.log2(p), axis=1)).astype(np.float32)),
                             pl.Series('paym_mode', np.argmax(m, axis=1).astype(np.uint8)),
                             pl.Series('paym_mode_freq', np.max(m, axis=1).astype(np.float32)))
    if paym_std_cols:
        df = df.with_columns(pl.Series('paym_avg_std', df.select(paym_std_cols).to_numpy().mean(axis=1).astype(np.float32)))
    w = [1, 2, 3, 4, 5]
    dm, dt, dw = np.zeros(df.shape[0]), np.zeros(df.shape[0]), np.zeros(df.shape[0])
    for name, wt in zip(OVERDUE_COLS, w):
        if f'{name}_mean' in cols: dm += wt * df[f'{name}_mean'].to_numpy()
        if f'{name}_trend' in cols: dt += wt * df[f'{name}_trend'].to_numpy()
        if f'{name}_max' in cols: dw = np.maximum(dw, wt * (df[f'{name}_max'].to_numpy() > 0))
    df = df.with_columns(pl.Series('delinq_score', dm.astype(np.float32)),
                         pl.Series('delinq_trend', dt.astype(np.float32)),
                         pl.Series('delinq_worst_level', dw.astype(np.uint8)))
    zc = [c for c in cols if c.startswith('is_zero_') and c.endswith('_mean')]
    if zc: df = df.with_columns(pl.Series('zero_health', df.select(zc).to_numpy().mean(axis=1).astype(np.float32)))
    for base in MONETARY_BASES:
        if f'{base}_mean' in cols and f'{base}_std' in cols:
            mn, sd = np.abs(df[f'{base}_mean'].to_numpy()), df[f'{base}_std'].to_numpy()
            df = df.with_columns(pl.Series(f'{base}_cv', np.where(mn > 1e-8, sd / mn, 0.0).astype(np.float32)))
        if all(c in cols for c in [f'{base}_last', f'{base}_mean', f'{base}_std']):
            sd = df[f'{base}_std'].to_numpy()
            df = df.with_columns(pl.Series(f'{base}_dev', np.where(sd > 1e-8, (df[f'{base}_last'].to_numpy() - df[f'{base}_mean'].to_numpy()) / sd, 0.0).astype(np.float32)))
        if f'{base}_trend' in cols and f'{base}_mean' in cols:
            mn, tr = np.abs(df[f'{base}_mean'].to_numpy()), df[f'{base}_trend'].to_numpy()
            df = df.with_columns(pl.Series(f'{base}_rel_trend', np.where(mn > 1e-8, tr / mn, 0.0).astype(np.float32)))
        if f'{base}_trend' in cols and f'{base}_std' in cols:
            sd, tr = df[f'{base}_std'].to_numpy(), df[f'{base}_trend'].to_numpy()
            df = df.with_columns(pl.Series(f'{base}_trend_sig', np.where(sd > 1e-8, tr / sd, 0.0).astype(np.float32)))
    if 'pre_till_pclose_last' in cols and 'pre_pterm_last' in cols:
        df = df.with_columns((pl.col('pre_till_pclose_last') / pl.col('pre_pterm_last').clip(lower_bound=1)).cast(pl.Float32).alias('lifecycle_pos'))
    if 'n_observations' in cols and 'pre_since_opened_delta' in cols:
        df = df.with_columns((pl.col('n_observations').cast(pl.Float32) / pl.col('pre_since_opened_delta').clip(lower_bound=1).cast(pl.Float32)).cast(pl.Float32).alias('obs_frequency'))
    return df


def ratio_features(df):
    cols = set(df.columns)
    pairs = [('pre_loans_total_overdue', 'pre_loans_outstanding', 'overdue_to_outstanding'),
             ('pre_loans_total_overdue', 'pre_loans_credit_limit', 'overdue_to_limit'),
             ('pre_loans_next_pay_summ', 'pre_loans_credit_limit', 'payment_to_limit'),
             ('pre_loans_next_pay_summ', 'pre_loans_outstanding', 'payment_to_outstanding'),
             ('pre_loans_credit_cost_rate', 'pre_loans_outstanding', 'cost_to_outstanding'),
             ('pre_loans_credit_cost_rate', 'pre_loans_credit_limit', 'cost_to_limit'),
             ('pre_over2limit', 'pre_util', 'overlimit_intensity')]
    for num, den, alias in pairs:
        for sf in ['mean', 'last']:
            nc, dc = f'{num}_{sf}', f'{den}_{sf}'
            if nc in cols and dc in cols:
                df = df.with_columns((pl.col(nc) / pl.col(dc).clip(lower_bound=1e-8)).cast(pl.Float32).alias(f'{alias}_{sf}'))
    for base in MONETARY_BASES + OVERDUE_COLS:
        mn, mx, mc = f'{base}_min', f'{base}_max', f'{base}_mean'
        if mn in cols and mx in cols:
            r = (pl.col(mx) - pl.col(mn)).cast(pl.Float32)
            df = df.with_columns(r.alias(f'{base}_range'))
            if mc in cols:
                df = df.with_columns((r / pl.col(mc).clip(lower_bound=1e-8)).cast(pl.Float32).alias(f'{base}_rel_range'))
    for base in ['pre_loans_credit_limit', 'pre_loans_outstanding']:
        if 'n_observations' in cols and f'{base}_last' in cols:
            df = df.with_columns((pl.col('n_observations').cast(pl.Float32) * pl.col(f'{base}_last')).cast(pl.Float32).alias(f'total_{base}_last'))
    return df


def engineer_features(input_path, is_train=True):
    """Full feature engineering: basic aggs + creative + enhanced + ratios."""
    lazy = pl.scan_parquet(input_path).sort(ID_COL, RN_COL)
    result = lazy.group_by(ID_COL).agg(build_basic_aggs() + creative_aggs()).collect(engine='streaming')
    result = enhanced_features(result)
    result = ratio_features(result)
    if is_train:
        target_path = Path(input_path).parent / 'train_target.csv'
        result = result.join(pl.read_csv(target_path).select('id', 'flag'), on='id', how='inner')
    return result


def compute_v4_features(input_path):
    """Additional time-series features: p25, p75, IQR, MAD, trend_r2, mean_abs_change."""
    lazy = pl.scan_parquet(input_path).sort(ID_COL, RN_COL)
    v4_targets = MONETARY_BASES + OVERDUE_COLS  # 14 raw cols
    aggs = []
    for c in v4_targets:
        aggs.extend([
            pl.col(c).quantile(0.25).cast(pl.Float32).alias(f'{c}_p25'),
            pl.col(c).quantile(0.75).cast(pl.Float32).alias(f'{c}_p75'),
            (pl.col(c).quantile(0.75) - pl.col(c).quantile(0.25)).cast(pl.Float32).alias(f'{c}_iqr'),
            (pl.col(c) - pl.col(c).median()).abs().mean().cast(pl.Float32).alias(f'{c}_mad'),
            pl.corr(pl.col(c), pl.col(RN_COL)).pow(2).fill_nan(0.0).cast(pl.Float32).alias(f'{c}_trend_r2'),
            pl.col(c).diff().abs().mean().cast(pl.Float32).alias(f'{c}_mean_abs_change'),
        ])
    return lazy.group_by(ID_COL).agg(aggs).collect(engine='streaming')
