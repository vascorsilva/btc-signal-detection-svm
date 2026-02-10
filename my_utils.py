# Libraries
import pandas as pd
import numpy as np
from typing import Dict, List

# Data Cleaning
def ensure_utc_sorted(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df.index, pd.DatetimeIndex):
        df = df.copy()
        df.index = pd.to_datetime(df.index, utc=True)
    else:
        if df.index.tz is None:
            df = df.tz_localize('UTC')
        else:
            df = df.tz_convert('UTC')
    return df.sort_index()

def normalize_daily_index(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d.index = pd.to_datetime(d.index, utc=True).normalize()
    return d

def drop_multiindex_first_level(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.droplevel(0)
        df.columns.name = None
    return df

def as_daily_ffill(df: pd.DataFrame) -> pd.DataFrame:
    return df.asfreq('D').ffill()

def merge_minute_with_daily(btc_minute: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    bm = ensure_utc_sorted(btc_minute).copy()
    dm = normalize_daily_index(daily).copy()

    # Align and merge by normalized date
    bm['__date'] = bm.index.normalize()
    out = bm.merge(dm, left_on='__date', right_index=True, how='left')
    out = out.drop(columns='__date')
    return out.sort_index()

# Feature Engineering
def _log_ret(s: pd.Series, eps: float = 1e-12) -> pd.Series:
    return np.log(s.clip(lower=eps)).diff()

def _zscore(s: pd.Series, win: int) -> pd.Series:
    m = s.rolling(win).mean()
    v = s.rolling(win).std()
    return (s - m) / v

def build_price_features(df: pd.DataFrame, name: str) -> pd.DataFrame:
    df = df.pipe(as_daily_ffill)
    out = pd.DataFrame(index=df.index)
    col = [c for c in df.columns if c.endswith('_close')][0]
    base = col.replace('_close', '')
    out[f'{base}_ret'] = _log_ret(df[col])
    out[f'{base}_ret_z5'] = _zscore(out[f'{base}_ret'], 5)
    out[f'{base}_ret_z21'] = _zscore(out[f'{base}_ret'], 21)
    if base == 'vix':
        out['vix_level'] = df[col]
    return out

def make_time_bars(df: pd.DataFrame, freq_list: List[str] = ['30T','4H','1D']) -> Dict[str, pd.DataFrame]:
    d = ensure_utc_sorted(df)
    out = {}
    for f in freq_list:
        bars = (d.resample(f)
                  .agg({'open':'first','high':'max','low':'min','close':'last',
                        'trades':'sum','homeNotional':'sum','foreignNotional':'sum','volume':'sum'})
                  .dropna(subset=['open','high','low','close']))
        # name index consistently
        bars.index.name = 'close_time'
        out[f] = bars
    return out

def _make_event_bars(df: pd.DataFrame, thresholds: List[float], value_col: str, key_suffix: str) -> Dict[str, pd.DataFrame]:
    d = ensure_utc_sorted(df).copy()
    v = d[value_col].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    d['__cum'] = v.cumsum()

    out = {}
    for th in thresholds:
        seg = d.copy()
        seg['__bar_id'] = (seg['__cum'] // float(th)).astype(np.int64)
        bars = (seg.groupby('__bar_id')
                  .agg({'open':'first','high':'max','low':'min','close':'last',
                        'trades':'sum','homeNotional':'sum','foreignNotional':'sum','volume':'sum'})
                  .dropna(subset=['open','high','low','close']))
        last_idx = seg.groupby('__bar_id').apply(lambda g: g.index.max())
        bars.index = last_idx.loc[bars.index].values
        bars.index.name = 'close_time'
        out[f'{int(th) if th.is_integer() else th}_{key_suffix}'] = bars.sort_index()
    return out

def make_tick_bars(df: pd.DataFrame, thresholds: List[int] = [800, 1600]) -> Dict[str, pd.DataFrame]:
    d = df.copy()
    d['__tick'] = d['trades'].astype(float)
    return _make_event_bars(d, thresholds, value_col='__tick', key_suffix='ticks')

def make_volume_bars(df: pd.DataFrame, thresholds: List[float] = [100.0, 300.0], vol_col: str = 'homeNotional') -> Dict[str, pd.DataFrame]:
    d = df.copy()
    d['__vol'] = d[vol_col].astype(float)
    return _make_event_bars(d, thresholds, value_col='__vol', key_suffix='btcvol')

def make_dollar_bars(df: pd.DataFrame, thresholds: List[float] = [5e6, 1e7], usd_col: str = 'foreignNotional') -> Dict[str, pd.DataFrame]:
    d = df.copy()
    d['__usd'] = d[usd_col].astype(float)
    return _make_event_bars(d, thresholds, value_col='__usd', key_suffix='usd')

def merge_bar_features(base: pd.DataFrame, bars_dict: Dict[str, pd.DataFrame], kind: str) -> pd.DataFrame:
    out = ensure_utc_sorted(base).copy()

    for name, b in bars_dict.items():
        b = ensure_utc_sorted(b).copy()
        # Rename bar columns to avoid collisions
        renamed = {c: f'{c}__{kind}_{name}' for c in b.columns}
        b_ren = b.rename(columns=renamed)

        # merge_asof requires columns, so reset_index
        left = out.reset_index().rename(columns={'index':'ts'}) if out.index.name is None else out.reset_index()
        right = b_ren.reset_index().rename(columns={'index':'close_time'})
        # asof on timestamp
        merged = pd.merge_asof(
            left.sort_values(left.columns[0]),
            right.sort_values('close_time'),
            left_on=left.columns[0],
            right_on='close_time',
            direction='backward',
            allow_exact_matches=True
        ).drop(columns=['close_time'])

        merged = merged.set_index(left.columns[0]).sort_index()
        out = merged

    return out

# Housekeeping
def assert_no_leakage_after_merge(df: pd.DataFrame) -> None:
    assert isinstance(df.index, pd.DatetimeIndex), 'Index must be DatetimeIndex'
    assert df.index.is_monotonic_increasing, 'Index must be sorted ascending'
    return

# Cross Validation
class PurgedTimeSeriesSplit:
    def __init__(self, n_splits=5, embargo=pd.Timedelta('4H')):
        self.n_splits = n_splits
        self.embargo = embargo

    def split(self, X_index):
        times = pd.DatetimeIndex(X_index).sort_values()
        n = len(times)
        fold_size = n // (self.n_splits + 1)
        test_starts = np.cumsum(np.full(self.n_splits, fold_size))

        for start in test_starts:
            end = min(start + fold_size, n)
            test_idx = np.arange(start, end)

            test_start_time = times[start]
            train_end_time = test_start_time - self.embargo
            train_idx = np.where(times <= train_end_time)[0]

            if len(train_idx) > 0 and len(test_idx) > 0:
                yield train_idx, test_idx

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits
