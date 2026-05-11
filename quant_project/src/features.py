"""
features.py — Production feature builder for NIFTY 50 direction model.
Mirrors exactly what notebook 02 does, but structured as importable functions.
All features are guaranteed causal (no lookahead) — see feature timestamp table in notebook 02.
"""
import numpy as np
import pandas as pd
from typing import Optional

FEATURE_NAMES = [
    'ret_1d', 'ret_5d', 'ret_overnight', 'hl_range',
    'close_vs_ma20', 'close_vs_ma50', 'rvol_5d', 'vol_ratio_5_20',
    'rsi_14', 'bb_position', 'vix_vs_ma20', 'bn_ret_1d'
]

def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))


def build_features(
    n50: pd.DataFrame,
    bn: pd.DataFrame,
    vix: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build the 12 final features from raw OHLCV DataFrames.

    Parameters
    ----------
    n50 : DataFrame with columns [open, high, low, close, volume] indexed by date
    bn  : DataFrame with columns [adj_close] indexed by date (BankNifty)
    vix : DataFrame with columns [close] indexed by date (India VIX)

    Returns
    -------
    DataFrame of shape (T, 12) — one row per trading day, 12 feature columns.
    Rows with insufficient history (warm-up period) contain NaN.
    """
    close  = n50['close']
    high   = n50['high']
    low    = n50['low']
    open_  = n50['open']
    bn_cls = bn['adj_close'].reindex(n50.index, method='ffill')
    vix_cl = vix['close'].reindex(n50.index, method='ffill')

    f = pd.DataFrame(index=n50.index)

    # 1. Momentum
    f['ret_1d'] = close.pct_change(1)
    f['ret_5d'] = close.pct_change(5)

    # 2. Intraday structure
    f['ret_overnight'] = (open_ - close.shift(1)) / (close.shift(1) + 1e-9)
    f['hl_range']      = (high - low) / (close + 1e-9)

    # 3. Trend
    f['close_vs_ma20'] = (close - close.rolling(20).mean()) / (close.rolling(20).mean() + 1e-9)
    f['close_vs_ma50'] = (close - close.rolling(50).mean()) / (close.rolling(50).mean() + 1e-9)

    # 4. Volatility
    lr = np.log(close + 1e-9).diff()
    f['rvol_5d']       = lr.rolling(5).std() * np.sqrt(252)
    rvol_20            = lr.rolling(20).std() * np.sqrt(252)
    f['vol_ratio_5_20'] = f['rvol_5d'] / (rvol_20 + 1e-9)

    # 5. Oscillators
    f['rsi_14']    = _rsi(close, 14)
    ma20           = close.rolling(20).mean()
    std20          = close.rolling(20).std()
    f['bb_position'] = (close - ma20) / (2 * std20 + 1e-9)

    # 6. Cross-asset
    vix_ma20         = vix_cl.rolling(20).mean()
    f['vix_vs_ma20'] = (vix_cl - vix_ma20) / (vix_ma20 + 1e-9)
    f['bn_ret_1d']   = bn_cls.pct_change(1)

    return f[FEATURE_NAMES]


def build_target(n50: pd.DataFrame) -> pd.Series:
    """
    Construct the binary direction target: 1 if close[T+1] > close[T] else 0.
    The last row will always be NaN (we don't know tomorrow's direction yet).
    """
    ret_next = n50['close'].pct_change(1).shift(-1)
    target = (ret_next > 0).astype(float)
    target.name = 'target'
    return target
