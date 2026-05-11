"""
backtest.py — Vectorised backtest utilities for the strategy.
"""
import numpy as np
import pandas as pd
from typing import Dict


def run_backtest(
    predictions: pd.Series,
    returns: pd.Series,
    transaction_cost: float = 0.0005,
) -> pd.DataFrame:
    """
    Simulate a simple long/cash strategy.

    Parameters
    ----------
    predictions : Series[int] — 1=Long, 0=Cash at end of day T
    returns     : Series[float] — daily close-to-close return at day T+1
    transaction_cost : float — one-way cost as fraction (applied on signal change)

    Returns
    -------
    DataFrame with columns: signal, ret_gross, tc, ret_net, bench_ret, cum_strat, cum_bench
    """
    aligned = pd.DataFrame({
        'signal': predictions,
        'bench_ret': returns,
    }).dropna()

    # Strategy return: earn return[T+1] if signal[T]=1
    aligned['position'] = aligned['signal'].shift(1)  # enter next day
    aligned['ret_gross'] = aligned['bench_ret'] * aligned['position']

    # Transaction cost on signal change
    aligned['tc'] = aligned['signal'].diff().abs().fillna(0) * transaction_cost
    aligned['ret_net'] = aligned['ret_gross'] - aligned['tc']

    # Cumulative
    aligned['cum_strat'] = (1 + aligned['ret_net']).cumprod()
    aligned['cum_bench'] = (1 + aligned['bench_ret']).cumprod()

    return aligned.dropna()


def performance_metrics(bt: pd.DataFrame) -> Dict:
    """Compute annualised performance metrics from backtest DataFrame."""
    ret = bt['ret_net'].dropna()
    bench = bt['bench_ret'].dropna()

    def sharpe(r, rf=0):
        return (r.mean() - rf) / (r.std() + 1e-9) * np.sqrt(252)

    def max_drawdown(r):
        cum = (1 + r).cumprod()
        return ((cum - cum.cummax()) / cum.cummax()).min()

    def calmar(r):
        ann = (1 + r).prod() ** (252/len(r)) - 1
        return ann / (abs(max_drawdown(r)) + 1e-9)

    return {
        'strategy': {
            'total_return': float((1 + ret).prod() - 1),
            'ann_return':   float((1 + ret).prod() ** (252/len(ret)) - 1),
            'ann_vol':      float(ret.std() * np.sqrt(252)),
            'sharpe':       float(sharpe(ret)),
            'max_dd':       float(max_drawdown(ret)),
            'calmar':       float(calmar(ret)),
            'hit_rate':     float((ret > 0).mean()),
        },
        'benchmark': {
            'total_return': float((1 + bench).prod() - 1),
            'ann_return':   float((1 + bench).prod() ** (252/len(bench)) - 1),
            'ann_vol':      float(bench.std() * np.sqrt(252)),
            'sharpe':       float(sharpe(bench)),
            'max_dd':       float(max_drawdown(bench)),
            'hit_rate':     float((bench > 0).mean()),
        }
    }
