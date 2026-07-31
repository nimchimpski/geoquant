from __future__ import annotations

import pandas as pd

from geoquant.exit_rules import evaluate_support_break
from geoquant.indicators import compute_atr


def analyze_position(
    df: pd.DataFrame,
    support: float | pd.Series,
    *,
    support_confirm_bars: int = 2,
    support_buffer_atr: float = 0.5,
    atr_window: int = 14,
    mean_window: int = 20,
    trend_window: int = 50,
    extension_atr_mult: float = 2.0,
    volume_window: int = 20,
    min_volume_ratio: float = 1.25,
    book_role: str = 'tactical',
) -> dict:
    """Classify a single position into a small actionable stance.

    The helper is intentionally simple and notebook-friendly. It answers the
    common questions:

    - Is support broken?
    - Is the position stretched / overextended?
    - Is the trend still constructive?
    - Is there enough volume confirmation to care?

    Parameters
    ----------
    df
        Must contain Close, High, Low. Volume is optional.
    support
        Explicit support level to test against. Use a scalar for a fixed line
        or a Series if you have a time-varying support estimate.
    book_role
        Used only to bias the final stance between "trim" and "hold".
    """
    required = {'Close', 'High', 'Low'}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f'missing required columns: {sorted(missing)}')
    if len(df) < max(atr_window, mean_window, trend_window, volume_window):
        raise ValueError('insufficient data for the requested windows')

    work = df[['Close', 'High', 'Low']].copy()
    if 'Volume' in df.columns:
        work['Volume'] = df['Volume']

    work['ATR'] = compute_atr(work, atr_window)
    work['ma_mean'] = work['Close'].rolling(mean_window).mean()
    work['ma_trend'] = work['Close'].rolling(trend_window).mean()
    work['high_window'] = work['High'].rolling(mean_window).max()

    if 'Volume' in work.columns:
        work['volume_avg'] = work['Volume'].rolling(volume_window).mean()
        work['volume_ratio'] = work['Volume'] / work['volume_avg']
    else:
        work['volume_avg'] = pd.NA
        work['volume_ratio'] = pd.NA

    support_table = evaluate_support_break(
        work['Close'],
        support,
        support_confirm_bars=support_confirm_bars,
        support_buffer_atr=support_buffer_atr,
        atr=work['ATR'],
    )

    latest = work.iloc[-1]
    support_latest = support_table.iloc[-1]
    close = float(latest['Close'])
    atr = float(latest['ATR'])
    support_trigger = float(support_latest['trigger'])
    support_gap_pct = close / support_trigger - 1
    support_gap_atr = (close - support_trigger) / atr if pd.notna(atr) and atr != 0 else pd.NA
    stretch_atr = (close - float(latest['ma_mean'])) / atr if pd.notna(latest['ma_mean']) and atr != 0 else pd.NA
    near_high_pct = close / float(latest['high_window']) - 1 if pd.notna(latest['high_window']) else pd.NA

    if pd.notna(latest['ma_trend']) and close > float(latest['ma_trend']) and float(latest['ma_mean']) >= float(latest['ma_trend']):
        trend_state = 'up'
    elif pd.notna(latest['ma_trend']) and close < float(latest['ma_trend']) and float(latest['ma_mean']) <= float(latest['ma_trend']):
        trend_state = 'down'
    else:
        trend_state = 'flat'

    volume_ratio = latest.get('volume_ratio', pd.NA)
    volume_confirmed = pd.notna(volume_ratio) and float(volume_ratio) >= min_volume_ratio

    support_broken = bool(support_latest['confirmed_break'])
    support_warning = bool(support_latest['break_count'] > 0 and not support_broken)
    overextended = pd.notna(stretch_atr) and float(stretch_atr) >= extension_atr_mult

    if support_broken:
        stance = 'sell'
        reason = 'confirmed support break'
    elif support_warning:
        stance = 'watch'
        reason = 'support undercut but not confirmed'
    elif overextended:
        stance = 'trim' if book_role in {'tactical', 'legacy'} else 'hold'
        reason = 'stretched above recent mean'
    elif trend_state == 'up' and (volume_confirmed or pd.isna(volume_ratio)):
        stance = 'add' if book_role == 'tactical' else 'hold'
        reason = 'constructive trend'
    else:
        stance = 'hold'
        reason = 'no action signal'

    return {
        'stance': stance,
        'reason': reason,
        'support_broken': support_broken,
        'support_warning': support_warning,
        'support_confirm_bars': support_confirm_bars,
        'support_trigger': support_trigger,
        'support_gap_pct': support_gap_pct,
        'support_gap_atr': support_gap_atr,
        'overextended': overextended,
        'stretch_atr': stretch_atr,
        'near_high_pct': near_high_pct,
        'trend_state': trend_state,
        'volume_ratio': float(volume_ratio) if pd.notna(volume_ratio) else pd.NA,
        'volume_confirmed': volume_confirmed,
        'asof': work.index[-1],
        'close': close,
        'atr': atr,
        'support_table': support_table,
    }