from __future__ import annotations

import pandas as pd


def evaluate_support_break(
    close: pd.Series,
    support: float | pd.Series,
    *,
    support_confirm_bars: int = 2,
    support_buffer_atr: float = 0.0,
    atr: pd.Series | None = None,
) -> pd.DataFrame:
    """Return support-break diagnostics with explicit functional inputs.

    A break is confirmed after ``support_confirm_bars`` consecutive closes at or
    below the trigger level. Trigger is ``support`` minus
    ``support_buffer_atr * atr`` when ATR is supplied, otherwise the raw
    support level.

    The returned table is index-aligned to ``close`` and includes:
    close, support, trigger, below_trigger, break_count, confirmed_break.
    """
    if support_confirm_bars < 1:
        raise ValueError("support_confirm_bars must be >= 1")

    support_s = (
        support.reindex(close.index)
        if isinstance(support, pd.Series)
        else pd.Series(float(support), index=close.index)
    )

    trigger = support_s.copy()
    if atr is not None:
        trigger = support_s - float(support_buffer_atr) * atr.reindex(close.index)

    below = close <= trigger
    break_count: list[int] = []
    confirmed: list[bool] = []
    streak = 0

    for is_below in below.fillna(False):
        streak = streak + 1 if bool(is_below) else 0
        break_count.append(streak)
        confirmed.append(streak >= support_confirm_bars)

    return pd.DataFrame(
        {
            "close": close,
            "support": support_s,
            "trigger": trigger,
            "below_trigger": below,
            "break_count": break_count,
            "confirmed_break": confirmed,
        },
        index=close.index,
    )


def resolve_support_break_params(
    *,
    support_confirm_bars: int | None = None,
    support_buffer_atr: float | None = None,
    # Backward-compatible aliases used in channel backtest inputs.
    breakdown_confirm: int | None = None,
    ch_break_buffer: float | None = None,
) -> tuple[int, float]:
    """Resolve canonical support-break params from canonical or alias names.

    Canonical names:
      - support_confirm_bars
      - support_buffer_atr

    Aliases accepted for compatibility with existing channel configs:
      - breakdown_confirm
      - ch_break_buffer
    """
    resolved_bars = (
        int(support_confirm_bars)
        if support_confirm_bars is not None
        else int(breakdown_confirm) if breakdown_confirm is not None else 1
    )
    resolved_buffer = (
        float(support_buffer_atr)
        if support_buffer_atr is not None
        else float(ch_break_buffer) if ch_break_buffer is not None else 0.5
    )
    return resolved_bars, resolved_buffer
