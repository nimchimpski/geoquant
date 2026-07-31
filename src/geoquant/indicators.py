import numpy as np
import pandas as pd


def compute_atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """
    Wilder ATR using EWM (alpha = 1/window).
    Requires df to have High, Low, Close columns.
    Returns a Series indexed like df.
    """
    prev_close = df['Close'].shift(1)
    tr = pd.concat([
        df['High'] - df['Low'],
        (df['High'] - prev_close).abs(),
        (df['Low']  - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / window, adjust=False).mean()


def atr_ratchet_stop(
    close: pd.Series,
    atr: pd.Series,
    mult: float,
    initial_stop: float = None,
) -> pd.Series:
    """
    Ratcheting ATR stop — never decreases.

    At each bar: stop = max(previous_stop, close - mult * ATR)

    Parameters
    ----------
    close, atr : aligned Series (same index)
    mult       : ATR multiplier (e.g. 2.5)
    initial_stop : starting stop level. If None, derived from the first bar:
                   close.iloc[0] - mult * atr.iloc[0]

    Returns a Series of stop levels with the same index as close.
    """
    sp = (
        initial_stop
        if initial_stop is not None
        else float(close.iloc[0]) - mult * float(atr.iloc[0])
    )
    stops = []
    for c, a in zip(close, atr):
        sp = max(sp, float(c) - mult * float(a))
        stops.append(sp)
    return pd.Series(stops, index=close.index)


def compute_ols_channel(
    prices: pd.Series,
    window: int,
    std_mult: float = 2.0,
) -> pd.DataFrame:
    """
    Rolling OLS regression channel: fitted value ± std_mult * residual std.

    At each bar i, fits a least-squares line through the previous `window`
    closes (x = 0..window-1, y = prices) and records:

        mid   = fitted value at the last bar of the window (i.e. yhat[-1])
        upper = mid + std_mult * residual_std
        lower = mid - std_mult * residual_std

    Trading interpretation
    ----------------------
    close >= upper  →  trim signal (price stretched above fitted range)
    close <= lower  →  re-entry signal (price compressed below fitted range)

    Parameters
    ----------
    prices   : Close price Series (index = DatetimeIndex or similar)
    window   : rolling lookback in bars (e.g. 60 = ~3 months of daily data)
    std_mult : channel half-width in residual std deviations (default 2.0)

    Returns
    -------
    DataFrame with columns mid, upper, lower.
    First (window - 1) rows are NaN (insufficient history).
    """
    n = len(prices)
    x = np.arange(window, dtype=float)
    x_mean  = x.mean()
    x_denom = ((x - x_mean) ** 2).sum()

    mids   = np.full(n, np.nan)
    uppers = np.full(n, np.nan)
    lowers = np.full(n, np.nan)

    for i in range(window - 1, n):
        y = prices.iloc[i - window + 1: i + 1].values.astype(float)
        if np.any(np.isnan(y)):
            continue
        y_mean    = y.mean()
        slope     = np.dot(x - x_mean, y - y_mean) / x_denom
        intercept = y_mean - slope * x_mean
        yhat      = intercept + slope * x
        resid_std = float(np.std(y - yhat, ddof=2)) if window > 2 else 0.0
        mids[i]   = yhat[-1]
        uppers[i] = yhat[-1] + std_mult * resid_std
        lowers[i] = yhat[-1] - std_mult * resid_std

    return pd.DataFrame(
        {'mid': mids, 'upper': uppers, 'lower': lowers},
        index=prices.index,
    )


def compute_straight_channel(
    prices: pd.Series,
    std_mult: float = 2.0,
    band_mode: str = 'ser',
    fit_bars: int | None = None,
    fit_start_bar: int | None = None,
) -> pd.DataFrame:
    """
    Static straight-line OLS channel fitted once, then projected forward.

    Fits a single least-squares line, then projects it across every bar.
    The midline has constant slope — it is truly straight on a chart.

    Parameters
    ----------
    prices        : Close price Series (DatetimeIndex or similar)
    std_mult      : channel half-width multiplier — used only for band_mode='ser'
    band_mode     : 'ser'  → bands at ±std_mult × standard error of regression
                    'raff' → Raff Channel: bands touch the most extreme bar in the
                             fit window on each side. std_mult is ignored.
    fit_bars      : if set, restrict the OLS fit to bars before this index.
                    None (default) = use all bars up to the end.
    fit_start_bar : if set, restrict the OLS fit to bars from this index onwards.
                    Allows fitting only from a specific date where the channel
                    structure visually begins. None (default) = start from bar 0.
                    The fitted line is projected across all bars in both cases.

    Returns
    -------
    DataFrame with columns mid, upper, lower (same interface as
    compute_ols_channel) plus slope and r2 for chart annotation.
    """
    n = len(prices)
    y = prices.values.astype(float)
    x = np.arange(n, dtype=float)

    fit_n = fit_bars if fit_bars is not None else n
    fit_s = fit_start_bar if fit_start_bar is not None else 0
    mask = (~np.isnan(y)) & (x >= fit_s) & (x < fit_n)
    if mask.sum() < 3:
        empty = np.full(n, np.nan)
        return pd.DataFrame(
            {'mid': empty, 'upper': empty, 'lower': empty,
             'slope': empty, 'r2': empty},
            index=prices.index,
        )

    xm, ym     = x[mask].mean(), y[mask].mean()
    x_denom    = ((x[mask] - xm) ** 2).sum()
    slope      = float(np.dot(x[mask] - xm, y[mask] - ym) / x_denom)
    intercept  = ym - slope * xm
    yhat       = intercept + slope * x

    resid      = y[mask] - yhat[mask]
    ss_res     = float((resid ** 2).sum())
    ss_tot     = float(((y[mask] - ym) ** 2).sum())
    r2         = float(1 - ss_res / ss_tot) if ss_tot > 0 else float('nan')

    if band_mode == 'raff':
        half_upper = float(resid.max()) if len(resid) > 0 else 0.0
        half_lower = float(-resid.min()) if len(resid) > 0 else 0.0
    else:  # 'ser'
        ser        = float(np.std(resid, ddof=2)) if mask.sum() > 2 else 0.0
        half_upper = std_mult * ser
        half_lower = std_mult * ser

    mid    = yhat
    upper  = yhat + half_upper
    lower  = yhat - half_lower

    return pd.DataFrame(
        {
            'mid':   mid,
            'upper': upper,
            'lower': lower,
            'slope': np.full(n, slope),
            'r2':    np.full(n, r2),
        },
        index=prices.index,
    )


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """
    Wilder RSI using EWM (alpha = 1/window, adjust=False) — same smoothing as Wilder ATR.
    Returns a Series of RSI values in [0, 100], indexed like close.
    """
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, float('nan'))
    return 100 - (100 / (1 + rs))


def compute_trend_slope(close: pd.Series, window: int = 200) -> pd.Series:
    """
    Rolling OLS slope of log-price vs time index over `window` bars.

    A positive slope means the local log-price trend is upward.
    Use as a trend filter: gate entries to slope > 0 (or a small positive
    threshold to avoid flat markets near zero).

    Ported from fxshort_gates._rolling_ols_slope; made public here because
    it is equally valid for long-entry screening.

    Returns a Series indexed like close, NaN for the first (window-1) bars.
    """
    if window <= 1:
        raise ValueError("window must be > 1")
    log_close = np.log(close.clip(lower=1e-12))
    x = np.arange(window, dtype=float)
    x_mean = x.mean()
    denom = ((x - x_mean) ** 2).sum()

    def _slope(y: np.ndarray) -> float:
        if np.any(np.isnan(y)):
            return np.nan
        return np.dot(x - x_mean, y - y.mean()) / denom

    return (
        log_close
        .rolling(window, min_periods=window)
        .apply(_slope, raw=True)
        .rename(f"trend_slope_w{window}")
    )


def compute_hurst(prices: pd.Series, min_lag: int = 2, max_lag: int = 20) -> float:
    """
    Hurst exponent estimated from variance scaling across multiple lags.

    H < 0.45  →  mean-reverting
    H ≈ 0.50  →  random walk
    H > 0.55  →  trending

    Uses log-price differences: σ(τ) ~ τ^H, fit via OLS on log-log scale.

    Parameters
    ----------
    prices  : Close price Series
    min_lag : smallest lag in bars (default 2)
    max_lag : largest lag in bars (default 20)

    Returns
    -------
    float — estimated Hurst exponent
    """
    lp = np.log(prices.dropna().values.astype(float))
    lags = list(range(min_lag, min(max_lag + 1, len(lp) // 2)))
    if len(lags) < 2:
        return float('nan')
    tau = np.array([np.std(lp[l:] - lp[:-l]) for l in lags])
    H = float(np.polyfit(np.log(lags), np.log(tau), 1)[0])
    return H
