"""
backtest_engine.py — Fully parametric simulation functions for tactical backtests.

All public functions take every input as an explicit argument — no notebook globals,
no module-level state. The notebook passes its params at the call site, keeping
simulation logic and notebook wiring cleanly separated.

Public API
----------
simulate_atr_stop       : ATR ratchet stop, no trims. Returns (pnl, pct, trade_log).
simulate_channel        : OLS channel mean-reversion state machine. Returns (pnl, pct, trade_log).
backtest_trade          : Run ATR-only scenarios for one trade dict. Returns results dict.
backtest_channel_trade  : Run simulate_channel scenarios for one channel/MR trade dict.
event_label             : Human-readable label for a (action, reason) trade-log event.
EVENT_LABELS            : Mapping dict used by event_label.
parse_flex_csv          : Parse an IBKR Flex Query CSV into a normalised executions DataFrame.
pair_trades             : FIFO BUY→SELL pairing of executions into completed round-trips.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from geoquant import data_io, indicators
from geoquant.exit_rules import evaluate_support_break, resolve_support_break_params


# ── EVENT LABEL MAP ───────────────────────────────────────────────────────────

EVENT_LABELS: dict[tuple[str, str], str] = {
    ('entry',                  'channel_lower'):        'ENTRY (channel lower)',
    ('stop_exit',              'atr_stop_exit'):        'ATR STOP EXIT',
    ('stop_exit',              'ch_break_stop'):        'CH BREAK STOP',
    ('trim',                   'channel_upper'):        'CHANNEL TRIM',
    ('re_entry',               'channel_lower'):        'CHANNEL RE-ENTRY',
    ('channel_breakdown_stop', 'channel_breakdown'):    'CHANNEL BREAKDOWN STOP',
    ('channel_atr_stop',       'atr_stop_in_channel'):  'ATR STOP (in channel)',
    ('final_exit',             'final_exit'):           'HELD to exit date',
}


def event_label(action: str, reason: str) -> str:
    """Human-readable label for a trade-log (action, reason) pair."""
    return EVENT_LABELS.get((action, reason), f'{action} / {reason}')


# ── BUILDING BLOCKS ───────────────────────────────────────────────────────────

def confirmed_support_break(
    close: pd.Series,
    support: float | pd.Series,
    confirm_bars: int = 2,
    buffer_atr: float = 0.0,
    atr: pd.Series | None = None,
) -> pd.DataFrame:
    """Return a simple confirmed support-break state table.

    A break is confirmed after `confirm_bars` consecutive closes at or below the
    trigger level. The trigger is either a fixed support level or, if `atr` is
    provided, support minus `buffer_atr` × ATR.
    """
    # Backward-compatible wrapper around canonical functional rule API.
    return evaluate_support_break(
        close,
        support,
        support_confirm_bars=confirm_bars,
        support_buffer_atr=buffer_atr,
        atr=atr,
    )

def simulate_atr_stop(
    df: pd.DataFrame,
    entry_px: float,
    n_shares: int,
    atr_stop_mult: float,
    cost_per_trade: float,
    extra_slip_bps: float = 0.0,
    stop_curve_override: pd.Series | None = None,
) -> tuple[float, float, pd.DataFrame]:
    """
    ATR ratchet stop simulation — enters at bar 0, no trims.

    Parameters
    ----------
    df                  : OHLCV + ATR DataFrame (trade window only, no warmup)
    entry_px            : entry fill price
    n_shares            : shares at entry
    atr_stop_mult       : ATR multiplier (e.g. 2.5)
    cost_per_trade      : fractional one-way cost (fee + slippage)
    extra_slip_bps      : additional slippage in basis points for scenario variants
    stop_curve_override : optional pre-computed stop level series indexed like df;
                          if provided, replaces the internal ATR ratchet stop.
                          Use e.g. ch_lower - k*ATR for a channel-band stop.

    Returns
    -------
    (pnl, pct_return, trade_log)
    """
    shares     = float(n_shares)
    cash       = 0.0
    trades     = []
    extra_cost = extra_slip_bps / 10_000

    stop_reason = 'ch_break_stop' if stop_curve_override is not None else 'atr_stop_exit'

    if stop_curve_override is not None:
        stop_curve = stop_curve_override.reindex(df.index)
    else:
        initial_stop = entry_px - atr_stop_mult * float(df['ATR'].iloc[0])
        stop_curve   = indicators.atr_ratchet_stop(
            df['Close'], df['ATR'], atr_stop_mult, initial_stop
        )

    for date in df.index:
        close_px   = float(df.loc[date, 'Close'])
        stop_price = float(stop_curve[date])

        if close_px <= stop_price and shares > 0:
            proceeds  = shares * close_px * (1 - cost_per_trade - extra_cost)
            pnl_value = proceeds - shares * entry_px
            cash     += proceeds
            trades.append({
                'date': date, 'action': 'stop_exit', 'shares': int(shares),
                'price': close_px, 'stop': stop_price, 'reason': stop_reason,
                'pnl': pnl_value, 'pnl_pct': pnl_value / (shares * entry_px),
            })
            shares = 0
            break

    if shares > 0:
        exit_px   = float(df['Close'].iloc[-1])
        proceeds  = shares * exit_px * (1 - cost_per_trade - extra_cost)
        pnl_value = proceeds - shares * entry_px
        cash     += proceeds
        trades.append({
            'date': df.index[-1], 'action': 'final_exit', 'shares': int(shares),
            'price': exit_px, 'stop': np.nan, 'reason': 'final_exit',
            'pnl': pnl_value, 'pnl_pct': pnl_value / (shares * entry_px),
        })

    tlog       = pd.DataFrame(trades)
    total_cost = n_shares * entry_px
    pnl        = cash - total_cost
    return pnl, pnl / total_cost, tlog


def simulate_channel(
    df: pd.DataFrame,
    entry_shares: int,
    atr_stop_mult: float,
    cost_per_trade: float,
    trim_fraction: float = 0.75,
    breakdown_confirm: int = 2,
    trim_trigger_frac: float = 0.20,
    reentry_trigger_frac: float = 0.20,
    use_atr_stop: bool = True,
    entry_band_pct: float = 0.0,
    trim_band_pct: float = 0.0,
    stop_curve_override: 'pd.Series | None' = None,
) -> tuple[float, float, pd.DataFrame]:
    """
    OLS channel mean-reversion state machine. Starts flat, enters at lower band.

    State machine
    -------------
    FLAT    : wait for close <= ch_lower + reentry_frac * width  →  BUY → LONG
    LONG    : close >= ch_upper - trim_frac * width              →  TRIM → TRIMMED
              close <= ch_lower (× breakdown_confirm bars)       →  BREAKDOWN STOP
              ATR ratchet stop breached                          →  ATR STOP
    TRIMMED : close <= ch_lower + reentry_frac * width           →  RE-ENTRY → LONG
              ATR stop breached                                  →  ATR STOP

    Parameters
    ----------
    df                   : OHLCV + ATR + ch_upper + ch_lower DataFrame (trade window)
    entry_shares         : max shares to hold
    atr_stop_mult        : ATR multiplier for backstop
    cost_per_trade       : fractional one-way cost
    trim_fraction        : fraction of shares to sell at trim trigger
    breakdown_confirm    : consecutive closes below lower band before breakdown exit
    trim_trigger_frac    : trim fires at ch_upper - frac * channel_width
    reentry_trigger_frac : entry and re-entry fire at ch_lower + frac * channel_width
    use_atr_stop         : whether to apply ATR backstop inside channel
    entry_band_pct       : if > 0, entry/re-entry fire at ch_lower * (1 + pct)  (overrides frac)
    trim_band_pct        : if > 0, trim fires at ch_upper * (1 - pct)            (overrides frac)
    stop_curve_override  : external stop price Series; replaces breakdown stop and ATR stop

    Returns
    -------
    (pnl, pct_return, trade_log)
    """
    _COLS = ['date', 'action', 'shares', 'price', 'stop', 'reason', 'pnl', 'pnl_pct']

    shares          = 0.0
    cash            = 0.0
    trades          = []
    act_entry_price = None
    total_cost      = 0.0
    trim_active     = False
    breakdown_count = 0
    atr_stop_price  = -np.inf

    for date, row in df.iterrows():
        close_px = float(row['Close'])
        upper    = row['ch_upper']
        lower    = row['ch_lower']
        atr      = float(row['ATR'])

        if pd.isna(upper) or pd.isna(lower):
            continue

        channel_width   = upper - lower
        if entry_band_pct > 0:
            entry_trigger   = lower * (1 + entry_band_pct)
            reentry_trigger = lower * (1 + entry_band_pct)
        else:
            entry_trigger   = lower + reentry_trigger_frac * channel_width
            reentry_trigger = lower + reentry_trigger_frac * channel_width
        if trim_band_pct > 0:
            trim_trigger = upper * (1 - trim_band_pct)
        else:
            trim_trigger = upper - trim_trigger_frac * channel_width

        # ── FLAT: wait for price to touch lower band ──────────────────────────
        if shares == 0 and not trim_active:
            if close_px <= entry_trigger:
                act_entry_price = close_px
                total_cost      = entry_shares * act_entry_price
                shares          = float(entry_shares)
                if use_atr_stop:
                    atr_stop_price = close_px - atr_stop_mult * atr
                trades.append({
                    'date': date, 'action': 'entry', 'shares': int(shares),
                    'price': close_px, 'stop': np.nan,
                    'reason': 'channel_lower', 'pnl': np.nan, 'pnl_pct': np.nan,
                })
            continue

        # ── IN TRADE: ratchet ATR stop ────────────────────────────────────────
        if use_atr_stop:
            atr_stop_price = max(atr_stop_price, close_px - atr_stop_mult * atr)

        # 1. HARD STOP (external stop curve or ATR ratchet — highest priority)
        if stop_curve_override is not None:
            _ext_stop = float(stop_curve_override[date])
            if close_px <= _ext_stop and shares > 0:
                proceeds = shares * close_px * (1 - cost_per_trade)
                cash    += proceeds
                pnl_v    = proceeds - shares * act_entry_price
                trades.append({
                    'date': date, 'action': 'stop_exit', 'shares': int(shares),
                    'price': close_px, 'stop': _ext_stop,
                    'reason': 'ch_break_stop',
                    'pnl': pnl_v, 'pnl_pct': pnl_v / (shares * act_entry_price),
                })
                shares = 0
                break
        elif use_atr_stop and close_px <= atr_stop_price and shares > 0:
            proceeds = shares * close_px * (1 - cost_per_trade)
            cash    += proceeds
            pnl_v    = proceeds - shares * act_entry_price
            trades.append({
                'date': date, 'action': 'channel_atr_stop', 'shares': int(shares),
                'price': close_px, 'stop': atr_stop_price,
                'reason': 'atr_stop_in_channel',
                'pnl': pnl_v, 'pnl_pct': pnl_v / (shares * act_entry_price),
            })
            shares = 0
            break

        # 2. TRIM: price reaches upper zone
        if close_px >= trim_trigger and shares > 0 and not trim_active:
            trim_qty = max(1, min(round(shares * trim_fraction), int(shares)))
            proceeds = trim_qty * close_px * (1 - cost_per_trade)
            cash    += proceeds
            shares  -= trim_qty
            pnl_v    = proceeds - trim_qty * act_entry_price
            trades.append({
                'date': date, 'action': 'trim', 'shares': -trim_qty,
                'price': close_px, 'stop': np.nan, 'reason': 'channel_upper',
                'pnl': pnl_v, 'pnl_pct': pnl_v / (trim_qty * act_entry_price),
            })
            breakdown_count = 0
            trim_active     = True

        # 3. RE-ENTRY: pullback to lower zone after trim
        elif trim_active and close_px <= reentry_trigger:
            max_buyable   = int(cash / (close_px * (1 + cost_per_trade)))
            shares_to_buy = min(max_buyable, entry_shares - int(shares))
            if shares_to_buy > 0:
                cash   -= shares_to_buy * close_px * (1 + cost_per_trade)
                shares += shares_to_buy
                trades.append({
                    'date': date, 'action': 're_entry', 'shares': shares_to_buy,
                    'price': close_px, 'stop': np.nan, 'reason': 'channel_lower',
                    'pnl': np.nan, 'pnl_pct': np.nan,
                })
                breakdown_count = 0
                trim_active     = False

        # 4. BREAKDOWN STOP: confirmed closes below lower band (disabled when stop_curve_override set)
        elif stop_curve_override is None and not trim_active and close_px <= lower and shares > 0:
            breakdown_count += 1
            if breakdown_count >= breakdown_confirm:
                proceeds = shares * close_px * (1 - cost_per_trade)
                cash    += proceeds
                pnl_v    = proceeds - shares * act_entry_price
                trades.append({
                    'date': date, 'action': 'channel_breakdown_stop', 'shares': int(shares),
                    'price': close_px, 'stop': lower, 'reason': 'channel_breakdown',
                    'pnl': pnl_v, 'pnl_pct': pnl_v / (shares * act_entry_price),
                })
                shares = 0
                break

        # 5. Neutral zone — reset breakdown counter
        else:
            breakdown_count = 0

    # ── FINAL EXIT ────────────────────────────────────────────────────────────
    if shares > 0 and act_entry_price is not None:
        exit_px  = float(df['Close'].iloc[-1])
        proceeds = shares * exit_px * (1 - cost_per_trade)
        cash    += proceeds
        pnl_v    = proceeds - shares * act_entry_price
        trades.append({
            'date': df.index[-1], 'action': 'final_exit', 'shares': int(shares),
            'price': exit_px, 'stop': np.nan, 'reason': 'final_exit',
            'pnl': pnl_v, 'pnl_pct': pnl_v / (shares * act_entry_price),
        })

    tlog = (
        pd.DataFrame(trades, columns=_COLS)
        if trades else pd.DataFrame(columns=_COLS)
    )

    if act_entry_price is None:
        print('  ⚠  simulate_channel: price never reached lower band — no trade executed')
        return 0.0, 0.0, tlog

    pnl = cash - total_cost
    return pnl, pnl / total_cost, tlog


def backtest_trade(
    trade: dict,
    scenarios: dict,
    atr_stop_mult: float,
    atr_window: int,
    cost_per_trade: float,
    data_params: dict,
    fetch_fn,
) -> dict | None:
    """
    Run ATR-only scenarios for one trade dict. Fully parametric.

    Parameters
    ----------
    trade         : dict with keys: ticker, entry_date, exit_date, entry_shares,
                    and optionally entry_price, gbx, name
    scenarios     : {name: {'extra_slip_bps': float}}
    atr_stop_mult : ATR stop multiplier
    atr_window    : ATR rolling window in bars
    cost_per_trade: fractional one-way cost
    data_params   : base fetch params dict (copied internally, never mutated)
    fetch_fn      : callable(ticker, params) -> DataFrame  (e.g. data_io.fetch_csv)

    Returns
    -------
    Results dict, or None if data is unavailable.
    """
    ticker       = trade['ticker']
    gbx          = trade.get('gbx', False)
    entry_ts     = pd.to_datetime(trade['entry_date'], dayfirst=True)
    exit_ts      = pd.to_datetime(trade['exit_date'],  dayfirst=True)
    n_shares     = trade['entry_shares']
    entry_px_ovr = trade.get('entry_price', None)

    fp = data_io.with_data_window(
        data_params,
        start=entry_ts - pd.Timedelta(days=30),
        end=exit_ts,
    )

    try:
        raw = fetch_fn(ticker, fp)
    except Exception as e:
        print(f"  [{trade.get('name', ticker)}] fetch error: {e}")
        return None

    raw = raw.loc[fp['start']:fp['end']]
    if len(raw) < 5:
        print(f"  [{trade.get('name', ticker)}] insufficient data ({len(raw)} rows)")
        return None
    if gbx:
        raw = raw.copy()
        raw[['Open', 'High', 'Low', 'Close']] /= 100.0

    df_t = raw[['Open', 'High', 'Low', 'Close']].copy()
    df_t['ATR'] = indicators.compute_atr(df_t, atr_window)
    df_t = df_t.loc[entry_ts:exit_ts].copy()
    if len(df_t) == 0:
        return None

    ep               = entry_px_ovr if entry_px_ovr is not None else float(df_t['Close'].iloc[0])
    atr_at_entry     = float(df_t['ATR'].iloc[0])
    initial_risk_shr = atr_stop_mult * atr_at_entry
    bah_pct          = float(df_t['Close'].iloc[-1] / ep - 1) - cost_per_trade

    # ── Actual return (if actual exit price supplied) ────────────────────────
    exit_px_ovr = trade.get('exit_price', None)
    _has_actual = exit_px_ovr is not None and not (
        isinstance(exit_px_ovr, float) and np.isnan(exit_px_ovr)
    )
    if _has_actual:
        actual_pct = float(exit_px_ovr) / ep - 1 - cost_per_trade
    else:
        actual_pct = np.nan

    # ── ATR stop simulation (always run) ─────────────────────────────────────
    sc_results = {}
    for sc_name, sc_cfg in scenarios.items():
        _, ret, _ = simulate_atr_stop(
            df_t, ep, n_shares, atr_stop_mult, cost_per_trade,
            sc_cfg['extra_slip_bps'],
        )
        r_mul_atr    = (ret * ep) / initial_risk_shr if initial_risk_shr > 0 else np.nan
        r_mul_actual = (actual_pct * ep) / initial_risk_shr if (
            _has_actual and initial_risk_shr > 0
        ) else np.nan
        sc_results[sc_name] = {
            'atr_return_pct':    ret,
            'atr_edge_vs_bah':   ret - bah_pct,
            'atr_r_multiple':    r_mul_atr,
            'actual_return_pct': actual_pct,
            'actual_edge_vs_bah': actual_pct - bah_pct if _has_actual else np.nan,
            'actual_r_multiple': r_mul_actual,
            # legacy keys — kept so old callers don't break
            'return_pct':  actual_pct if _has_actual else ret,
            'edge_vs_bah': (actual_pct - bah_pct) if _has_actual else (ret - bah_pct),
            'r_multiple':  r_mul_actual if _has_actual else r_mul_atr,
        }

    return {
        'name':             trade.get('name', ticker),
        'ticker':           ticker,
        'entry_date':       trade['entry_date'],
        'exit_date':        trade['exit_date'],
        'n_bars':           len(df_t),
        'entry_price_used': ep,
        'bah_pct':          bah_pct,
        'initial_risk_pct': initial_risk_shr / ep,
        'scenarios':        sc_results,
    }


def backtest_channel_trade(
    trade: dict,
    scenarios: dict,
    atr_stop_mult: float,
    atr_window: int,
    cost_per_trade: float,
    data_params: dict,
    fetch_fn,
) -> dict | None:
    """
    Run simulate_channel scenarios for one channel/MR trade dict.

    The trade dict must include channel params:
        channel_fit_start : str  YYYY-MM-DD  (start of LRC fit window)
        channel_fit_end   : str  YYYY-MM-DD  (end of fit window; also = entry_ts)
    Optional (defaults shown):
        channel_std_mult  : float  1.5
        channel_band_mode : str    'ser'
        entry_band_pct    : float  0.02
        trim_band_pct     : float  0.02
        trim_fraction     : float  0.50
        support_confirm_bars : int  1    (alias: breakdown_confirm)
        support_buffer_atr   : float 0.5 (alias: ch_break_buffer)
    """
    ticker       = trade['ticker']
    gbx          = trade.get('gbx', False)
    exit_ts      = pd.to_datetime(trade['exit_date'], dayfirst=True)
    n_shares     = trade['entry_shares']
    entry_px_ovr = trade.get('entry_price', None)

    fit_start_ts = pd.to_datetime(trade['channel_fit_start'])
    fit_end_ts   = pd.to_datetime(trade['channel_fit_end'])   # entry_ts
    std_mult     = trade.get('channel_std_mult',  1.5)
    band_mode    = trade.get('channel_band_mode', 'ser')
    entry_band_pct  = trade.get('entry_band_pct',  0.02)
    trim_band_pct   = trade.get('trim_band_pct',   0.02)
    trim_fraction   = trade.get('trim_fraction',   0.50)
    support_confirm_bars, support_buffer_atr = resolve_support_break_params(
        support_confirm_bars=trade.get('support_confirm_bars'),
        support_buffer_atr=trade.get('support_buffer_atr'),
        breakdown_confirm=trade.get('breakdown_confirm'),
        ch_break_buffer=trade.get('ch_break_buffer'),
    )

    fp = data_io.with_data_window(
        data_params,
        start=fit_start_ts - pd.Timedelta(days=30),
        end=exit_ts,
    )   # warmup for ATR

    try:
        raw = fetch_fn(ticker, fp)
    except Exception as e:
        print(f"  [{trade.get('name', ticker)}] fetch error: {e}")
        return None

    raw = raw.loc[fp['start']:fp['end']]
    if len(raw) < 10:
        print(f"  [{trade.get('name', ticker)}] insufficient data ({len(raw)} rows)")
        return None
    if gbx:
        raw = raw.copy()
        raw[['Open', 'High', 'Low', 'Close']] /= 100.0

    df_full = raw[['Open', 'High', 'Low', 'Close']].copy()
    df_full['ATR'] = indicators.compute_atr(df_full, atr_window)

    fit_bars      = int((df_full.index <= fit_end_ts).sum())
    fit_start_bar = int((df_full.index < fit_start_ts).sum())
    ch = indicators.compute_straight_channel(
        df_full['Close'], std_mult,
        band_mode=band_mode,
        fit_bars=fit_bars,
        fit_start_bar=fit_start_bar,
    )
    df_full[['ch_mid', 'ch_upper', 'ch_lower']] = ch[['mid', 'upper', 'lower']]

    df_t = df_full.loc[fit_end_ts:exit_ts].copy()
    if len(df_t) == 0:
        print(f"  [{trade.get('name', ticker)}] no data in trade window")
        return None

    support_table = evaluate_support_break(
        df_t['Close'],
        df_t['ch_lower'],
        support_confirm_bars=support_confirm_bars,
        support_buffer_atr=support_buffer_atr,
        atr=df_t['ATR'],
    )
    # Arm external stop only after confirmation; keeps semantics aligned with
    # position review while retaining pure, deterministic simulation inputs.
    _stop_curve = support_table['trigger'].where(
        support_table['confirmed_break'].astype(bool),
        other=-np.inf,
    )

    ep               = entry_px_ovr if entry_px_ovr is not None else float(df_t['Close'].iloc[0])
    atr_at_entry     = float(df_t['ATR'].iloc[0])
    initial_risk_shr = atr_stop_mult * atr_at_entry
    bah_pct          = float(df_t['Close'].iloc[-1] / ep - 1) - cost_per_trade

    sc_results = {}
    for sc_name, sc_cfg in scenarios.items():
        _, ret, _ = simulate_channel(
            df_t, n_shares, atr_stop_mult, cost_per_trade,
            entry_band_pct=entry_band_pct,
            trim_band_pct=trim_band_pct,
            trim_fraction=trim_fraction,
            use_atr_stop=False,
            stop_curve_override=_stop_curve,
        )
        r_mul = (ret * ep) / initial_risk_shr if initial_risk_shr > 0 else np.nan
        sc_results[sc_name] = {
            'return_pct':  ret,
            'edge_vs_bah': ret - bah_pct,
            'r_multiple':  r_mul,
        }

    return {
        'name':             trade.get('name', ticker),
        'ticker':           ticker,
        'entry_date':       trade['channel_fit_end'],
        'exit_date':        trade['exit_date'],
        'n_bars':           len(df_t),
        'support_confirm_bars': support_confirm_bars,
        'support_buffer_atr': support_buffer_atr,
        'bah_pct':          bah_pct,
        'initial_risk_pct': initial_risk_shr / ep,
        'scenarios':        sc_results,
    }


# ── FLEX CSV PARSING ──────────────────────────────────────────────────────────

def parse_flex_csv(path, date_start=None, date_end=None) -> pd.DataFrame:
    """
    Parse an IBKR Flex Query Trade Confirmation CSV into a normalised executions
    DataFrame.

    Handles both the Trade Confirmation format (Buy/Sell column, date in
    'Trade Date') and the Trades section format (signed Quantity, date in
    'DateTime'). Columns stripped of whitespace.

    Parameters
    ----------
    path        : str or Path — path to the Flex CSV file.
    date_start  : optional pd.Timestamp or str — inclusive lower bound on date.
    date_end    : optional pd.Timestamp or str — inclusive upper bound on date.

    Returns
    -------
    DataFrame with columns:
        trade_id, symbol, date, side, qty, price, commission, pnl, currency
    Sorted by (symbol, date). Rows with unparseable dates are dropped.
    """
    import pathlib
    raw = pd.read_csv(pathlib.Path(path), header=0, dtype=str)
    raw.columns = [c.strip() for c in raw.columns]

    # ── Date ──────────────────────────────────────────────────────────────────
    dt_col = next(
        (c for c in ['Trade Date', 'DateTime', 'TradeDate', 'Date'] if c in raw.columns),
        raw.columns[0],
    )
    raw['date'] = pd.to_datetime(
        raw[dt_col].astype(str).str.split(';').str[0].str.strip(),
        errors='coerce',
    )
    raw = raw.dropna(subset=['date'])

    # ── Side / qty ────────────────────────────────────────────────────────────
    if 'Buy/Sell' in raw.columns:
        raw['side'] = (raw['Buy/Sell'].astype(str).str.strip().str.upper()
                       .map(lambda s: 'BUY' if s.startswith('B') else 'SELL'))
        raw['qty']  = pd.to_numeric(raw['Quantity'], errors='coerce').abs().fillna(0)
    else:
        qty_raw     = pd.to_numeric(raw.get('Quantity', pd.Series(['0'] * len(raw))),
                                    errors='coerce').fillna(0)
        raw['side'] = qty_raw.apply(lambda q: 'BUY' if q >= 0 else 'SELL')
        raw['qty']  = qty_raw.abs()

    # ── Price / commission / P&L ──────────────────────────────────────────────
    raw['price']      = pd.to_numeric(raw.get('Price',      raw.get('TradePrice',
                            pd.Series(['0'] * len(raw)))), errors='coerce').fillna(0)
    raw['commission'] = pd.to_numeric(raw.get('Commission', raw.get('IBCommission',
                            pd.Series(['0'] * len(raw)))), errors='coerce').fillna(0)
    raw['pnl']        = pd.to_numeric(raw.get('FifoPnlRealized',
                            pd.Series(['0.0'] * len(raw))), errors='coerce').fillna(0)
    raw['symbol']     = raw['Symbol'].astype(str).str.strip()
    raw['currency']   = raw.get('CurrencyPrimary', raw.get('Currency',
                            pd.Series(['?'] * len(raw)))).fillna('?')

    # Deterministic trade_id — safe as journal sidecar key
    raw['trade_id'] = (
        raw['symbol'] + '_'
        + raw['date'].dt.strftime('%Y%m%d') + '_'
        + raw['side']
    )

    result = (
        raw[['trade_id', 'symbol', 'date', 'side', 'qty', 'price', 'commission', 'pnl', 'currency']]
        .copy()
        .sort_values(['symbol', 'date'])
        .reset_index(drop=True)
    )

    # ── Optional date window filter ───────────────────────────────────────────
    if date_start is not None:
        result = result[result['date'] >= pd.Timestamp(date_start)]
    if date_end is not None:
        result = result[result['date'] <= pd.Timestamp(date_end)]

    return result.reset_index(drop=True)


def pair_trades(executions: pd.DataFrame) -> pd.DataFrame:
    """
    FIFO BUY→SELL pairing of execution rows into completed round-trips.

    Same-day same-side fills for a symbol are aggregated into a single
    execution at the VWAP price before pairing. Sell-before-buy rows
    (shorts, data oddities) are skipped.

    Parameters
    ----------
    executions  : DataFrame as returned by parse_flex_csv — must have columns
                  symbol, date, side, qty, price, currency.

    Returns
    -------
    DataFrame with one row per completed round-trip and columns:
        symbol, entry_date (DD/MM/YYYY), exit_date, entry_shares,
        entry_price, exit_price, currency, source ('flex')
    """
    pairs = []
    if executions.empty or 'symbol' not in executions.columns:
        return pd.DataFrame(
            columns=['symbol','entry_date','exit_date','entry_shares',
                     'entry_price','exit_price','currency','source']
        )
    for symbol, grp in executions.groupby('symbol'):
        agg = (
            grp.groupby(['date', 'side'], sort=True)
            .apply(lambda g: pd.Series({
                'qty':      g['qty'].sum(),
                'price':    (g['price'] * g['qty']).sum() / g['qty'].sum(),  # VWAP
                'currency': g['currency'].iloc[0],
            }), include_groups=False)
            .reset_index()
        )
        buys  = agg[agg['side'] == 'BUY'].reset_index(drop=True)
        sells = agg[agg['side'] == 'SELL'].reset_index(drop=True)
        n = min(len(buys), len(sells))
        for i in range(n):
            b, s = buys.iloc[i], sells.iloc[i]
            if s['date'] <= b['date']:   # sell-before-buy: skip
                continue
            pairs.append({
                'symbol':       symbol,
                'entry_date':   b['date'].strftime('%d/%m/%Y'),
                'exit_date':    s['date'].strftime('%d/%m/%Y'),
                'entry_shares': int(b['qty']),
                'entry_price':  round(float(b['price']), 4),
                'exit_price':   round(float(s['price']), 4),
                'currency':     b['currency'],
                'source':       'flex',
            })
    return pd.DataFrame(pairs) if pairs else pd.DataFrame(
        columns=['symbol','entry_date','exit_date','entry_shares',
                 'entry_price','exit_price','currency','source']
    )



