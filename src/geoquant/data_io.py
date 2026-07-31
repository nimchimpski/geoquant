import io
import os
import time
import json
import hashlib
import pathlib
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from geoquant.configs.config import *

# logging
import logging
logger = logging.getLogger(__name__)
# logger.setLevel(logging.INFO)



def cache_path( ticker: str) -> pathlib.Path:
    safe_ticker = ticker.replace("/", "_").replace(":", "_").replace(" ", "_")
    fname = f"{safe_ticker}.csv"
    return CACHE_DIR / fname

def is_fresh(path: pathlib.Path, max_age: int) -> bool:
    if not path.exists():
        logger.info(f"Cache file {path} does not exist")
        return False
    age_hours = (time.time() - path.stat().st_mtime) / 3600
    # logger.info(f"Cache file {path} age: {age_hours:.2f} hours (max age {max_age} hours)")
    result = age_hours <= max_age
    return result

def looks_like_json(payload: bytes) -> bool:
    return payload.lstrip()[:1] in (b"{", b"[")

def check_start_date(df, ticker: str, start: str, ) -> None:
    if start is None:
        return
    earliest = df.index.min().date()
    gap = (earliest - pd.to_datetime(start).date()).days
    if gap > 3:
        # format date to only show date part
        logger.info(f'  {ticker} gap days: {gap}, required start: {pd.to_datetime(start).date()}\n data start: {earliest}, ')


def _normalize_ohlc_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with canonical OHLC column names: Open, High, Low, Close, Adjusted_close (when present).
    Column matching is case-insensitive; raises if Close is missing.
    """
    if df is None or df.empty:
        return df
    colmap = {c.lower(): c for c in df.columns}
    def pick(*names):
        for name in names:
            key = name.lower()
            if key in colmap:
                return colmap[key]
        return None
    c_open  = pick("open")
    c_high  = pick("high")
    c_low   = pick("low")
    c_close = pick("close")
    c_adj   = pick("adjusted_close", "adj_close", "adjustedclose")
    if c_close is None:
        raise ValueError("Downloaded frame does not contain a 'Close' column (case-insensitive).")
    out = df.copy()
    rename = {}
    if c_open:  rename[c_open]  = "Open"
    if c_high:  rename[c_high]  = "High"
    if c_low:   rename[c_low]   = "Low"
    if c_close: rename[c_close] = "Close"
    if c_adj:   rename[c_adj]   = "Adjusted_close"
    out = out.rename(columns=rename)
    return out


def _repair_close_points(
    df: pd.DataFrame,
    repair_days: pd.DatetimeIndex,
    *,
    update_ohlc: bool,
    update_adjusted: bool,
) -> tuple[pd.DataFrame, list]:
    """Repair selected dates by interpolating Close and optionally mirroring to OHLC."""
    if len(repair_days) == 0:
        return df, []

    cleaned = df.copy()
    close = pd.to_numeric(cleaned["Close"], errors="coerce")
    repaired = close.copy()
    changes: list = []

    for dt in repair_days:
        if dt in repaired.index:
            old = repaired.loc[dt]
            repaired.loc[dt] = pd.NA
            changes.append((dt, old))

    repaired = repaired.astype("float64").interpolate(method="time", limit_direction="both", limit=5).bfill().ffill()

    cleaned.loc[repair_days, "Close"] = repaired.loc[repair_days].values
    if update_ohlc:
        if "Open" in cleaned.columns:
            cleaned.loc[repair_days, "Open"] = repaired.loc[repair_days].values
        if "High" in cleaned.columns:
            cleaned.loc[repair_days, "High"] = repaired.loc[repair_days].values
        if "Low" in cleaned.columns:
            cleaned.loc[repair_days, "Low"] = repaired.loc[repair_days].values
    if update_adjusted and "Adjusted_close" in cleaned.columns:
        cleaned.loc[repair_days, "Adjusted_close"] = repaired.loc[repair_days].values

    changes = [(dt, float(old), float(cleaned.loc[dt, "Close"])) for (dt, old) in changes]
    return cleaned, changes

def clean_ohlc_flatbar_spikes(df: pd.DataFrame, *, ret_spike: float = 0.10, eps: float = 1e-6,
                              update_adjusted: bool = True) -> tuple[pd.DataFrame, list]:
    """Clean vendor bad prints at the raw OHLC level.

    Rules (simple and conservative):
    - Identify days where the bar is flat: Open==High==Low==Close (within eps), AND
      the jump vs prior Close is large (>= ret_spike in absolute value).
    - Optionally force-include specific dates via `force_dates`.
    - Repair only those days by interpolating Close in time; set Open/High/Low of the
      repaired day equal to the repaired Close to keep the bar consistent. Optionally
      update Adjusted_close to match Close.

    Returns: (cleaned_df, changes)
      where changes is a list of tuples (timestamp, old_close, new_close).
    """
    if df is None or df.empty:
        return df, []

    # Normalize index and columns
    out = df.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        try:
            out.index = pd.to_datetime(out.index)
        except Exception:
            pass
    out = out.sort_index()
    out = _normalize_ohlc_columns(out)

    # Require Close
    if "Close" not in out.columns:
        return out, []

    close = pd.to_numeric(out["Close"], errors="coerce")
    prev_close = close.shift(1)
    ret = (close / prev_close) - 1

    # Flat bar predicate: all of High/Low/Open/Close within tolerance.
    flat = (
        (out.get("High", close) - out.get("Low", close)).abs() < eps
    ) & (
        (out.get("Open", close) - out.get("Close", close)).abs() < eps
    ) & (
        (out.get("High", close) - out.get("Open", close)).abs() < eps
    )

    candidates = flat & (ret.abs() >= float(ret_spike))

    spike_days = candidates[candidates.fillna(False)].index
    if len(spike_days) == 0:
        return out, []

    return _repair_close_points(
        out,
        spike_days,
        update_ohlc=True,
        update_adjusted=update_adjusted,
    )


def clean_spike_revert(
    df: pd.DataFrame,
    *,
    ret_spike: float = 0.15,
    settle_logret: float = 0.05,
    plateau_logret: float = 0.05,
    update_adjusted: bool = True,
) -> tuple[pd.DataFrame, list]:
    """Repair close-only spike-and-revert bad prints.

    This is intentionally stricter than a generic outlier check. A date is only
    repaired when the close jumps away from the prior close and then returns near
    that prior level within one or two trading days.

    Two patterns are repaired:
      - one-day spike: close[t] is far from close[t-1], but close[t+1] is back
        near close[t-1]
      - two-day plateau spike: close[t] is far from close[t-1], close[t+1]
        stays near close[t], and close[t+2] returns near close[t-1]

    Only Close (and optionally Adjusted_close) is updated. Non-flat OHLC bars
    are left intact to avoid inventing intraday structure.

    Returns: (cleaned_df, changes) where changes is a list of
      (timestamp, old_close, new_close).
    """
    if df is None or df.empty:
        return df, []

    out = df.copy()
    out = _normalize_ohlc_columns(out)

    if "Close" not in out.columns:
        return out, []

    close = pd.to_numeric(out["Close"], errors="coerce")
    finite = close.where(close > 0)
    prev_close = finite.shift(1)
    next_close1 = finite.shift(-1)
    next_close2 = finite.shift(-2)

    log_jump = np.log(finite / prev_close)
    settle1 = np.log(next_close1 / prev_close).abs() <= float(settle_logret)
    settle2 = np.log(next_close2 / prev_close).abs() <= float(settle_logret)
    plateau1 = np.log(next_close1 / finite).abs() <= float(plateau_logret)

    one_day_revert = log_jump.abs() >= float(ret_spike)
    one_day_revert &= settle1.fillna(False)

    two_day_revert = log_jump.abs() >= float(ret_spike)
    two_day_revert &= plateau1.fillna(False)
    two_day_revert &= settle2.fillna(False)

    spike_days = one_day_revert[one_day_revert.fillna(False)].index
    plateau_days = two_day_revert[two_day_revert.fillna(False)].index
    repair_days = spike_days.union(plateau_days).union(plateau_days + pd.Timedelta(days=1))
    repair_days = out.index.intersection(repair_days)
    if len(repair_days) == 0:
        return out, []

    return _repair_close_points(
        out,
        repair_days,
        update_ohlc=False,
        update_adjusted=update_adjusted,
    )


def clean_price_spikes(
    df: pd.DataFrame,
    *,
    flatbar_ret_spike: float = 0.10,
    revert_ret_spike: float = 0.15,
) -> tuple[pd.DataFrame, dict]:
    """Run all fetch-time spike cleaners and return a structured audit trail."""
    cleaned, flatbar_changes = clean_ohlc_flatbar_spikes(df, ret_spike=flatbar_ret_spike)
    cleaned, revert_changes = clean_spike_revert(cleaned, ret_spike=revert_ret_spike)
    audit = {
        "flatbar_changes": flatbar_changes,
        "revert_changes": revert_changes,
        "total_changes": len(flatbar_changes) + len(revert_changes),
    }
    return cleaned, audit


def _write_cached_csv(path: pathlib.Path, df: pd.DataFrame) -> None:
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, date_format="%Y-%m-%d")
    os.replace(tmp, path)


def _log_spike_audit(ticker: str, audit: dict, *, source: str) -> None:
    total_changes = int(audit.get("total_changes", 0))
    flatbar_changes = audit.get("flatbar_changes", [])
    revert_changes = audit.get("revert_changes", [])
    if total_changes:
        logger.info(
            f"{ticker} - cleaned {total_changes} spike(s) on {source} "
            f"({len(flatbar_changes)} flat-bar, {len(revert_changes)} spike-revert)"
        )
    else:
        logger.debug(f"{ticker} - no auto-fixable spikes detected on {source}")


# Step 1: any known suffix → canonical exchange name.
# Extend this when books.py or a new source introduces a new suffix.
_SUFFIX_TO_EXCHANGE: dict[str, str] = {
    '.LSE':   'LSE',    # London (EODHD / Unicorn convention)
    '.LON':   'LSE',    # London (alternative)
    '.UK':    'LSE',    # London (legacy alias)
    '.SW':    'SIX',    # SIX Swiss Exchange
    '.US':    'US',     # US exchanges (NYSE / NASDAQ)
    '.FOREX': 'FOREX',  # FX pairs
}

# Step 2: exchange → canonical cache suffix (provider-independent).
# Cache files are always named with this suffix so switching datasources never
# creates separate files or loses history.
_CANONICAL_SUFFIX: dict[str, str] = {
    'LSE':   '.LSE',
    'SIX':   '.SW',
    'US':    '.US',
    'FOREX': '.FOREX',
}

# Step 3: exchange + datasource → ticker suffix to use for the download URL only.
# Empty string means no suffix (IBKR uses Contract objects, not URL suffixes).
_EXCHANGE_TO_SUFFIX: dict[str, dict[str, str]] = {
    'eodhd': {
        'LSE':   '.LSE',
        'SIX':   '.SW',
        'US':    '.US',
        'FOREX': '.FOREX',
    },
    'ibkr': {
        'LSE':   '',   # base symbol only — IBKR uses Contract objects, not URL suffixes
        'SIX':   '',
        'US':    '',
        'FOREX': '',
    },
}

# IBKR contract parameters per exchange key (used by _fetch_ibkr_bars)
# LSE: use SMART so IBKR resolves LSE equities and LSEETF ETFs automatically
_IBKR_CONTRACT: dict[str, dict] = {
    'LSE':   {'secType': 'STK',  'exchange': 'SMART',    'currency': 'GBP'},
    'SIX':   {'secType': 'STK',  'exchange': 'EBS',      'currency': 'CHF'},
    'US':    {'secType': 'STK',  'exchange': 'SMART',    'currency': 'USD'},
    'FOREX': {'secType': 'CASH', 'exchange': 'IDEALPRO', 'currency': None},
}

# Per-ticker contract overrides — use when SMART routing fails or the instrument
# lives on a specific sub-venue (e.g. LSEETF USD ETFs).
# Keys are canonical cache tickers; values override only the specified fields.
_IBKR_CONTRACT_OVERRIDE: dict[str, dict] = {
    # USD-denominated ETFs/ETCs listed on LSEETF — SMART/GBP returns error 200
    'PCOM.LSE': {'exchange': 'LSEETF', 'currency': 'USD'},  # iShares Bloomberg Commodity Swap UCITS ETF
    'CMOD.LSE': {'exchange': 'LSEETF', 'currency': 'USD'},  # WisdomTree Enhanced Commodity UCITS ETF
    'GCLE.LSE': {'exchange': 'LSEETF', 'currency': 'USD'},  # GraniteShares 1.5x Clean Energy ETP
    'WEAT.LSE': {'exchange': 'LSEETF', 'currency': 'USD'},  # WisdomTree Wheat ETC
    'RARE.LSE': {'exchange': 'LSEETF', 'currency': 'USD'},  # VanEck Rare Earth/Strategic Metals ETF
    'BCOM.LSE': {'exchange': 'LSEETF', 'currency': 'USD'},  # iShares Bloomberg Commodity Swap ETF
    'XMWX.LSE': {'exchange': 'LSEETF', 'currency': 'GBP'},  # iShares MSCI World ETF on LSEETF
    'SCHC.US':  {'exchange': 'ARCA'},                        # SMART only returns ~500 bars; ARCA gives full history
}

# Forex pairs IBKR only quotes inverted — fetch the stated pair and reciprocate OHLC.
# High/Low are swapped on inversion (high in CHF/JPY → low in JPY/CHF).
_IBKR_FOREX_INVERT: dict[str, str] = {
    'JPYCHF': 'CHFJPY',  # IBKR quotes CHF/JPY, we store JPY/CHF
}

def canonical_ticker(ticker: str) -> str:
    """Return the provider-independent cache key for a ticker.

    Uses _CANONICAL_SUFFIX (exchange-based) so that switching datasources
    switching datasource always reads/writes the same on-disk file.

    Examples:
        'XMWX.UK'     → 'XMWX.LSE'   (legacy .UK alias → canonical LSE)
        'XMWX.LSE'    → 'XMWX.LSE'   (EODHD LSE → canonical LSE, unchanged)
        'GBPCHF'      → 'GBPCHF'      (bare ticker with no known suffix — pass through)
        'GBPCHF.FOREX'→ 'GBPCHF.FOREX'(already canonical)
    """
    upper = ticker.upper()
    for suffix, exchange in _SUFFIX_TO_EXCHANGE.items():
        if upper.endswith(suffix):
            base = ticker[: -len(suffix)]
            return base + _CANONICAL_SUFFIX.get(exchange, suffix)
    return ticker  # no known suffix — pass through unchanged

def resolve_ticker(ticker: str, datasource: str) -> str:
    """Resolve any-suffix ticker to the datasource-specific form for URL building.

    Only used for constructing the download URL — NOT for cache filenames.
    Unknown suffixes are passed through unchanged.
    """
    upper = ticker.upper()
    for suffix, exchange in _SUFFIX_TO_EXCHANGE.items():
        if upper.endswith(suffix):
            base = ticker[: -len(suffix)]
            ds_suffix = _EXCHANGE_TO_SUFFIX.get(datasource, {}).get(exchange)
            if ds_suffix is None:
                # No mapping defined — pass through unchanged
                return ticker
            return base + ds_suffix
    return ticker  # unrecognised suffix — pass through unchanged


def build_url(ticker: str, data_params: dict) -> str:
    """Build a download URL from data_params['datasource'].

    datasource is read from data_params so callers never need to pass it
    separately.  To switch providers, change config.yaml DATASOURCE.
    """
    datasource  = data_params['datasource']
    api_token   = data_params.get('api_token')
    start_iso   = pd.to_datetime(data_params['start']).strftime('%Y-%m-%d')
    end_iso     = pd.to_datetime(data_params['end']).strftime('%Y-%m-%d')
    if datasource == 'eodhd':
        url = f'https://eodhd.com/api/eod/{ticker}?api_token={api_token}&from={start_iso}&to={end_iso}'
    elif datasource == 'ibkr':
        raise ValueError("IBKR does not use HTTP URLs — call _fetch_ibkr_bars() instead of build_url().")
    else:
        raise ValueError(f"Unsupported datasource: {datasource}")
    return url


def _fetch_ibkr_bars(dl_ticker: str, cache_ticker: str, data_params: dict) -> pd.DataFrame:
    """Download OHLCV daily bars from Interactive Brokers via ib_insync.

    Requires TWS or IB Gateway to be running locally with API connections enabled.
    Configure host/port/clientId in config.yaml (IBKR_HOST, IBKR_PORT, IBKR_CLIENT_ID).

    Note: In a Jupyter notebook environment, run the following before the first call
    to avoid event-loop conflicts:
        import nest_asyncio; nest_asyncio.apply()
    """
    try:
        import nest_asyncio; nest_asyncio.apply()
    except ImportError:
        pass

    try:
        import ib_insync
        from ib_insync import IB, Stock, Forex
    except ImportError:
        raise ImportError("ib_insync is not installed. Run: pip install ib_insync")

    import random
    from geoquant.configs.config import IBKR_HOST, IBKR_PORT, IBKR_CLIENT_ID

    # Use a randomized clientId in 200–999 range to avoid conflicts with active sessions
    _client_id = random.randint(200, 999)

    # Derive exchange key from canonical ticker suffix (e.g. 'XMWX.LSE' → 'LSE')
    _inv_canonical = {v.upper(): k for k, v in _CANONICAL_SUFFIX.items()}
    print(f'///////cache_ticker: {cache_ticker}')

    exchange_key = None
    upper = cache_ticker.upper()

    for suffix, exch in _inv_canonical.items():
        if upper.endswith(suffix):
            exchange_key = exch
            break
    if exchange_key is None:
        raise ValueError(f"Cannot determine exchange from canonical ticker: {cache_ticker}")

    contract_params = _IBKR_CONTRACT.get(exchange_key)
    if contract_params is None:
        raise ValueError(f"No IBKR contract mapping for exchange: {exchange_key}")

    # Duration string: cover from data_params['start'] to end with a buffer
    start_dt = pd.to_datetime(data_params['start'])
    end_dt   = pd.to_datetime(data_params.get('end', datetime.now().strftime('%Y-%m-%d')))
    days = (end_dt - start_dt).days + 30
    years = max(1, (days // 365) + 1)
    duration = f'{min(years, 20)} Y'
    end_str = end_dt.strftime('%Y%m%d 23:59:59')

    ib = IB()
    is_gbx = False
    try:
        ib.connect(IBKR_HOST, IBKR_PORT, clientId=_client_id, readonly=True, timeout=15)

        if exchange_key == 'FOREX':
            ibkr_pair = _IBKR_FOREX_INVERT.get(dl_ticker, dl_ticker)
            contract = Forex(ibkr_pair)   # e.g. Forex('GBPCHF') or inverted 'CHFJPY'
        else:
            _overrides = _IBKR_CONTRACT_OVERRIDE.get(cache_ticker, {})
            _exchange  = _overrides.get('exchange', contract_params['exchange'])
            _currency  = _overrides.get('currency', contract_params['currency'])
            contract = Stock(dl_ticker, _exchange, _currency)
            try:
                details = ib.reqContractDetails(contract)
                if details:
                    is_gbx = (details[0].priceMagnifier == 100)
                    logger.info(f"{cache_ticker} - priceMagnifier={details[0].priceMagnifier}, gbx={is_gbx}")
            except Exception as e:
                logger.warning(f"{cache_ticker} - reqContractDetails failed, gbx defaulting to False: {e}")

        bars = ib.reqHistoricalData(
            contract,
            endDateTime=end_str,
            durationStr=duration,
            barSizeSetting='1 day',
            whatToShow='MIDPOINT' if exchange_key == 'FOREX' else 'TRADES',
            useRTH=True,
            formatDate=1,
            keepUpToDate=False,
        )

        if not bars and exchange_key == 'LSE' and cache_ticker not in _IBKR_CONTRACT_OVERRIDE:
            # SMART/GBP returns empty bars for USD-denominated ETFs on LSEETF.
            # Auto-retry with LSEETF/USD before giving up.
            logger.warning(
                f"{cache_ticker} - SMART/GBP returned no data, retrying with LSEETF/USD. "
                f"Add to _IBKR_CONTRACT_OVERRIDE to skip this retry in future."
            )
            contract = Stock(dl_ticker, 'LSEETF', 'USD')
            try:
                details = ib.reqContractDetails(contract)
                if details:
                    is_gbx = (details[0].priceMagnifier == 100)
            except Exception:
                pass
            bars = ib.reqHistoricalData(
                contract,
                endDateTime=end_str,
                durationStr=duration,
                barSizeSetting='1 day',
                whatToShow='TRADES',
                useRTH=True,
                formatDate=1,
                keepUpToDate=False,
            )

        if not bars:
            raise ValueError(f"IBKR returned no data for {dl_ticker} on {exchange_key}")

        df = ib_insync.util.df(bars)[['date', 'open', 'high', 'low', 'close', 'volume']]
        df = df.rename(columns={
            'date': 'Date', 'open': 'Open', 'high': 'High',
            'low': 'Low', 'close': 'Close', 'volume': 'Volume',
        })
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.set_index('Date').sort_index()

        # Invert OHLC if we fetched a reciprocal pair (e.g. CHFJPY → JPYCHF)
        if exchange_key == 'FOREX' and dl_ticker in _IBKR_FOREX_INVERT:
            df['Open']  = 1.0 / df['Open']
            df['High'], df['Low'] = 1.0 / df['Low'], 1.0 / df['High']
            df['Close'] = 1.0 / df['Close']

        logger.info(
            f"{cache_ticker} - IBKR: {len(df)} bars "
            f"{df.index[0].date()} → {df.index[-1].date()}"
        )
        return df, is_gbx

    finally:
        if ib.isConnected():
            ib.disconnect()


def build_runtime_config(
    base_params: dict,
    *,
    run_mode: str,
    ticker: str,
    window_start: str,
    window_end: str | None = None,
    max_age_research: float = 22.0,
    max_age_production: float = 0.0,
) -> tuple[dict, dict]:
    """Build explicit runtime params and deterministic run metadata."""
    if run_mode not in {"research", "production"}:
        raise ValueError("run_mode must be 'research' or 'production'")

    max_age = max_age_research if run_mode == "research" else max_age_production
    force_refresh = run_mode == "production"

    runtime_params = dict(base_params)
    runtime_params["max_age"] = float(max_age)
    runtime_params["start"] = window_start
    if window_end is not None:
        runtime_params["end"] = window_end

    run_meta = {
        "run_mode": run_mode,
        "ticker": ticker,
        "window_start": window_start,
        "window_end": window_end,
        "max_age": float(max_age),
        "force_refresh": force_refresh,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    run_meta["run_id"] = hashlib.sha1(
        json.dumps(run_meta, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]

    return runtime_params, run_meta


def with_data_window(
    base_params: dict,
    *,
    start,
    end=None,
    **overrides,
) -> dict:
    """Return a copy of base fetch params with an explicit analysis window.

    This is the small common case used throughout notebooks and backtests:
    copy the global params, set start/end, and optionally apply a few local
    overrides without re-specifying the rest of the config surface.
    """
    runtime_params = dict(base_params)
    runtime_params['start'] = start
    if end is not None:
        runtime_params['end'] = end
    runtime_params.update(overrides)
    return runtime_params


def cache_meta_path(ticker: str) -> pathlib.Path:
    """Sidecar metadata file used to track refresh cadence for each cached ticker."""
    return cache_path(ticker).with_suffix(".meta.json")


def print_cache_status(ticker: str) -> dict:
    """Print a compact cache status banner and return parsed fields."""
    meta_path = cache_meta_path(ticker)
    if not meta_path.exists():
        logger.info("CACHE STATUS [MISSING]", ticker)
        logger.info("no cache sidecar metadata found for", ticker)
        return {
            "status": "MISSING",
            "mode": None,
            "last_update_utc": None,
            "last_full_refresh_utc": None,
            "meta_path": str(meta_path),
        }

    meta = _read_cache_meta(ticker)
    mode = str(meta.get("last_update_mode") or "unknown")
    last_update = meta.get("last_update_utc")
    last_full = meta.get("last_full_refresh_utc")

    if mode == "full":
        status = "OK"
    elif mode in {"incremental", "incremental_noop"}:
        status = "WARN"
    else:
        status = "UNKNOWN"

    logger.info(f"CACHE STATUS [{status}] {ticker}")
    logger.info("cache meta path:", meta_path)
    logger.info("last_update_mode:", mode)
    logger.info("last_update_utc:", last_update)
    logger.info("last_full_refresh_utc:", last_full)

    return {
        "status": status,
        "mode": mode,
        "last_update_utc": last_update,
        "last_full_refresh_utc": last_full,
        "meta_path": str(meta_path),
    }


def _read_cache_meta(ticker: str) -> dict:
    p = cache_meta_path(ticker)
    if not p.exists():
        return {}
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_cache_meta(ticker: str, meta: dict) -> None:
    p = cache_meta_path(ticker)
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    os.replace(tmp, p)


def read_gbx(ticker: str) -> bool | None:
    """Return GBX status from meta.json (True = prices in pence, divide by 100 for £).
    Returns None if not yet recorded — re-fetch via IBKR to populate."""
    meta = _read_cache_meta(canonical_ticker(ticker))
    return meta.get('gbx')


def resolve_gbx(ticker: str) -> bool:
    """Resolve GBX status with a strict, deterministic fallback order.

    Order of trust:
    1. Cache meta written by an IBKR fetch (preferred).
    2. books.POS metadata for known instruments.

    If both sources are available and disagree, raise immediately. That catches
    stale metadata before a 100x price mistake can propagate.
    """
    meta_gbx = read_gbx(ticker)

    from geoquant import books

    ticker_u = ticker.upper()
    books_gbx = None
    for meta in books.POS.values():
        if str(meta.get('ticker', '')).upper() == ticker_u:
            books_gbx = bool(meta.get('gbx', False))
            break

    if meta_gbx is not None and books_gbx is not None and bool(meta_gbx) != books_gbx:
        raise ValueError(
            f"GBX mismatch for {ticker}: cache meta says {bool(meta_gbx)}, books.POS says {books_gbx}."
        )

    if meta_gbx is not None:
        return bool(meta_gbx)
    if books_gbx is not None:
        return books_gbx

    raise ValueError(
        f"GBX status unknown for {ticker}. Fetch once via IBKR to populate meta, or add ticker to books.POS."
    )


def fetch_csv_normalized(
    ticker: str,
    data_params: dict = None,
    force_refresh: bool = False,
    *,
    return_gbx: bool = False,
):
    """Fetch ticker data and normalize GBX prices to GBP when required.

    This keeps raw cache files untouched while providing a safe analysis-facing
    frame in normalized units.
    """
    df = fetch_csv(ticker, data_params, force_refresh=force_refresh)
    gbx = resolve_gbx(ticker)

    out = df.copy()
    if gbx:
        price_cols = [c for c in ('Open', 'High', 'Low', 'Close') if c in out.columns]
        if price_cols:
            out.loc[:, price_cols] = out.loc[:, price_cols] / 100.0

    if return_gbx:
        return out, gbx
    return out


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_utc(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)
    except Exception:
        return None


def _is_monthly_full_refresh_due(meta: dict, interval_days: int = 30) -> bool:
    last = _parse_iso_utc(meta.get("last_full_refresh_utc"))
    if last is None:
        return True
    return (datetime.now(timezone.utc) - last) >= timedelta(days=interval_days)


def _download_csv_frame(url: str, ticker: str) -> pd.DataFrame:
    """Download and parse CSV payload from provider endpoint."""
    resp = requests.get(url)
    resp.raise_for_status()
    raw = resp.content

    # Debug: logger.info first 10 lines of raw CSV for inspection
    logger.debug(f"\n--- RAW CSV for {ticker} from {url} ---")
    try:
        for i, line in enumerate(raw.decode(errors='replace').splitlines()):
            logger.debug(line)
            if i >= 9:
                break
    except Exception as e:
        logger.debug(f"[DEBUG] Could not decode raw response: {e}")
    logger.debug("--- END RAW CSV ---\n")

    if looks_like_json(raw):
        try:
            msg = json.loads(raw.decode("utf-8", errors="ignore"))
        except Exception:
            msg = {"body_head": raw[:200].decode("utf-8", errors="ignore")}
        raise RuntimeError(f"... returned JSON (throttle/error) for :{ticker} -> {str(msg)[:180]}")

    if not raw or len(raw) < 20:
        raise ValueError(f"{ticker}: empty/tiny payload")

    head = raw[:200].lstrip().lower()
    if b"<html" in head:
        raise ValueError(f"{ticker}: got HTML page, not CSV")

    try:
        df = pd.read_csv(io.BytesIO(raw), header=0, parse_dates=[0], index_col=0).sort_index()
    except Exception as e:
        raise ValueError(f"{ticker}: failed to parse CSV -> {e}")

    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[~df.index.isna()].sort_index()
    return df



def url_builder(ticker: str, data_params: dict) -> str:
    # Backward-compatible wrapper; keep callers stable while using one implementation.
    return build_url(ticker, data_params)

def fetch_csv(ticker: str,data_params: dict=None, force_refresh: bool = False) -> pd.DataFrame:
    """Robust CSV fetch with on-disk cache (TTL), JSON throttle/error detection,
    and safe incremental-merge writes.

    Cache policy (IMPORTANT — data is never silently lost):
    - Fresh cache  → returned as-is (no network call).
    - Stale cache  → incremental download from (last_cached_date - 5 days) onwards,
                     then MERGED with existing rows. Historical rows are preserved.
    - Missing cache → full download from data_params['cache_horizon'] (default 2000-01-01),
                      capturing maximum available history regardless of analysis window.
    - force_refresh → full download from cache_horizon, MERGED with existing.

    The returned DataFrame is always filtered to data_params['start'] (the analysis
    window). The cache file itself stores the full history.

    The only way to *replace* the cache completely is to delete the file on disk
    and then call with force_refresh=True. This is intentional.
    """
    logger.debug(f'+++fetch_csv : {ticker}, config/data_params:', data_params)

    start          = data_params['start']           # analysis window — filter applied on return
    cache_horizon  = data_params.get('cache_horizon', '2000-01-01')  # earliest fetch date for new tickers
    datasource = data_params['datasource']
    fetch_policy = data_params.get('fetch_policy', 'refresh_if_stale')
    max_age = data_params['max_age']
    end = data_params.get('end', datetime.now(timezone.utc).strftime('%Y%m%d'))

    if fetch_policy not in {'refresh_if_stale', 'cache_only'}:
        raise ValueError(f"Unsupported fetch_policy: {fetch_policy}")

    # Two roles for the ticker:
    #   cache_ticker — canonical (exchange-based) name used for the on-disk file.
    #                  Never changes when you switch datasources.
    #   dl_ticker    — datasource-specific name used only for building the URL.
    cache_ticker = canonical_ticker(ticker)
    logger.debug(f"fetch_csv: cache_ticker={cache_ticker}, datasource={datasource}")
    dl_ticker    = resolve_ticker(ticker, datasource)

    path = cache_path(cache_ticker)

    # ── FRESH CACHE: return as-is ──────────────────────────────────────────────
    if path.exists() and is_fresh(path, max_age) and not force_refresh:
        df_cached = pd.read_csv(path, header=0, parse_dates=[0], index_col=0).sort_index()
        logger.info(
            f"{cache_ticker} - [CACHE HIT] fresh cache, returning as-is "
            f"(cached {df_cached.index.min().date()} → {df_cached.index.max().date()})"
        )
        check_start_date(df_cached, cache_ticker, start)
        cleaned, audit = clean_price_spikes(df_cached)
        if audit["total_changes"]:
            _log_spike_audit(cache_ticker, audit, source="cached data")
            _write_cached_csv(path, cleaned)
            return cleaned.loc[cleaned.index >= pd.to_datetime(start)]
        _log_spike_audit(cache_ticker, audit, source="cached data")
        return df_cached.loc[df_cached.index >= pd.to_datetime(start)]

    # ── STALE OR MISSING: download then MERGE (never replace) ─────────────────
    # Load whatever history already exists on disk so we can merge after download.
    df_existing = None
    existing_meta = _read_cache_meta(cache_ticker)
    if path.exists():
        try:
            df_existing = pd.read_csv(path, header=0, parse_dates=[0], index_col=0).sort_index()
        except Exception as e:
            logger.warning(f"{cache_ticker} - could not load existing cache for merge: {e}")

    if fetch_policy == 'cache_only' and not force_refresh:
        if df_existing is None or df_existing.empty:
            raise FileNotFoundError(
                f"{cache_ticker} - fetch_policy=cache_only but no cache file is available"
            )
        logger.info(
            f"{cache_ticker} - [CACHE ONLY] returning cached data without refresh "
            f"(cached {df_existing.index.min().date()} → {df_existing.index.max().date()})"
        )
        check_start_date(df_existing, cache_ticker, start)
        cleaned, audit = clean_price_spikes(df_existing)
        if audit["total_changes"]:
            _log_spike_audit(cache_ticker, audit, source="cached data")
            _write_cached_csv(path, cleaned)
            return cleaned.loc[cleaned.index >= pd.to_datetime(start)]
        _log_spike_audit(cache_ticker, audit, source="cached data")
        return df_existing.loc[df_existing.index >= pd.to_datetime(start)]

    data_params_full = dict(data_params)
    data_params_full['end'] = end

    if df_existing is not None and len(df_existing) and not force_refresh:
        # Incremental: only fetch rows after the last cached date (5-day overlap
        # guards against weekend/holiday boundary issues).
        incr_start = df_existing.index.max() - pd.Timedelta(days=5)
        data_params_full['start'] = max(pd.to_datetime(start), incr_start)
        update_mode = 'incremental'

        # If cache already extends to or past the requested end date, no fetch needed.
        if df_existing.index.max() >= pd.to_datetime(end):
            logger.info(
                f"{cache_ticker} - [CACHE HIT] covers requested range "
                f"(cached up to {df_existing.index.max().date()}, requested end {pd.to_datetime(end).date()}), skipping download"
            )
            cleaned, audit = clean_price_spikes(df_existing)
            _log_spike_audit(cache_ticker, audit, source="cached data")
            return cleaned.loc[cleaned.index >= pd.to_datetime(start)]

        logger.info(
            f"{cache_ticker} - cache stale, incremental update from "
            f"{pd.to_datetime(data_params_full['start']).date()} "
            f"(existing history from {df_existing.index.min().date()}) "
            f"[dl_ticker={dl_ticker}]"
        )
    else:
        data_params_full['start'] = cache_horizon
        update_mode = 'download' if df_existing is None else 'full_refresh'
        logger.info(
            f"{cache_ticker} - {'force_refresh' if force_refresh else 'cache missing'}, "
            f"full download from {pd.to_datetime(cache_horizon).date()} (cache_horizon) "
            f"[dl_ticker={dl_ticker}]"
        )

    is_gbx = None
    try:
        if datasource == 'ibkr':
            df_raw, is_gbx = _fetch_ibkr_bars(dl_ticker, cache_ticker, data_params_full)
        else:
            df_raw = _download_csv_frame(build_url(dl_ticker, data_params_full), dl_ticker)
    except Exception as download_exc:
        if df_existing is not None and not df_existing.empty:
            logger.warning(
                f"{cache_ticker} - download failed ({download_exc}); "
                f"falling back to stale cache "
                f"({df_existing.index.min().date()} → {df_existing.index.max().date()})"
            )
            cleaned, audit = clean_price_spikes(df_existing)
            _log_spike_audit(cache_ticker, audit, source="stale cache fallback")
            return cleaned.loc[cleaned.index >= pd.to_datetime(start)]
        raise
    cleaned, audit = clean_price_spikes(df_raw)
    _log_spike_audit(cache_ticker, audit, source="download")

    # ── MERGE: existing history + new rows; new data wins on any overlap ───────
    if df_existing is not None and len(df_existing):
        # Keep concat order so downloaded rows deterministically overwrite cache
        # rows on duplicate dates, then sort once for storage consistency.
        merged = pd.concat([df_existing, cleaned])
        merged = merged[~merged.index.duplicated(keep='last')]
        df_to_save = merged.sort_index()
        logger.info(
            f"{cache_ticker} - merged {len(df_existing)} existing + {len(cleaned)} new "
            f"= {len(df_to_save)} total rows "
            f"({df_to_save.index.min().date()} → {df_to_save.index.max().date()})"
        )
    else:
        df_to_save = cleaned

    # Atomic write of merged frame.
    _write_cached_csv(path, df_to_save)

    # Persist refresh metadata (preserve last_full_refresh_utc on incremental)
    now_iso = _utc_now_iso()
    last_full = (
        existing_meta.get('last_full_refresh_utc') or now_iso
        if update_mode == 'incremental'
        else now_iso
    )
    meta = {
        'last_update_utc': now_iso,
        'last_update_mode': update_mode,
        'last_full_refresh_utc': last_full,
    }
    if is_gbx is not None:
        meta['gbx'] = is_gbx
    elif 'gbx' in existing_meta:
        meta['gbx'] = existing_meta['gbx']
    _write_cache_meta(cache_ticker, meta)

    return df_to_save.loc[df_to_save.index >= pd.to_datetime(start)]

def pick_close_column(df: pd.DataFrame) -> pd.Series:
    """Pick the most appropriate close-like column.
    Prefer adjusted_close when present; else fall back to close. Case-insensitive.
    Returns a float Series.
    """
    if df is None or df.empty:
        raise ValueError("Empty DataFrame passed to pick_close_column")
    colmap = {c.lower(): c for c in df.columns}

    s = df[colmap["close"]]

    return pd.to_numeric(s, errors="coerce")


def sort_cols(df, ohlc=None):
    """Normalize time index and return a float close-like Series.
    """
    # if ohlc is None:
    #     logger.info('sort_cols: ohlc not set. ')
        # logger.info('sort_cols: ohlc not set. True only needed for ATR calculations for vol stops. Defaulting to False')
    if not df.index.is_monotonic_increasing: 
        logger.info('sort_cols: index wasnt sorted')
        df = df.sort_index()
    
    df = df[~df.index.duplicated(keep='last')]
    df = df[df.index.dayofweek < 5] # ?????
    df.index = pd.to_datetime(df.index)
    if ohlc:
        return df.astype('float64')
    else:
        adjclose_s = pick_close_column(df).astype('float64')
        return adjclose_s



def shift_usd_fx_next_day(fx_series: pd.Series) -> pd.Series:
    """
    Given a daily USD/CHF Series (index is dates), shift by -1 so that
    the value at date T comes from T+1. Leaves non-USD series unchanged
    if you choose to guard externally by currency.
    """
    # if not isinstance(fx_series, pd.Series):
    #     raise TypeError("fx_series must be a pandas Series")
    return fx_series.shift(-1)


# FX ticker map: currency code → canonical FX ticker (all quoted as X/CHF)
_FX_TICKERS = {
    'CHF': None,          # base currency — no conversion needed
    'GBP': 'GBPCHF.FOREX',
    'USD': 'USDCHF.FOREX',
    'JPY': 'JPYCHF.FOREX',
}

def _latest_fx_rate(ccy: str, data_params: dict) -> float:
    """Return the latest available closing FX rate for ccy→CHF."""
    if ccy == 'CHF':
        return 1.0
    ticker = _FX_TICKERS.get(ccy)
    if ticker is None:
        raise ValueError(f"No FX ticker configured for currency: {ccy}")
    df = fetch_csv(ticker, data_params)
    return float(sort_cols(df).dropna().iloc[-1])


def compute_nav(books: list, data_params: dict) -> dict:
    """Compute NAV from a book (list of position/cash dicts from books.py).

    For each entry:
      - cash entries ('type': 'cash'): value = amount × fx_rate_to_CHF
      - position entries: fetches latest close, divides by 100 if gbx=True
        (pence → GBP), multiplies by position count, converts to CHF.

    Returns:
        {
            'nav_total':    float,   # all assets including cash
            'nav_invested': float,   # equity positions only
            'positions':    dict,    # name → value_chf for each entry
            'cash_chf':     float,   # total cash in CHF
        }
    """
    fx_cache: dict[str, float] = {}

    def fx(ccy: str) -> float:
        if ccy not in fx_cache:
            fx_cache[ccy] = _latest_fx_rate(ccy, data_params)
        return fx_cache[ccy]

    position_values: dict[str, float] = {}
    cash_total = 0.0
    invested_total = 0.0

    for book in books:
        for entry in book:
            name = entry.get('name', 'UNKNOWN')
            ccy = entry.get('ccy', 'CHF')
            logger.debug("compute_nav processing %s (%s)", name, ccy)

            if entry.get('type') == 'cash':
                amount = float(entry.get('amount', 0))
                # Cash entries denominated in their own ccy → CHF
                value_chf = amount * fx(ccy)
                position_values[name] = value_chf
                cash_total += value_chf
            else:
                ticker = entry.get('ticker')
                n_units = float(entry.get('position', 0))
                if not ticker or n_units == 0:
                    position_values[name] = 0.0
                    continue
                df = fetch_csv(ticker, data_params)
                close = float(sort_cols(df).dropna().iloc[-1])
                if entry.get('gbx', False):
                    close = close / 100.0   # pence → GBP
                value_chf = close * n_units * fx(ccy)
                position_values[name] = value_chf
                invested_total += value_chf

    return {
        'nav_total':    round(invested_total + cash_total,2),
        'nav_invested': round(invested_total,2),
        'positions':    {k: round(v,2) for k, v in position_values.items()},
        'cash_chf':     round(cash_total,2),
    }

