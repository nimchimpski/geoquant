"""
books_functions.py — All callable functions for portfolio book assembly and IBKR sync.

Separated from books.py (position data) to keep data and logic distinct.
Functions lazy-import from books to avoid circular imports at module load time.
"""
import asyncio
import json
import logging
import pathlib
from typing import TypedDict

_SNAPSHOT_PATH = pathlib.Path(__file__).parents[2] / 'cache' / 'ibkr_snapshot.json'

logger = logging.getLogger(__name__)


class PosMeta(TypedDict):
    ticker: str
    ccy: str
    gbx: bool


def _combined_books_for_nav(books_module):
    ibkr_book = getattr(books_module, 'ibkr_live', None)
    if ibkr_book is None:
        raise AttributeError("books module has no 'ibkr_live'")
    cash_book = [h for h in ibkr_book if h.get('type') == 'cash']
    return ibkr_book, cash_book


def make_book(weights: dict[str, float]) -> list[dict]:
    """Assemble a book list from {name: weight} using books.POS metadata.

    Example:
        book = make_book({"XMWX": 0.25, "VUAG": 0.15, "EMIM": 0.60})
    """
    from geoquant import books
    for weight in weights.values():
        if weight < 0:
            raise ValueError("Negative weights are not allowed.")
    total_weight = sum(weights.values())
    if total_weight == 0:
        raise ValueError("Total weight cannot be zero.")
    return [{**books.POS[name], "target_weight": w} for name, w in weights.items()]


def sync_ibkr_positions(ib) -> list[dict]:
    """Fetch live positions from a connected ib_insync IB instance.

    Returns equity positions + IBKR cash as a single list.

    GBX detection uses reqContractDetails().priceMagnifier == 100 (reliable).
    Raises ValueError immediately if any live position is missing from
    _IBKR_METADATA so you never silently get zero target weights.

    Usage (top of notebook, after connecting ib):
        ibkr_live = sync_ibkr_positions(ib)
    """
    from geoquant import books

    live_positions = []
    for pos in ib.positions():
        if pos.account != books._IBKR_ACCOUNT:
            continue  # skip paper/secondary accounts

        contract = pos.contract
        symbol = contract.symbol

        if symbol not in books._IBKR_METADATA:
            raise ValueError(
                f"IBKR position '{symbol}' has no entry in _IBKR_METADATA — "
                "add it before running sync_ibkr_positions()."
            )

        meta = books._IBKR_METADATA[symbol]

        # priceMagnifier == 100 means prices are quoted in pence (GBX).
        try:
            details = ib.run(asyncio.wait_for(
                ib.reqContractDetailsAsync(contract), timeout=10.0
            ))
        except asyncio.TimeoutError:
            raise RuntimeError(
                f"reqContractDetails() timed out for '{symbol}' after 10s. "
                "Check TWS is connected and responsive."
            )
        if not details:
            raise RuntimeError(
                f"reqContractDetails() returned nothing for '{symbol}'. "
                "Cannot determine GBX — aborting to avoid 100x price error."
            )
        matched = next((d for d in details if d.contract.conId == contract.conId), details[0])
        gbx = matched.priceMagnifier == 100

        live_positions.append({
            "name":          symbol,
            "ticker":        meta['ticker'],
            "ccy":           contract.currency,
            "USD_exposure":  meta['USD_exposure'],
            "gbx":           gbx,
            "position":      pos.position,
            "target_weight": meta['target_weight'],
        })

    if not live_positions:
        raise RuntimeError(
            "sync_ibkr_positions() got zero equity positions from IBKR. "
            "Check TWS is showing your account and try again."
        )

    # Fetch live cash balances from IBKR instead of using hardcoded _IBKR_CASH.
    _CCY_FOREX_TICKER = {
        'GBP': 'GBPCHF.FOREX',
        'USD': 'USDCHF.FOREX',
        'JPY': 'JPYCHF.FOREX',
    }
    cash_positions = []
    for av in ib.accountValues(account=books._IBKR_ACCOUNT):
        if av.tag != 'CashBalance' or av.currency == 'BASE':
            continue
        amount = float(av.value)
        if abs(amount) < 1:
            continue
        ccy = av.currency
        # Look up target_weight from _IBKR_METADATA — single source of truth for cash targets.
        _cash_tw = {name: meta['target_weight'] for name, meta in books._IBKR_METADATA.items() if name.startswith('CASH_')}
        entry = {
            "name": f"CASH_{ccy}",
            "type": "cash",
            "ccy": ccy,
            "amount": amount,
            "target_weight": _cash_tw.get(f"CASH_{ccy}", 0.0),
        }
        if ccy in _CCY_FOREX_TICKER:
            entry["ticker"] = _CCY_FOREX_TICKER[ccy]
        cash_positions.append(entry)

    if not cash_positions:
        logger.warning("sync_ibkr_positions(): no live cash balances returned from IBKR — cash omitted from snapshot")
        cash_positions = []

    result = live_positions + cash_positions
    save_ibkr_snapshot(result)
    return result


def save_ibkr_snapshot(positions: list[dict]) -> None:
    """Write the result of sync_ibkr_positions to cache/ibkr_snapshot.json.

    Called automatically by sync_ibkr_positions on every successful sync.
    cache/ is gitignored so this file never lands in version control.
    """
    _SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_SNAPSHOT_PATH, 'w') as fh:
        json.dump(positions, fh, indent=2)
    logger.info(f"IBKR snapshot saved → {_SNAPSHOT_PATH}")


def load_ibkr_snapshot() -> list[dict] | None:
    """Load the last saved IBKR snapshot from cache/ibkr_snapshot.json.

    Returns None if the file does not exist (first run, or cache cleared).
    """
    if not _SNAPSHOT_PATH.exists():
        return None
    with open(_SNAPSHOT_PATH) as fh:
        positions = json.load(fh)
    logger.info(f"IBKR snapshot loaded from {_SNAPSHOT_PATH}")
    return positions


def get_combined_nav_chf(ib) -> float:
    """Return live IBKR portfolio NAV in CHF.

    Requires a connected ib_insync IB instance (readonly is fine).
    Returns NetLiquidation from the IBKR account (includes equity + cash, already in CHF).
    """
    from ib_insync import Stock, Forex
    from geoquant import books

    acct_vals = {v.tag: v for v in ib.accountValues(books._IBKR_ACCOUNT)}

    ibkr_chf = float(acct_vals['NetLiquidation'].value) 


    return ibkr_chf



def get_combined_nav_chf_cached(cache_dir) -> float:
    """Compute combined NAV in CHF from last cached CSV prices only.

    No TWS connection required — safe to call from notebooks without
    risking event-loop conflicts with data_io.fetch_csv.
    May be 1-2 days stale if cache hasn't been refreshed today; that is
    acceptable for position-sizing purposes.

    Skips any position whose cache CSV is missing with a warning rather than raising.
    """
    import pathlib
    import pandas as pd
    from geoquant import books

    cache = pathlib.Path(cache_dir)

    def _last_px(filename):
        path = cache / filename
        if not path.exists():
            return None
        df = pd.read_csv(path, parse_dates=['Date'], index_col='Date')
        col = 'Adj Close' if 'Adj Close' in df.columns else 'Close'
        return float(df[col].dropna().iloc[-1])

    gbpchf = _last_px('GBPCHF.FOREX.csv')
    usdchf = _last_px('USDCHF.FOREX.csv')
    if gbpchf is None or usdchf is None:
        raise RuntimeError("GBPCHF.FOREX.csv or USDCHF.FOREX.csv missing from cache.")

    def _to_chf(value_local, ccy):
        if ccy == 'CHF': return value_local
        if ccy == 'GBP': return value_local * gbpchf
        if ccy == 'USD': return value_local * usdchf
        return 0.0

    total_chf = 0.0
    ibkr_book,  cash_book = _combined_books_for_nav(books)

    for h in ibkr_book:
        if h.get('type') == 'cash':
            continue
        filename = h['ticker'] + '.csv'
        px = _last_px(filename)
        if px is None:
            logger.warning(f"get_combined_nav_chf_cached: no cache for {h['ticker']} — skipped")
            continue
        qty = h.get('position')
        if qty is None:
            logger.warning(f"get_combined_nav_chf_cached: no position for {h['ticker']} — run sync_ibkr_positions() to refresh snapshot")
            continue
        value_local = (qty * px / 100.0) if h.get('gbx') else (qty * px)
        total_chf += _to_chf(value_local, h['ccy'])

    for h in cash_book:
        total_chf += _to_chf(h.get('amount', 0), h['ccy'])

    return total_chf
