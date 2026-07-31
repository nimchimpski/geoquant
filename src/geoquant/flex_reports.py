"""
flex_reports.py — IBKR Flex Web Service integration.

Fetches trade history and position data from IBKR's Flex Web Service
without requiring a live TWS connection or manual report downloads.

Prerequisites (one-time setup in IBKR Account Management):
    1. Settings → Flex Web Service → Enable
    2. Reports → Flex Queries → Create a new Trade Confirm or Activity Statement query.
       Tick at minimum: Symbol, TradeDate, Quantity, TradePrice, Currency,
       IBCommission, Buy/Sell, OpenCloseIndicator, Proceeds.
       Save the query and note the Query ID shown in the list.
    3. Reports → Flex Queries → Create Token (copy the token string).
    4. Add both to .env:
           IBKR_FLEX_TOKEN=<token>
           IBKR_FLEX_QUERY_ID=<query_id>

Usage:
    from geoquant.flex_reports import load_trades

    trades = load_trades()        # reads token/query_id from .env
    print(trades.head())
"""
import logging
import os

import pandas as pd
from dotenv import load_dotenv
from ib_insync import FlexReport

load_dotenv()
logger = logging.getLogger(__name__)


def fetch_flex_report(token: str, query_id: str | int) -> FlexReport:
    """Download a Flex report from IBKR Web Service.

    Args:
        token:    Flex Web Service token (from Account Management).
        query_id: ID of the saved Flex Query (integer or string).

    Returns:
        ib_insync FlexReport object — call .df('TradeConfirm') etc. on it.
    """
    logger.info(f"Fetching Flex report (query_id={query_id}) …")
    report = FlexReport(token=str(token), queryId=str(query_id))
    logger.info("Flex report downloaded successfully.")
    return report


def load_trades(
    token: str | None = None,
    query_id: str | int | None = None,
) -> pd.DataFrame:
    """Return a cleaned DataFrame of all trade confirmations.

    Reads IBKR_FLEX_TOKEN and IBKR_FLEX_QUERY_ID from .env if not supplied.

    Returned columns (subset — full report has more):
        symbol, tradeDate, buySell, quantity, tradePrice, currency,
        ibCommission, proceeds, openCloseIndicator
    """
    token    = token    or os.getenv("IBKR_FLEX_TOKEN")
    query_id = query_id or os.getenv("IBKR_FLEX_QUERY_ID")

    if not token or not query_id:
        raise EnvironmentError(
            "IBKR_FLEX_TOKEN and IBKR_FLEX_QUERY_ID must be set in .env "
            "or passed explicitly. See flex_reports.py docstring for setup steps."
        )

    report = fetch_flex_report(token, query_id)
    df = report.df("TradeConfirm")

    if df is None or df.empty:
        raise RuntimeError(
            "Flex report returned no TradeConfirm rows. "
            "Check that 'Trade Confirmation' is included in your Flex Query."
        )

    # Normalise types
    if "tradeDate" in df.columns:
        df["tradeDate"] = pd.to_datetime(df["tradeDate"], errors="coerce")
    if "quantity" in df.columns:
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    if "tradePrice" in df.columns:
        df["tradePrice"] = pd.to_numeric(df["tradePrice"], errors="coerce")
    if "ibCommission" in df.columns:
        df["ibCommission"] = pd.to_numeric(df["ibCommission"], errors="coerce")
    if "proceeds" in df.columns:
        df["proceeds"] = pd.to_numeric(df["proceeds"], errors="coerce")

    df = df.sort_values("tradeDate").reset_index(drop=True)
    logger.info(f"Loaded {len(df)} trade confirms spanning "
                f"{df['tradeDate'].min().date()} → {df['tradeDate'].max().date()}")
    return df


def reconstruct_positions(trades: pd.DataFrame) -> pd.DataFrame:
    """Build a daily position snapshot from trade history.

    Starting from zero, applies each trade chronologically to produce
    a running share-count per symbol per date.  Useful for backtesting
    'what did I actually hold on date X?'

    Args:
        trades: DataFrame from load_trades().

    Returns:
        DataFrame with columns [date, symbol, shares_held].
    """
    required = {"tradeDate", "symbol", "quantity", "buySell"}
    missing = required - set(trades.columns)
    if missing:
        raise ValueError(f"Missing columns in trades DataFrame: {missing}")

    # Signed quantity: positive for BUY, negative for SELL
    t = trades.copy()
    t["signed_qty"] = t.apply(
        lambda r: r["quantity"] if str(r["buySell"]).upper().startswith("B") else -r["quantity"],
        axis=1,
    )

    rows = []
    for symbol, group in t.groupby("symbol"):
        group = group.sort_values("tradeDate")
        running = 0.0
        for _, row in group.iterrows():
            running += row["signed_qty"]
            rows.append({
                "date":        row["tradeDate"].date(),
                "symbol":      symbol,
                "shares_held": running,
            })

    positions = (pd.DataFrame(rows)
                   .sort_values(["date", "symbol"])
                   .reset_index(drop=True))
    return positions
