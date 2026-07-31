import io
import numpy as np
import pandas as pd
import pytest
from geoquant import backtest_engine
from geoquant.position_analysis import analyze_position


# ── parse_flex_csv ────────────────────────────────────────────────────────────

_FLEX_TRADE_CONFIRMATION = """\
CurrencyPrimary,Symbol,Trade Date,Buy/Sell,Quantity,Price,Amount,Proceeds,Commission
GBP,EMIM,2026-01-10,BUY,100,5.10,510.0,-510.0,-1.0
GBP,EMIM,2026-03-15,SELL,-100,5.40,-540.0,540.0,-1.0
GBP,ULVR,2026-01-05,BUY,50,42.00,2100.0,-2100.0,-1.0
GBP,EMIM,2026-01-10,BUY,50,5.05,252.5,-252.5,-1.0
"""

_FLEX_TRADES_SECTION = """\
Currency,Symbol,DateTime,Quantity,TradePrice,IBCommission
GBP,BARC,2026-02-01,200,2.30,-1.0
GBP,BARC,2026-04-20,-200,2.50,-1.0
"""


def _csv_path(tmp_path, content, name='flex.csv'):
    p = tmp_path / name
    p.write_text(content)
    return p


def test_parse_flex_csv_trade_confirmation(tmp_path):
    path = _csv_path(tmp_path, _FLEX_TRADE_CONFIRMATION)
    df = backtest_engine.parse_flex_csv(path)
    assert set(df.columns) >= {'trade_id', 'symbol', 'date', 'side', 'qty', 'price', 'currency'}
    assert list(df['symbol'].unique()) == ['EMIM', 'ULVR']
    emim_rows = df[df['symbol'] == 'EMIM']
    assert len(emim_rows) == 3   # two buys + one sell
    assert set(emim_rows['side']) == {'BUY', 'SELL'}


def test_parse_flex_csv_trades_section(tmp_path):
    path = _csv_path(tmp_path, _FLEX_TRADES_SECTION)
    df = backtest_engine.parse_flex_csv(path)
    assert len(df) == 2
    assert df.iloc[0]['side'] == 'BUY'
    assert df.iloc[1]['side'] == 'SELL'


def test_parse_flex_csv_date_filter(tmp_path):
    path = _csv_path(tmp_path, _FLEX_TRADE_CONFIRMATION)
    df = backtest_engine.parse_flex_csv(path, date_start='2026-03-01')
    # Only the EMIM SELL on 2026-03-15 is on or after 2026-03-01
    assert len(df) == 1
    assert df.iloc[0]['side'] == 'SELL'


# ── pair_trades ───────────────────────────────────────────────────────────────

def _make_executions(rows):
    """Helper: list of (symbol, date_str, side, qty, price) → executions DataFrame."""
    return pd.DataFrame([
        {'symbol': r[0], 'date': pd.Timestamp(r[1]), 'side': r[2],
         'qty': float(r[3]), 'price': float(r[4]), 'currency': 'GBP'}
        for r in rows
    ])


def test_pair_trades_basic():
    execs = _make_executions([
        ('EMIM', '2026-01-10', 'BUY',  100, 5.10),
        ('EMIM', '2026-03-15', 'SELL', 100, 5.40),
    ])
    pairs = backtest_engine.pair_trades(execs)
    assert len(pairs) == 1
    row = pairs.iloc[0]
    assert row['symbol'] == 'EMIM'
    assert row['entry_price'] == pytest.approx(5.10)
    assert row['exit_price']  == pytest.approx(5.40)
    assert row['entry_shares'] == 100
    assert row['source'] == 'flex'


def test_pair_trades_vwap_same_day_fills():
    # Two buys on same day at different prices → VWAP
    execs = _make_executions([
        ('EMIM', '2026-01-10', 'BUY',  100, 5.10),
        ('EMIM', '2026-01-10', 'BUY',   50, 5.20),  # same day fill
        ('EMIM', '2026-03-15', 'SELL', 150, 5.40),
    ])
    pairs = backtest_engine.pair_trades(execs)
    assert len(pairs) == 1
    expected_vwap = (100 * 5.10 + 50 * 5.20) / 150
    assert pairs.iloc[0]['entry_price'] == pytest.approx(expected_vwap, rel=1e-4)
    assert pairs.iloc[0]['entry_shares'] == 150


def test_pair_trades_sell_before_buy_skipped():
    execs = _make_executions([
        ('EMIM', '2026-03-15', 'SELL', 100, 5.40),  # sell first — no matching buy before
        ('EMIM', '2026-04-01', 'BUY',  100, 5.10),
    ])
    pairs = backtest_engine.pair_trades(execs)
    assert len(pairs) == 0


def test_pair_trades_multiple_symbols():
    execs = _make_executions([
        ('EMIM', '2026-01-10', 'BUY',  100, 5.10),
        ('EMIM', '2026-03-15', 'SELL', 100, 5.40),
        ('ULVR', '2026-02-01', 'BUY',   50, 42.0),
        ('ULVR', '2026-05-01', 'SELL',  50, 44.0),
    ])
    pairs = backtest_engine.pair_trades(execs)
    assert len(pairs) == 2
    assert set(pairs['symbol']) == {'EMIM', 'ULVR'}


def test_pair_trades_empty_input():
    execs = _make_executions([])
    pairs = backtest_engine.pair_trades(execs)
    assert len(pairs) == 0
    assert 'symbol' in pairs.columns


# ── backtest_trade (smoke test with synthetic data via mock fetch) ─────────────

def test_backtest_trade_returns_expected_keys():
    n = 60
    dates = pd.date_range('2026-01-01', periods=n, freq='B')
    prices = 100 + np.cumsum(np.random.default_rng(42).normal(0, 0.5, n))
    df_price = pd.DataFrame({
        'Open': prices, 'High': prices * 1.005,
        'Low': prices * 0.995, 'Close': prices,
    }, index=dates)

    def mock_fetch(ticker, params):
        return df_price

    trade = {
        'ticker':       'FAKE.LSE',
        'name':         'Fake Asset',
        'entry_date':   '05/01/2026',
        'exit_date':    '27/03/2026',
        'entry_shares': 100,
        'entry_price':  None,
        'gbx':          False,
    }
    result = backtest_engine.backtest_trade(
        trade,
        scenarios={'atr_only': {'extra_slip_bps': 0.0}},
        atr_stop_mult=2.5,
        atr_window=14,
        cost_per_trade=0.004,
        data_params={'start': '2025-12-01', 'end': '2026-04-01', 'max_age': 9999},
        fetch_fn=mock_fetch,
    )
    assert result is not None
    assert 'bah_pct' in result
    assert 'scenarios' in result
    sc = result['scenarios']['atr_only']
    assert 'return_pct' in sc
    assert 'edge_vs_bah' in sc
    assert 'r_multiple' in sc


def test_event_label():
    label = backtest_engine.event_label('entry', 'channel_lower')
    assert 'ENTRY' in label

def test_simulate_atr_stop():
    df = pd.DataFrame({
        'Close': [10, 11, 12, 13],
        'ATR': [1, 1, 1, 1]
    })
    entry_px = 10
    n_shares = 1
    atr_stop_mult = 2
    cost_per_trade = 0.0
    pnl, pct, tlog = backtest_engine.simulate_atr_stop(
        df, entry_px, n_shares, atr_stop_mult, cost_per_trade
    )
    assert isinstance(pnl, float)
    assert isinstance(pct, float)
    assert isinstance(tlog, pd.DataFrame)

def test_simulate_channel():
    df = pd.DataFrame({
        'Close': [10, 11, 12, 13],
        'ATR': [1, 1, 1, 1],
        'ch_upper': [13, 13, 13, 13],
        'ch_lower': [9, 9, 9, 9]
    })
    entry_shares = 1
    atr_stop_mult = 2
    cost_per_trade = 0.0
    pnl, pct, tlog = backtest_engine.simulate_channel(
        df, entry_shares, atr_stop_mult, cost_per_trade
    )
    assert isinstance(pnl, float)
    assert isinstance(pct, float)
    assert isinstance(tlog, pd.DataFrame)


def test_confirmed_support_break():
    close = pd.Series([10.2, 10.0, 9.8, 9.7], index=pd.RangeIndex(4))
    support = 10.0

    out = backtest_engine.confirmed_support_break(
        close,
        support,
        confirm_bars=2,
    )

    assert list(out['below_trigger']) == [False, True, True, True]
    assert list(out['break_count']) == [0, 1, 2, 3]
    assert list(out['confirmed_break']) == [False, False, True, True]


def test_analyze_position_sell_on_confirmed_break():
    df = pd.DataFrame(
        {
            'Close': [10.2, 10.0, 9.8, 9.7, 9.6],
            'High': [10.3, 10.1, 9.9, 9.8, 9.7],
            'Low': [10.0, 9.9, 9.7, 9.6, 9.5],
            'Volume': [100, 110, 120, 130, 140],
        }
    )

    result = analyze_position(
        df,
        support=10.0,
        atr_window=2,
        mean_window=2,
        trend_window=3,
        volume_window=2,
        support_confirm_bars=2,
        support_buffer_atr=0.0,
        extension_atr_mult=1.0,
        book_role='tactical',
    )

    assert result['stance'] == 'sell'
    assert result['support_broken'] is True


def test_analyze_position_trim_on_extension():
    df = pd.DataFrame(
        {
            'Close': [10.0, 10.5, 11.0, 11.5, 12.0, 12.5],
            'High': [10.1, 10.6, 11.1, 11.6, 12.1, 12.6],
            'Low': [9.9, 10.4, 10.9, 11.4, 11.9, 12.4],
            'Volume': [100, 105, 110, 115, 120, 125],
        }
    )

    result = analyze_position(
        df,
        support=9.0,
        atr_window=2,
        mean_window=3,
        trend_window=4,
        volume_window=2,
        support_confirm_bars=2,
        support_buffer_atr=0.0,
        extension_atr_mult=0.2,
        book_role='tactical',
    )

    assert result['stance'] == 'trim'
    assert result['overextended'] is True
