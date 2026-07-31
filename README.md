# GeoQuant

GeoQuant is a quantitative analysis package for investors and advisors to rigorously evaluate their portfolio and trading history against a well-documented set of cognitive biases. The evidence is specific: loss aversion and the reflection effect (Kahneman & Tversky, 1979), the disposition effect — selling winners early and holding losers (Shefrin & Statman, 1985) — and the overconfidence/overtrading link found in retail brokerage data by Barber & Odean (2000). Knowing about these biases intellectually rarely blunts their pull; in practice, only by rigorously backtesting and simulating one's own trades — and confronting the resulting evidence firsthand — can the grip of behavioral finance be meaningfully countered. Under the hood: portfolio risk is computed as an Euler decomposition of variance (MRC/PRC, ∂σ_p/∂w_i) over the full asset covariance/correlation matrix; trade exits are benchmarked against buy-and-hold using Wilder ATR (EWM, α = 1/n) ratchet stops and rolling/static OLS regression channels; and strategies are stress-tested against Ornstein–Uhlenbeck mean-reverting synthetic paths and fat-tailed Student-t regimes rather than assuming clean Gaussian returns. A Hurst exponent, estimated from variance scaling across lags, flags whether an instrument is currently trending or mean-reverting — relevant given Lo & MacKinlay's evidence against the pure random walk. Users can compare alternative portfolio configurations, assess trading decisions against passive strategies, and empirically test whether channel/trend trimming or dip-buying improves or harms outcomes — especially in trending regimes, where trimming is often a systematic mistake. By grounding analysis in this literature, GeoQuant helps users check whether their own results align with the evidence — and, if not, nudges them back toward proven principles.

## What it does

- **Portfolio risk matrix** — full covariance/correlation matrix with per-asset volatility, marginal risk contribution (MRC), and percent risk contribution (PRC_%); the core output
- **Book comparison** — compare two hypothetical portfolio configurations at constant target weights over a shared date window
- **Tactical trade backtest** — per-trade ATR stop and channel exit simulation vs buy-and-hold, with stop placement, R-multiples and edge metrics
- **Trade performance review** — batch analysis across all completed trades (from IBKR Flex CSV and/or manual entry); aggregate stats to assess whether tactical rules add value systematically
- **Trade journal** — visual price chart with IBKR entry/exit markers overlaid; sourced from Flex Query export
- **Position review** — chart and ATR/channel analysis for a single open position
- **NAV calculation** — values all holdings in CHF using live IBKR prices and FX rates
- **Price data caching** — incremental disk cache for IBKR OHLC data; append-only after initial fetch

## Notebooks (actionable/)

Each notebook answers one specific question:

| Notebook | Question answered | Unit of analysis |
|---|---|---|
| `portfolio_risk` | *What risk am I running right now?* | Current portfolio weights × covariance |
| `book_compare` | *Is configuration A better than configuration B?* | Constant target weights, shared date window |
| `tactical_backtest` | *Did this specific trade's exit rule add value vs BAH?* | Single trade, actual entry/exit dates |
| `trade_performance_review` | *Across all my trades, is my approach systematically adding value?* | Batch of completed trades, aggregate stats |
| `trade_journal` | *What did I actually do and when?* | IBKR Flex CSV, visual only — no BAH comparison |
| `position_review` | *How does this open position look right now?* | Single open position, price + ATR analysis |
| `vol_stops` | *Where should my stops be?* | ATR-based stop levels across the book |

## Project structure

```
src/geoquant/
  books.py                  # Holdings definitions (IBKR_live, ajbell); ccy/gbx flags
  data_io.py                # Price fetching (IBKR via TWS), cache management, NAV
  portfolio.py              # FX conversion, portfolio construction
  risk_matrix.py            # Core risk engine: build_returns_weights, portfolio_risk (PRC/MRC)
  backtest_engine.py        # Trade simulation: backtest_trade, backtest_channel_trade
  indicators.py             # ATR, channel, Hurst exponent
  exit_rules.py             # ATR ratchet and channel break stop logic
  books_functions.py        # Book helpers
  series_utils.py           # Time-series utilities
  synthetic_generators.py   # OU synthetic price paths for stress testing
  decision_policy.py        # Loads decision_policy.yaml
  configs/
    config.py               # Project-wide settings
    config.yaml             # Infrastructure: datasource, cache, connection
    decision_policy.yaml    # Strategy rules: ATR mult, costs, trim thresholds

notebooks/actionable/       # Runnable notebooks (see table above)
notes/
  trades_flex*.csv          # IBKR Flex Query exports (gitignored)
  trade_journal.csv         # Journal sidecar with comments per trade
cache/                      # Incremental OHLC price cache (gitignored)
```

## Setup

1. **Clone the repo**
   ```bash
   git clone https://github.com/nimchimpski/GeoQuant.git
   cd GeoQuant
   ```

2. **Create and activate the conda environment**
   ```bash
   conda create -n riskmatrix python=3.12
   conda activate riskmatrix
   pip install -e ".[dev]"
   ```

3. **Create `books.py`** from the provided template:
   ```bash
   cp src/geoquant/books.example.py src/geoquant/books.py
   ```
   Edit `books.py` with your own holdings. This file is excluded from version control.

4. **Data source — IBKR TWS**  
   The default datasource is **IBKR** (live). TWS must be running on port 7496, clientId 10.  
   EODHD is available as a fallback if resubscribed (set `datasource: eodhd` in `config.yaml` and add `EOD_API=...` to `.env`).

## Data discipline

- **Never mix datasources** — cache entries are source-specific; mixing silently corrupts history.
- **Never use `force_refresh`** — overwrites the full series and destroys history. Use `max_age=0` to trigger incremental append.
- **GBX (pence)** — LSE instruments are priced in pence by IBKR. The `gbx` flag in `books.py` controls automatic ÷100 conversion. Never hardcode it.

Fetched CSVs are cached under `cache/` with a configurable TTL (default 24 hours).

## Disclaimer

This is a personal tool for tracking a real portfolio. It is not financial advice and is not designed for general use. Holdings and parameters are examples.
