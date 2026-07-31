# GeoQuant Project Guidelines

## Session Start

At the start of every session, read **both** of these files:
1. `context.txt` — cache policy, ticker naming, portfolio state, pending tasks
2. `src/geoquant/books.py` — live positions (`IBKR_live`, `ajbell`), `ccy`, `gbx` flags

Confirm both have been read with a single line, e.g.: `context.txt + books.py loaded.`

Violating the cache policy in particular can cause silent data corruption.

## Data Fetch Discipline

Before fetching any ticker not already confirmed in the cache:
1. Check `config.data_params['datasource']` — NEVER use a different source (yfinance, requests, etc.) unless explicitly instructed. Mixing sources silently corrupts the cache.
2. Look up the ticker in `books.py` — confirm `ccy` and `gbx`.
3. Check `_IBKR_CONTRACT` and `_IBKR_CONTRACT_OVERRIDE` in `data_io.py` — confirm exchange/currency match the ticker's actual listing.
4. If the fetch fails, diagnose the contract params. Do NOT fall back to another datasource.

Known non-obvious contracts: USD-denominated ETFs on LSE (e.g. PCOM) trade on `LSEETF`, not `SMART`. Add to `_IBKR_CONTRACT_OVERRIDE` if missing.

## Git Hygiene

Before committing any new file, check whether it contains personal data, account details, financial info, or credentials — and add it to `.gitignore` first if so.
