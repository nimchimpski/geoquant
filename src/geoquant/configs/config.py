
import os
import pathlib
import yaml
import pandas as pd
import logging
from dotenv import load_dotenv
import time
from matplotlib import ticker
from dataclasses import dataclass

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load .env from project root (three levels up from this file)
from pathlib import Path
load_dotenv(dotenv_path=Path(__file__).parents[3] / ".env")

EOD_API = os.environ.get("EOD_API")
logger.debug(f"EOD_API: {EOD_API}")

# Map datasource name → API key (add new sources here)
_DATASOURCE_API_KEYS: dict = {
    'eodhd':  EOD_API,
    'ibkr':   None,
}


CONFIG_PATH = pathlib.Path(__file__).parent / "config.yaml"
with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

# Always create cache in the project root, regardless of where script is run from
# parents[3] = risk_matrix/ (configs → geoquant → src → risk_matrix)
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[3]
CACHE_DIR =  PROJECT_ROOT / "cache"
CACHE_DIR.mkdir(exist_ok=True)

IBKR_HOST      = config.get('IBKR_HOST', '127.0.0.1')
IBKR_PORT      = int(config.get('IBKR_PORT', 7497))
IBKR_CLIENT_ID = int(config.get('IBKR_CLIENT_ID', 10))

_active_datasource = config["DATASOURCE"]
_fetch_policy = config.get("FETCH_POLICY", "refresh_if_stale")
data_params = {
    'start':         pd.to_datetime(config["START"]),
    'cache_horizon': pd.to_datetime(config.get("CACHE_HORIZON", "2000-01-01")),
    'datasource':    _active_datasource,
    'fetch_policy':  _fetch_policy,
    'max_age':       config["MAX_AGE"],
    'end':           pd.to_datetime(config.get("END") or time.strftime("%Y-%m-%d")),
    'api_token':     _DATASOURCE_API_KEYS.get(_active_datasource),
}
# Module-level debug flag (no new function args). Set RISK_DEBUG=1 in env to enable verbose diagnostics.
DEBUG = True