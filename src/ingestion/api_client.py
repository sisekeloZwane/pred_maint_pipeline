import requests
import pandas as pd
from src.utils.config import CONFIG
from src.utils.logger import get_logger

logger   = get_logger(__name__)
BASE_URL = "http://localhost:5000"
TIMEOUT  = 10


def fetch_sensor_data() -> tuple[pd.DataFrame, str]:
    """Try API first, fall back to CSV if server is not running."""
    if _server_is_running():
        logger.info("API server found — fetching data")
        return _fetch_all_pages(), "api"
    else:
        logger.warning("API server not running — falling back to CSV")
        df = pd.read_csv(CONFIG["paths"]["raw_csv"])
        logger.info(f"Loaded {len(df):,} rows from CSV")
        return df, "csv"


def _server_is_running() -> bool:
    try:
        resp = requests.get(f"{BASE_URL}/health", timeout=TIMEOUT)
        if resp.status_code == 200:
            logger.info(f"API /health OK — {resp.json().get('rows', '?'):,} rows available")
            return True
    except requests.exceptions.ConnectionError:
        pass
    return False


def _fetch_all_pages(page_size: int = 500) -> pd.DataFrame:
    pages = []
    page  = 1

    while True:
        resp = requests.get(f"{BASE_URL}/data?page={page}&page_size={page_size}", timeout=TIMEOUT)

        if resp.status_code == 404:
            break
        if resp.status_code != 200:
            logger.error(f"Unexpected status {resp.status_code} on page {page}")
            break

        payload = resp.json()
        records = payload.get("data", [])
        if not records:
            break

        pages.append(pd.DataFrame(records))
        logger.info(f"Page {page}/{payload.get('total_pages', '?')} — {len(records)} rows")

        if not payload.get("has_next", False):
            break
        page += 1

    if not pages:
        raise RuntimeError("API returned no data")

    df = pd.concat(pages, ignore_index=True)
    logger.info(f"Fetched {len(df):,} rows from API across {page} pages")
    return df
