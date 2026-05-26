import time
import pandas as pd
from src.ingestion.api_client import fetch_sensor_data
from src.utils.config import CONFIG
from src.utils.logger import get_logger
from src.storage.database import Database

logger = get_logger(__name__)


def validate_schema(df: pd.DataFrame) -> pd.DataFrame:
    expected = CONFIG["ingestion"]["expected_columns"]
    missing  = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    logger.info(f"Schema OK — {len(df.columns)} columns found")
    return df


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = (
        df.columns
        .str.lower()
        .str.replace(r"[\[\]\(\)]", "", regex=True)
        .str.replace(" ", "_")
        .str.strip()
    )
    df = df.rename(columns={
        "air_temperature_k"    : "air_temp_k",
        "process_temperature_k": "proc_temp_k",
        "rotational_speed_rpm" : "rot_speed_rpm",
    })
    drop = [c.lower().replace(" ", "_") for c in CONFIG["ingestion"]["drop_columns"]]
    df   = df.drop(columns=[c for c in drop if c in df.columns])
    return df


def run() -> int:
    #logger.info("=" * 50)
    logger.info("STAGE 1: INGESTION")
    #logger.info("=" * 50)
    start = time.time()
    db    = Database()

    df, source = fetch_sensor_data()
    logger.info(f"Source: {source.upper()}")

    df = validate_schema(df)
    df = normalise_columns(df)

    logger.info(f"Rows: {len(df):,} | Failures: {df['machine_failure'].mean():.2%}")
    db.write_raw(df)

    elapsed = time.time() - start
    db.log_run("ingestion", "success", len(df), len(df), elapsed, f"source={source}")
    logger.info(f"Ingestion done in {elapsed:.1f}s")
    return len(df)


if __name__ == "__main__":
    run()
