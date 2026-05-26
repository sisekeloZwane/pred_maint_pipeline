import sqlite3
import os
import pandas as pd
from datetime import datetime
from contextlib import contextmanager
from src.utils.config import CONFIG
from src.utils.logger import get_logger

logger = get_logger(__name__)


class Database:

    def __init__(self):
        self.db_path = CONFIG["database"]["path"]
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._create_tables()
        logger.info(f"Database ready: {self.db_path}")

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _create_tables(self):
        with self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS raw_sensor_data (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    ingested_at     TEXT,
                    type            TEXT,
                    air_temp_k      REAL,
                    proc_temp_k     REAL,
                    rot_speed_rpm   REAL,
                    torque_nm       REAL,
                    tool_wear_min   REAL,
                    machine_failure INTEGER,
                    twf INTEGER, hdf INTEGER, pwf INTEGER, osf INTEGER, rnf INTEGER
                );

                CREATE TABLE IF NOT EXISTS cleaned_sensor_data (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    ingested_at     TEXT,          
                    cleaned_at      TEXT,
                    type            TEXT,
                    type_encoded    INTEGER,
                    air_temp_k      REAL,
                    proc_temp_k     REAL,
                    rot_speed_rpm   REAL,
                    torque_nm       REAL,
                    tool_wear_min   REAL,
                    machine_failure INTEGER,
                    twf INTEGER, hdf INTEGER, pwf INTEGER, osf INTEGER, rnf INTEGER
                );

                CREATE TABLE IF NOT EXISTS feature_data (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    engineered_at    TEXT,
                    type_encoded     INTEGER,
                    air_temp_k       REAL,
                    proc_temp_k      REAL,
                    rot_speed_rpm    REAL,
                    torque_nm        REAL,
                    tool_wear_min    REAL,
                    temp_diff        REAL,
                    power_estimate   REAL,
                    efficiency_ratio REAL,
                    wear_rate        REAL,
                    heat_dissipation REAL,
                    machine_failure  INTEGER
                );

                CREATE TABLE IF NOT EXISTS pipeline_runs (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_at       TEXT,
                    stage        TEXT,
                    status       TEXT,
                    rows_in      INTEGER,
                    rows_out     INTEGER,
                    duration_sec REAL,
                    notes        TEXT
                );
            """)

    def write_raw(self, df: pd.DataFrame):
        df = df.copy()
        df["ingested_at"] = datetime.utcnow().isoformat()
        self._write(df, CONFIG["database"]["raw_table"])
        logger.info(f"Wrote {len(df):,} rows → {CONFIG['database']['raw_table']}")

    def write_clean(self, df: pd.DataFrame):
        df = df.copy()
        df["cleaned_at"] = datetime.utcnow().isoformat()
        self._write(df, CONFIG["database"]["clean_table"])
        logger.info(f"Wrote {len(df):,} rows to: {CONFIG['database']['clean_table']}")

    def write_features(self, df: pd.DataFrame):
        df = df.copy()
        df["engineered_at"] = datetime.utcnow().isoformat()
        self._write(df, CONFIG["database"]["features_table"])
        logger.info(f"Wrote {len(df):,} rows to:  {CONFIG['database']['features_table']}")

    def log_run(self, stage, status, rows_in=0, rows_out=0, duration_sec=0.0, notes=""):
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO pipeline_runs (run_at, stage, status, rows_in, rows_out, duration_sec, notes) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (datetime.utcnow().isoformat(), stage, status, rows_in, rows_out, round(duration_sec, 3), notes),
            )

    def read_raw(self) -> pd.DataFrame:
        return self._read(CONFIG["database"]["raw_table"])

    def read_clean(self) -> pd.DataFrame:
        return self._read(CONFIG["database"]["clean_table"])

    def read_features(self) -> pd.DataFrame:
        return self._read(CONFIG["database"]["features_table"])

    def _write(self, df: pd.DataFrame, table: str):
        with self._connect() as conn:
            df.to_sql(table, conn, if_exists="append", index=False)

    def _read(self, table: str) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql(f"SELECT * FROM {table}", conn)
