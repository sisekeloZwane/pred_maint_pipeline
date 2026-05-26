import time
import numpy as np
import pandas as pd
from src.utils.config import CONFIG
from src.utils.logger import get_logger
from src.storage.database import Database

logger      = get_logger(__name__)
SENSOR_COLS = ["air_temp_k", "proc_temp_k", "rot_speed_rpm", "torque_nm", "tool_wear_min"]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    #Remove duplicates
    before = len(df)
    df     = df.drop_duplicates()
    if len(df) < before:
        logger.info(f"Removed {before - len(df)} duplicates")

    # Fill missing values with median
    num_cols   = df.select_dtypes(include=np.number).columns
    null_count = df[num_cols].isnull().sum().sum()
    if null_count:
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
        logger.info(f"Filled {null_count} missing values")

    # Cap outliers at 4 standard deviations
    z     = CONFIG["transform"]["z_score_threshold"]
    cols  = [c for c in SENSOR_COLS if c in df.columns]
    total = 0
    for col in cols:
        mean, std = df[col].mean(), df[col].std()
        n         = ((df[col] < mean - z*std) | (df[col] > mean + z*std)).sum()
        df[col]   = df[col].clip(mean - z*std, mean + z*std)
        total    += n
    logger.info(f"Capped {total} outliers across {len(cols)} sensor columns")

    # Encode machine type: L=0, M=1, H=2
    if "type" in df.columns:
        df["type_encoded"] = df["type"].map(CONFIG["transform"]["type_encoding"])

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    eps = 1e-6
    df["temp_diff"]        = df["proc_temp_k"]  - df["air_temp_k"]
    df["power_estimate"]   = df["rot_speed_rpm"] * df["torque_nm"]
    df["efficiency_ratio"] = df["rot_speed_rpm"] / (df["torque_nm"] + eps)
    df["wear_rate"]        = df["tool_wear_min"] / (df["torque_nm"] + eps)
    df["heat_dissipation"] = (df["proc_temp_k"] - df["air_temp_k"]) * df["rot_speed_rpm"]
    logger.info("Engineered features: temp_diff, power_estimate, efficiency_ratio, wear_rate, heat_dissipation")
    return df


def run() -> int:
    #logger.info("=" * 50)
    logger.info("STAGE 2: TRANSFORM")
   # logger.info("=" * 50)
    start = time.time()
    db    = Database()

    raw_df = db.read_raw()
    logger.info(f"Loaded {len(raw_df):,} rows from database")

    clean_df = clean(raw_df)
    db.write_clean(clean_df)

    feat_df  = engineer_features(clean_df.copy())
    features = CONFIG["model"]["features"] + [CONFIG["model"]["target"]]
    feat_df  = feat_df[[c for c in features if c in feat_df.columns]]
    db.write_features(feat_df)

    elapsed = time.time() - start
    db.log_run("transform", "success", len(raw_df), len(feat_df), elapsed)
    logger.info(f"Transform done in {elapsed:.1f}s : {len(feat_df):,} rows in feature table")
    return len(feat_df)


if __name__ == "__main__":
    run()
