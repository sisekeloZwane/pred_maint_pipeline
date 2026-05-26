"""
Run the full pipeline:
  python run_pipeline.py              - run once
  python run_pipeline.py --schedule   - run on repeat
  python run_pipeline.py --audit      - show run history
"""

import argparse
import sqlite3
import pandas as pd
from src.orchestration.pipeline import run_once, run_scheduled
from src.utils.config import CONFIG


def print_audit():
    try:
        conn = sqlite3.connect(CONFIG["database"]["path"])
        df   = pd.read_sql(
            "SELECT run_at, stage, status, rows_in, rows_out, duration_sec "
            "FROM pipeline_runs ORDER BY run_at DESC LIMIT 20", conn
        )
        conn.close()
        print("\n PIPELINE RUN HISTORY ")
        print(df.to_string(index=False) if not df.empty else "No runs recorded yet.")
    except Exception as e:
        print(f"Could not read audit log: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--schedule", action="store_true")
    parser.add_argument("--audit",    action="store_true")
    args = parser.parse_args()

    if args.audit:
        print_audit()
    elif args.schedule:
        run_scheduled()
    else:
        run_once()
