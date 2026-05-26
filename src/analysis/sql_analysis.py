"""
SQL analysis stage — runs queries against the database and saves
results to outputs/sql_report.txt.
"""

import sqlite3
import os
import time
from src.utils.config import CONFIG
from src.utils.logger import get_logger

logger     = get_logger(__name__)
DB_PATH    = CONFIG["database"]["path"]
OUTPUT_DIR = CONFIG["paths"]["outputs"]


QUERIES = [

    ("1. Overall Failure Rate",
     """
     SELECT
         COUNT(*)                                           AS total_records,
         SUM(machine_failure)                               AS total_failures,
         ROUND(SUM(machine_failure) * 100.0 / COUNT(*), 2) AS failure_rate_pct
     FROM cleaned_sensor_data;
     """),

    ("2. Failure Rate by Machine Type",
     """
     SELECT
         type,
         COUNT(*)                                           AS total,
         SUM(machine_failure)                               AS failures,
         ROUND(SUM(machine_failure) * 100.0 / COUNT(*), 2) AS failure_rate_pct
     FROM cleaned_sensor_data
     GROUP BY type
     ORDER BY failure_rate_pct DESC;
     """),

    ("3. Average Sensor Readings — Failure vs Normal",
     """
     SELECT
         CASE machine_failure WHEN 1 THEN 'Failure' ELSE 'Normal' END AS status,
         ROUND(AVG(air_temp_k), 2)    AS avg_air_temp_k,
         ROUND(AVG(proc_temp_k), 2)   AS avg_proc_temp_k,
         ROUND(AVG(rot_speed_rpm), 1) AS avg_rot_speed_rpm,
         ROUND(AVG(torque_nm), 2)     AS avg_torque_nm,
         ROUND(AVG(tool_wear_min), 1) AS avg_tool_wear_min
     FROM cleaned_sensor_data
     GROUP BY machine_failure
     ORDER BY machine_failure DESC;
     """),

    ("4. Failure Mode Breakdown",
     """
     SELECT 'Tool Wear (TWF)'         AS mode, SUM(twf) AS cases FROM cleaned_sensor_data
     UNION ALL
     SELECT 'Heat Dissipation (HDF)',          SUM(hdf)          FROM cleaned_sensor_data
     UNION ALL
     SELECT 'Power Failure (PWF)',             SUM(pwf)          FROM cleaned_sensor_data
     UNION ALL
     SELECT 'Overstrain (OSF)',                SUM(osf)          FROM cleaned_sensor_data
     UNION ALL
     SELECT 'Random (RNF)',                    SUM(rnf)          FROM cleaned_sensor_data
     ORDER BY cases DESC;
     """),

    ("5. Tool Wear Bands vs Failure Rate",
     """
     SELECT
         CASE
             WHEN tool_wear_min < 60  THEN '0-60 min'
             WHEN tool_wear_min < 120 THEN '60-120 min'
             WHEN tool_wear_min < 180 THEN '120-180 min'
             ELSE                          '180+ min'
         END                                                AS wear_band,
         COUNT(*)                                           AS records,
         SUM(machine_failure)                               AS failures,
         ROUND(SUM(machine_failure) * 100.0 / COUNT(*), 2) AS failure_rate_pct
     FROM cleaned_sensor_data
     GROUP BY wear_band
     ORDER BY MIN(tool_wear_min);
     """),

    ("6. Temperature Stress vs Failure Rate",
     """
     SELECT
         CASE
             WHEN (proc_temp_k - air_temp_k) < 8  THEN 'Low  (<8K)'
             WHEN (proc_temp_k - air_temp_k) < 11 THEN 'Med  (8-11K)'
             ELSE                                       'High (11K+)'
         END                                                AS temp_band,
         COUNT(*)                                           AS records,
         SUM(machine_failure)                               AS failures,
         ROUND(SUM(machine_failure) * 100.0 / COUNT(*), 2) AS failure_rate_pct
     FROM cleaned_sensor_data
     GROUP BY temp_band
     ORDER BY failure_rate_pct;
     """),

    ("7. High-Risk Profile — High Torque + High Wear + Failure",
     """
     SELECT
         type,
         ROUND(AVG(torque_nm), 2)     AS avg_torque,
         ROUND(AVG(tool_wear_min), 1) AS avg_wear,
         COUNT(*)                     AS count
     FROM cleaned_sensor_data
     WHERE machine_failure = 1
       AND torque_nm    > (SELECT AVG(torque_nm)    FROM cleaned_sensor_data)
       AND tool_wear_min > (SELECT AVG(tool_wear_min) FROM cleaned_sensor_data)
     GROUP BY type
     ORDER BY count DESC;
     """),

    ("8. Data Lineage — Row Counts Across Tables",
     """
     SELECT 'raw_sensor_data'     AS stage, COUNT(*) AS rows FROM raw_sensor_data
     UNION ALL
     SELECT 'cleaned_sensor_data',           COUNT(*) FROM cleaned_sensor_data
     UNION ALL
     SELECT 'feature_data',                  COUNT(*) FROM feature_data
     UNION ALL
     SELECT 'pipeline_runs',                 COUNT(*) FROM pipeline_runs;
     """),

    ("9. Rotational Speed Bands vs Failure Rate",
     """
     SELECT
         CASE
             WHEN rot_speed_rpm < 1500 THEN 'Low  (<1500 rpm)'
             WHEN rot_speed_rpm < 1800 THEN 'Med  (1500-1800 rpm)'
             ELSE                           'High (1800+ rpm)'
         END                                                AS speed_band,
         COUNT(*)                                           AS records,
         SUM(machine_failure)                               AS failures,
         ROUND(SUM(machine_failure) * 100.0 / COUNT(*), 2) AS failure_rate_pct
     FROM cleaned_sensor_data
     GROUP BY speed_band
     ORDER BY failure_rate_pct DESC;
     """),

    ("10. Pipeline Run History",
     """
     SELECT run_at, stage, status, rows_in, rows_out, ROUND(duration_sec, 2) AS secs
     FROM pipeline_runs
     ORDER BY run_at DESC
     LIMIT 10;
     """),
]


def _print_query(conn, title, sql):
    logger.info(f"\n{'----'}\n  {title} \n{'----'}\n")
    cursor     = conn.execute(sql)
    cols       = [d[0] for d in cursor.description]
    rows       = cursor.fetchall()
    col_widths = [max(len(c), max((len(str(r[i])) for r in rows), default=0)) for i, c in enumerate(cols)]
    logger.info("  " + "  ".join(c.ljust(col_widths[i]) for i, c in enumerate(cols)))
    logger.info("  " + "  ".join("-"*w for w in col_widths))
    for row in rows:
        logger.info("  " + "  ".join(str(v).ljust(col_widths[i]) for i, v in enumerate(row)))
    return rows


def run():
    #logger.info("=" * 50)
    logger.info("STAGE 3: SQL ANALYSIS")
    #logger.info("=" * 50)
    start = time.time()

    if not os.path.exists(DB_PATH):
        logger.error("Database not found. Run ingestion and transform first.")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    conn   = sqlite3.connect(DB_PATH)
    report = ["PREDICTIVE MAINTENANCE: SQL ANALYSIS\n" + "="*5]

    try:
        for title, sql in QUERIES:
            _print_query(conn, title, sql)
            # Also write to report file
            cursor = conn.execute(sql)
            cols   = [d[0] for d in cursor.description]
            rows   = cursor.fetchall()
            report.append(f"\n{title}")
            report.append("  ".join(cols))
            for row in rows:
                report.append("  ".join(str(v) for v in row))
    finally:
        conn.close()

    report_path = os.path.join(OUTPUT_DIR, "sql_report.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(report))
    logger.info(f"Report saved : {report_path}")

    elapsed = time.time() - start
    from src.storage.database import Database
    Database().log_run("sql_analysis", "success", duration_sec=elapsed, notes=f"{len(QUERIES)} queries")
    logger.info(f"SQL analysis done in {elapsed:.1f}s")


if __name__ == "__main__":
    run()
