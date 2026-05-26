import time
import traceback
from datetime import datetime

from src.ingestion import ingest
from src.transform import transform
from src.analysis import sql_analysis, model, visuals
from src.storage.database import Database
from src.utils.config import CONFIG
from src.utils.logger import get_logger

logger = get_logger(__name__)

STAGES = [
    ("ingestion",      ingest.run),
    ("transform",      transform.run),
    ("sql_analysis",   sql_analysis.run),
    ("model_training", model.run),
    ("visuals",        visuals.run),
]


def run_once() -> bool:
    db        = Database()
    start     = time.time()
    succeeded = True

    #logger.info("=" * 50)
    logger.info(f"PIPELINE START: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC")
    #logger.info("=" * 50)

    for name, fn in STAGES:
        logger.info(f"\n {name.upper()}")
        stage_start = time.time()
        try:
            fn()
            logger.info(f" {name} done in {time.time() - stage_start:.1f}s")
        except Exception as e:
            logger.error(f" {name} failed: {e}")
            logger.debug(traceback.format_exc())
            db.log_run(name, "failed", duration_sec=time.time()-stage_start, notes=str(e)[:200])
            succeeded = False
            break

    total  = time.time() - start
    status = "SUCCESS" if succeeded else "FAILED"
    logger.info(f"\nPipeline {status} in {total:.1f}s")
    db.log_run("full_pipeline", status.lower(), duration_sec=total)
    return succeeded


def run_scheduled():
    interval = CONFIG["pipeline"]["schedule_minutes"] * 60
    logger.info(f"Scheduled mode running every {CONFIG['pipeline']['schedule_minutes']} minutes. Ctrl+C to stop.")
    count = 0
    while True:
        count += 1
        logger.info(f"\n--- Run #{count} ---")
        run_once()
        try:
            time.sleep(interval)
        except KeyboardInterrupt:
            logger.info("Stopped.")
            break
