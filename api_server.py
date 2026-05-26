"""
Serves the sensor CSV as a REST API.
Run this first, then run the pipeline.

  python api_server.py

Endpoints:
  GET /health        - check server is running
  GET /data          - all rows as JSON (paginated)
  GET /data?page=2   - page 2
  GET /stats         - dataset summary
"""

import pandas as pd
from flask import Flask, jsonify, request
from src.utils.config import CONFIG
from src.utils.logger import get_logger

logger = get_logger(__name__)
app = Flask(__name__)

_df = None


def get_data():
    global _df
    if _df is None:
        _df = pd.read_csv(CONFIG["paths"]["raw_csv"])
        logger.info(f"Loaded {len(_df):,} rows into API server")
    return _df


@app.route("/health")
def health():
    df = get_data()
    return jsonify({"status": "ok", "rows": len(df), "columns": list(df.columns)})


@app.route("/data")
def data():
    df        = get_data()
    page      = request.args.get("page",      default=1,   type=int)
    page_size = request.args.get("page_size", default=500, type=int)
    page_size = min(max(page_size, 1), 1000)
    page      = max(page, 1)

    total_pages = (len(df) + page_size - 1) // page_size
    start = (page - 1) * page_size
    chunk = df.iloc[start : start + page_size]

    if chunk.empty:
        return jsonify({"error": f"Page {page} out of range"}), 404

    return jsonify({
        "page"       : page,
        "total_pages": total_pages,
        "total_rows" : len(df),
        "has_next"   : page < total_pages,
        "data"       : chunk.to_dict(orient="records"),
    })


@app.route("/stats")
def stats():
    df = get_data()
    return jsonify({
        "total_rows"      : len(df),
        "failure_rate_pct": round(df["Machine failure"].mean() * 100, 2),
        "machine_types"   : df["Type"].value_counts().to_dict(),
    })


if __name__ == "__main__":
    logger.info("API server running at http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
