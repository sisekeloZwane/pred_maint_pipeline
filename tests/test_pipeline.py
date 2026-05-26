"""
Unit tests for pipeline stages.

"""

import pytest
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path



# Fixtures

@pytest.fixture
def sample_raw_df():
    """Minimal dataframe that matches the ai4i2020 schema."""
    np.random.seed(42)
    n = 200
    return pd.DataFrame({
        "UDI"                      : range(1, n + 1),
        "Product ID"               : [f"M{i}" for i in range(n)],
        "Type"                     : np.random.choice(["L", "M", "H"], n),
        "Air temperature [K]"      : np.random.normal(300, 2, n),
        "Process temperature [K]"  : np.random.normal(310, 2, n),
        "Rotational speed [rpm]"   : np.random.normal(1500, 100, n),
        "Torque [Nm]"              : np.random.normal(40, 5, n),
        "Tool wear [min]"          : np.random.randint(0, 250, n),
        "Machine failure"          : np.random.binomial(1, 0.05, n),
        "TWF"                      : np.zeros(n, dtype=int),
        "HDF"                      : np.zeros(n, dtype=int),
        "PWF"                      : np.zeros(n, dtype=int),
        "OSF"                      : np.zeros(n, dtype=int),
        "RNF"                      : np.zeros(n, dtype=int),
    })


@pytest.fixture
def sample_clean_df():
    """Already-normalised dataframe for transform/model tests."""
    np.random.seed(42)
    n = 200
    return pd.DataFrame({
        "type"            : np.random.choice(["L", "M", "H"], n),
        "type_encoded"    : np.random.choice([0, 1, 2], n),
        "air_temp_k"      : np.random.normal(300, 2, n),
        "proc_temp_k"     : np.random.normal(310, 2, n),
        "rot_speed_rpm"   : np.random.normal(1500, 100, n),
        "torque_nm"       : np.random.normal(40, 5, n),
        "tool_wear_min"   : np.random.randint(0, 250, n).astype(float),
        "machine_failure" : np.random.binomial(1, 0.05, n),
        "twf"             : np.zeros(n, dtype=int),
        "hdf"             : np.zeros(n, dtype=int),
        "pwf"             : np.zeros(n, dtype=int),
        "osf"             : np.zeros(n, dtype=int),
        "rnf"             : np.zeros(n, dtype=int),
    })


@pytest.fixture
def test_db(tmp_path, sample_clean_df):
    """
    Creates a temporary SQLite database with test data loaded.
    by SQL analysis tests.
    """
    db_path = tmp_path / "test.db"
    conn    = sqlite3.connect(db_path)

    # Write sample data into both tables the SQL stage needs
    sample_clean_df["cleaned_at"] = "2024-01-01T00:00:00"
    sample_clean_df.to_sql("cleaned_sensor_data", conn, if_exists="replace", index=False)
    sample_clean_df["ingested_at"] = "2024-01-01T00:00:00"
    sample_clean_df.to_sql("raw_sensor_data", conn, if_exists="replace", index=False)

    # Add empty pipeline_runs and feature_data tables
    conn.execute("""
        CREATE TABLE IF NOT EXISTS feature_data (
            id INTEGER PRIMARY KEY, engineered_at TEXT,
            machine_failure INTEGER
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS pipeline_runs (
            id INTEGER PRIMARY KEY, run_at TEXT, stage TEXT,
            status TEXT, rows_in INTEGER, rows_out INTEGER,
            duration_sec REAL, notes TEXT
        )
    """)
    conn.commit()
    conn.close()
    return str(db_path)

# Ingestion tests

class TestIngestion:

    def test_validate_schema_passes_with_correct_columns(self, sample_raw_df):
        from src.ingestion.ingest import validate_schema
        result = validate_schema(sample_raw_df.copy())
        assert result is not None

    def test_validate_schema_raises_on_missing_column(self, sample_raw_df):
        from src.ingestion.ingest import validate_schema
        bad_df = sample_raw_df.drop(columns=["Machine failure"])
        with pytest.raises(ValueError, match="Missing columns"):
            validate_schema(bad_df)

    def test_normalise_columns_renames_correctly(self, sample_raw_df):
        from src.ingestion.ingest import normalise_columns, validate_schema
        df = validate_schema(sample_raw_df.copy())
        df = normalise_columns(df)
        assert "air_temp_k"    in df.columns
        assert "proc_temp_k"   in df.columns
        assert "rot_speed_rpm" in df.columns

    def test_normalise_columns_drops_id_columns(self, sample_raw_df):
        from src.ingestion.ingest import normalise_columns, validate_schema
        df = validate_schema(sample_raw_df.copy())
        df = normalise_columns(df)
        assert "udi"        not in df.columns
        assert "product_id" not in df.columns

    def test_api_client_falls_back_to_csv(self, tmp_path, sample_raw_df, monkeypatch):
        # Simulate API server offline
        from src.ingestion import api_client
        monkeypatch.setattr(api_client, "_server_is_running", lambda: False)

        csv_path = tmp_path / "ai4i2020.csv"
        sample_raw_df.to_csv(csv_path, index=False)
        monkeypatch.setitem(api_client.CONFIG["paths"], "raw_csv", str(csv_path))

        df, source = api_client.fetch_sensor_data()
        assert source == "csv"
        assert len(df) == len(sample_raw_df)



# Transform tests
class TestTransform:

    def test_removes_duplicates(self, sample_clean_df):
        from src.transform.transform import clean
        df_with_dupes = pd.concat([sample_clean_df, sample_clean_df.iloc[:10]])
        result = clean(df_with_dupes)
        assert len(result) == len(sample_clean_df)

    def test_fills_missing_values(self, sample_clean_df):
        from src.transform.transform import clean
        df = sample_clean_df.copy()
        df.loc[0:5, "torque_nm"] = np.nan
        result = clean(df)
        assert result["torque_nm"].isnull().sum() == 0

    def test_caps_outliers(self, sample_clean_df):
        from src.transform.transform import clean
        df = sample_clean_df.copy()
        df.loc[0, "torque_nm"] = 99999.0
        result = clean(df)
        assert result["torque_nm"].max() < 99999.0

    def test_encodes_machine_type(self, sample_clean_df):
        from src.transform.transform import clean
        result = clean(sample_clean_df.copy())
        assert "type_encoded" in result.columns
        assert result["type_encoded"].isin([0, 1, 2]).all()

    def test_engineer_features_creates_all_columns(self, sample_clean_df):
        from src.transform.transform import engineer_features
        result = engineer_features(sample_clean_df.copy())
        for col in ["temp_diff", "power_estimate", "efficiency_ratio",
                    "wear_rate", "heat_dissipation"]:
            assert col in result.columns, f"Missing feature: {col}"

    def test_temp_diff_is_correct(self, sample_clean_df):
        from src.transform.transform import engineer_features
        result = engineer_features(sample_clean_df.copy())
        expected = sample_clean_df["proc_temp_k"] - sample_clean_df["air_temp_k"]
        pd.testing.assert_series_equal(result["temp_diff"], expected, check_names=False)

    def test_no_nulls_after_feature_engineering(self, sample_clean_df):
        from src.transform.transform import engineer_features
        result = engineer_features(sample_clean_df.copy())
        assert result[["temp_diff", "power_estimate", "efficiency_ratio",
                        "wear_rate", "heat_dissipation"]].isnull().sum().sum() == 0


# SQL analysis tests
class TestSQLAnalysis:

    def test_all_queries_run_without_error(self, test_db, monkeypatch):
        from src.analysis import sql_analysis
        monkeypatch.setattr(sql_analysis, "DB_PATH", test_db)
        monkeypatch.setattr(sql_analysis, "OUTPUT_DIR", "/tmp/test_outputs/")
        # Should not raise
        sql_analysis.run()

    def test_failure_rate_query_returns_row(self, test_db):
        conn   = sqlite3.connect(test_db)
        cursor = conn.execute("""
            SELECT COUNT(*), SUM(machine_failure),
                   ROUND(SUM(machine_failure) * 100.0 / COUNT(*), 2)
            FROM cleaned_sensor_data
        """)
        row = cursor.fetchone()
        conn.close()
        assert row is not None
        assert row[0] == 200   

    def test_failure_by_type_returns_three_groups(self, test_db):
        conn   = sqlite3.connect(test_db)
        cursor = conn.execute("""
            SELECT type, COUNT(*) FROM cleaned_sensor_data GROUP BY type
        """)
        rows = cursor.fetchall()
        conn.close()
        assert len(rows) == 3   # L, M, H

    def test_data_lineage_shows_all_tables(self, test_db):
        conn   = sqlite3.connect(test_db)
        cursor = conn.execute("""
            SELECT 'raw'     AS t, COUNT(*) FROM raw_sensor_data     UNION ALL
            SELECT 'cleaned',      COUNT(*) FROM cleaned_sensor_data UNION ALL
            SELECT 'features',     COUNT(*) FROM feature_data        UNION ALL
            SELECT 'runs',         COUNT(*) FROM pipeline_runs
        """)
        rows = cursor.fetchall()
        conn.close()
        assert len(rows) == 4


# Model tests
class TestModel:

    @pytest.fixture
    def feature_df(self, sample_clean_df):
        """Add engineered features to miror real feature_data table."""
        from src.transform.transform import engineer_features
        df = engineer_features(sample_clean_df.copy())
        df["engineered_at"] = "2024-01-01T00:00:00"
        return df

    def test_model_saves_joblib(self, feature_df, tmp_path, monkeypatch):
        from src.analysis import model
        from src.storage.database import Database

        model_path   = str(tmp_path / "model.joblib")
        metrics_path = str(tmp_path / "metrics.json")

        monkeypatch.setitem(model.CONFIG["paths"], "model",   model_path)
        monkeypatch.setitem(model.CONFIG["paths"], "metrics", metrics_path)
        monkeypatch.setitem(model.CONFIG["paths"], "outputs", str(tmp_path) + "/")
        monkeypatch.setattr(model.Database, "read_features", lambda self: feature_df)
        monkeypatch.setattr(model.Database, "log_run", lambda self, *a, **kw: None)

        model.run()
        assert Path(model_path).exists()

    def test_metrics_json_has_required_keys(self, feature_df, tmp_path, monkeypatch):
        from src.analysis import model

        metrics_path = str(tmp_path / "metrics.json")
        monkeypatch.setitem(model.CONFIG["paths"], "model",   str(tmp_path / "model.joblib"))
        monkeypatch.setitem(model.CONFIG["paths"], "metrics", metrics_path)
        monkeypatch.setitem(model.CONFIG["paths"], "outputs", str(tmp_path) + "/")
        monkeypatch.setattr(model.Database, "read_features", lambda self: feature_df)
        monkeypatch.setattr(model.Database, "log_run", lambda self, *a, **kw: None)

        model.run()

        import json
        with open(metrics_path) as f:
            metrics = json.load(f)

        for key in ["roc_auc", "average_precision", "cv_roc_auc", "confusion_matrix"]:
            assert key in metrics, f"Missing key in metrics: {key}"

    def test_roc_auc_is_in_valid_range(self, feature_df, tmp_path, monkeypatch):
        from src.analysis import model

        monkeypatch.setitem(model.CONFIG["paths"], "model",   str(tmp_path / "model.joblib"))
        monkeypatch.setitem(model.CONFIG["paths"], "metrics", str(tmp_path / "metrics.json"))
        monkeypatch.setitem(model.CONFIG["paths"], "outputs", str(tmp_path) + "/")
        monkeypatch.setattr(model.Database, "read_features", lambda self: feature_df)
        monkeypatch.setattr(model.Database, "log_run", lambda self, *a, **kw: None)

        results = model.run()
        assert 0.0 <= results["roc_auc"] <= 1.0
