import json
import os
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.storage.database import Database
from src.utils.config import CONFIG
from src.utils.logger import get_logger

logger = get_logger(__name__)
CFG    = CONFIG["model"]


def run() -> dict:
    #logger.info("=" * 50)
    logger.info("STAGE 4: MODEL TRAINING")
    #logger.info("=" * 50)
    start = time.time()
    db    = Database()

    # Load features from database
    df = db.read_features()
    df = df.drop(columns=[c for c in ["id", "engineered_at"] if c in df.columns])

    features = [f for f in CFG["features"] if f in df.columns]
    X = df[features].fillna(df[features].median())
    y = df[CFG["target"]]
    logger.info(f"Features: {len(features)} | Rows: {len(X):,} | Failure rate: {y.mean():.2%}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=CFG["test_size"], stratify=y, random_state=CFG["random_seed"]
    )

    # Build pipeline scaler + random forest
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=CFG["n_estimators"],
            max_depth=CFG["max_depth"],
            min_samples_leaf=CFG["min_samples_leaf"],
            class_weight="balanced",
            random_state=CFG["random_seed"],
            n_jobs=-1,
        ))
    ])

    # Cross-validation
    cv        = StratifiedKFold(n_splits=CFG["cv_folds"], shuffle=True, random_state=CFG["random_seed"])
    roc_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")
    logger.info(f"CV ROC-AUC: {roc_scores.mean():.4f} ± {roc_scores.std():.4f}")

    # Train on full training set
    pipeline.fit(X_train, y_train)

    # Evaluate 
    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, y_proba)
    avg_pr  = average_precision_score(y_test, y_proba)
    cm      = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    logger.info(f"ROC-AUC: {roc_auc:.4f} | Avg Precision: {avg_pr:.4f}")
    logger.info(f"TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    logger.info("\n" + classification_report(y_test, y_pred, target_names=["No Failure", "Failure"]))

    # Feature importance
    importances = pd.Series(pipeline.named_steps["clf"].feature_importances_, index=features)
    logger.info("Top features:")
    for feat, score in importances.nlargest(5).items():
        logger.info(f"  {feat:<25} {score:.4f}")

    # Save 
    os.makedirs(CONFIG["paths"]["outputs"], exist_ok=True)
    metrics = {
        "roc_auc": round(roc_auc, 4),
        "average_precision": round(avg_pr, 4),
        "cv_roc_auc": round(roc_scores.mean(), 4),
        "confusion_matrix": cm.tolist(),
        "feature_importances": importances.round(4).to_dict(),
    }
    joblib.dump({"pipeline": pipeline, "features": features}, CONFIG["paths"]["model"])
    with open(CONFIG["paths"]["metrics"], "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"Model saved :{CONFIG['paths']['model']}")

    elapsed = time.time() - start
    db.log_run("model_training", "success", len(X_train), 1, elapsed,
               f"ROC-AUC={metrics['roc_auc']}")
    logger.info(f"Model training done in {elapsed:.1f}s")
    return metrics


if __name__ == "__main__":
    run()
