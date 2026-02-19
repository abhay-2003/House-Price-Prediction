"""
train.py — End-to-end training pipeline.

Run:
    python train.py

This script will:
  1. Load the California Housing dataset
  2. Split into train / test sets
  3. Train multiple regression models
  4. Evaluate and compare all models
  5. Save the best model to  models/best_model.pkl
  6. Save metrics to         artifacts/model_metrics.json
"""

import os
import json
import joblib

from src.data.data_loader import load_data, get_train_test_split
from src.models.train_model import train_all_models
from src.utils.config import MODELS_DIR, ARTIFACTS_DIR, MODEL_PATH, METRICS_PATH
from src.utils.logger import get_logger

logger = get_logger("train")


def main():
    logger.info("=" * 55)
    logger.info("  California House Price Prediction — Training")
    logger.info("=" * 55)

    # ── 1. Load data ──────────────────────────────────────────
    logger.info("Loading dataset ...")
    df = load_data()
    logger.info(f"Dataset shape: {df.shape}")

    # ── 2. Split data ────────────────────────────────────────
    X_train, X_test, y_train, y_test = get_train_test_split(df)
    logger.info(f"Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

    # ── 3. Train & evaluate all models ───────────────────────
    best_pipeline, best_name, all_metrics = train_all_models(
        X_train, X_test, y_train, y_test
    )

    # ── 4. Save the best model ───────────────────────────────
    os.makedirs(MODELS_DIR,    exist_ok=True)
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    joblib.dump(best_pipeline, MODEL_PATH)
    logger.info(f"Best model saved → {MODEL_PATH}")

    # ── 5. Save metrics to JSON ───────────────────────────────
    output = {
        "best_model":  best_name,
        "all_metrics": all_metrics,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(output, f, indent=4)
    logger.info(f"Metrics saved  → {METRICS_PATH}")

    # ── 6. Print summary ─────────────────────────────────────
    logger.info("\n── Model Performance Summary ──")
    for name, m in all_metrics.items():
        marker = "★" if name == best_name else " "
        logger.info(f"{marker} {name:<26} RMSE={m['RMSE']:.4f}  MAE={m['MAE']:.4f}  R²={m['R2']:.4f}")

    logger.info("=" * 55)
    logger.info("Training complete!")


if __name__ == "__main__":
    main()
