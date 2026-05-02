"""
VANET Traffic Congestion Prediction — Full Training Pipeline

This script trains XGBoost and LightGBM models with Optuna hyperparameter
tuning and generates all evaluation plots.

Usage:
    python -m ml.train
    OR from backend dir:
    python ml/train.py
"""

import os
import sys
import json
import time
import logging
import warnings
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, Any

import xgboost as xgb
import lightgbm as lgb
import optuna
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report
import joblib

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.preprocess import prepare_data, LABEL_ORDER
from ml.evaluate import (
    plot_confusion_matrix, plot_roc_curves, plot_feature_importance,
    plot_shap_summary, plot_precision_recall_curves, plot_learning_curve,
    generate_classification_report
)

warnings.filterwarnings('ignore', category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Setup logging with timestamps
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s — %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'vanet_traffic_data__1_.csv')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
FIGURES_DIR = os.path.join(os.path.dirname(BASE_DIR), 'report', 'figures')


def compute_class_weights(y: np.ndarray) -> Dict[int, float]:
    """
    Compute class weights inversely proportional to class frequencies.

    Args:
        y: Array of class labels.

    Returns:
        Dictionary mapping class index to weight.
    """
    from collections import Counter
    counts = Counter(y)
    total = len(y)
    n_classes = len(counts)
    weights = {}
    for cls, count in counts.items():
        weights[cls] = total / (n_classes * count)
    return weights


def train_xgboost_optuna(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    n_trials: int = 30
) -> Dict[str, Any]:
    """
    Train XGBoost with Optuna hyperparameter tuning.

    Uses 5-fold cross-validation within each trial to find the best
    hyperparameters, then trains the final model on full training data.

    Args:
        X_train: Training features.
        y_train: Training labels.
        X_val: Validation features.
        y_val: Validation labels.
        n_trials: Number of Optuna trials.

    Returns:
        Dict with model, best_params, and training history.
    """
    logger.info(f"Starting Optuna hyperparameter tuning ({n_trials} trials)...")
    class_weights = compute_class_weights(y_train)
    sample_weights = np.array([class_weights[y] for y in y_train])

    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 300, 800),
            'max_depth': trial.suggest_int('max_depth', 5, 12),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.15, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 0.95),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 0.95),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'gamma': trial.suggest_float('gamma', 0, 5),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10, log=True),
        }

        model = xgb.XGBClassifier(
            **params,
            objective='multi:softprob',
            num_class=4,
            eval_metric='mlogloss',
            use_label_encoder=False,
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(
            model, X_train, y_train, cv=cv, scoring='f1_macro', n_jobs=-1
        )
        return scores.mean()

    study = optuna.create_study(direction='maximize', study_name='xgboost_vanet')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_params = study.best_params
    logger.info(f"Best Optuna params: {best_params}")
    logger.info(f"Best CV F1 (macro): {study.best_value:.6f}")

    # Train final model with best params
    logger.info("Training final XGBoost model with best params...")
    start_time = time.time()

    final_model = xgb.XGBClassifier(
        **best_params,
        objective='multi:softprob',
        num_class=4,
        eval_metric='mlogloss',
        use_label_encoder=False,
        early_stopping_rounds=50,
        random_state=42,
        n_jobs=-1,
        verbosity=1
    )

    final_model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        sample_weight=sample_weights,
        verbose=50
    )

    training_time = time.time() - start_time
    logger.info(f"XGBoost training completed in {training_time:.2f}s")

    return {
        'model': final_model,
        'best_params': best_params,
        'best_cv_score': study.best_value,
        'training_time': round(training_time, 2),
        'evals_result': final_model.evals_result()
    }


def train_lightgbm(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray
) -> Dict[str, Any]:
    """
    Train LightGBM as a comparison baseline.

    Args:
        X_train: Training features.
        y_train: Training labels.
        X_val: Validation features.
        y_val: Validation labels.

    Returns:
        Dict with model and metrics.
    """
    logger.info("Training LightGBM baseline model...")
    class_weights = compute_class_weights(y_train)
    sample_weights = np.array([class_weights[y] for y in y_train])

    start_time = time.time()

    model = lgb.LGBMClassifier(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        num_leaves=63,
        min_child_samples=20,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric='multi_logloss',
        sample_weight=sample_weights,
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )

    training_time = time.time() - start_time
    logger.info(f"LightGBM training completed in {training_time:.2f}s")

    return {
        'model': model,
        'training_time': round(training_time, 2)
    }


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str
) -> Dict[str, Any]:
    """
    Evaluate a model and return comprehensive metrics.

    Args:
        model: Trained model.
        X_test: Test features.
        y_test: Test labels.
        model_name: Name for logging.

    Returns:
        Dict with accuracy, f1, predictions, probabilities, timing.
    """
    # Inference timing
    start = time.time()
    y_pred = model.predict(X_test)
    inference_time = (time.time() - start) / len(X_test) * 1000  # ms per sample

    y_proba = model.predict_proba(X_test)

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average='macro')

    logger.info(f"\n{'='*60}")
    logger.info(f"  {model_name} — Test Results")
    logger.info(f"{'='*60}")
    logger.info(f"  Accuracy:     {acc:.6f}")
    logger.info(f"  Macro F1:     {macro_f1:.6f}")
    logger.info(f"  Inference:    {inference_time:.2f} ms/sample")
    logger.info(f"\n{classification_report(y_test, y_pred, target_names=LABEL_ORDER)}")

    return {
        'accuracy': round(acc, 6),
        'macro_f1': round(macro_f1, 6),
        'y_pred': y_pred,
        'y_proba': y_proba,
        'inference_time': round(inference_time, 4),
        'classification_report': generate_classification_report(y_test, y_pred, y_proba)
    }


def main():
    """Main training pipeline entry point."""
    logger.info("=" * 70)
    logger.info("  VANET Traffic Congestion Prediction — Training Pipeline")
    logger.info("=" * 70)
    logger.info(f"  Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"  Data path:  {DATA_PATH}")
    logger.info(f"  Models dir: {MODELS_DIR}")
    logger.info(f"  Figures dir: {FIGURES_DIR}")
    logger.info("=" * 70)

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # =========================================
    # Step 1-6: Load, engineer, split, scale
    # =========================================
    logger.info("\n📊 Step 1-6: Data preparation...")
    data = prepare_data(
        data_path=DATA_PATH,
        test_size=0.15,
        val_size=0.15,
        random_state=42,
        save_dir=MODELS_DIR
    )

    X_train = data['X_train']
    X_val = data['X_val']
    X_test = data['X_test']
    y_train = data['y_train']
    y_val = data['y_val']
    y_test = data['y_test']
    feature_names = data['feature_names']

    logger.info(f"  Train samples: {len(X_train)}")
    logger.info(f"  Val samples:   {len(X_val)}")
    logger.info(f"  Test samples:  {len(X_test)}")
    logger.info(f"  Features:      {len(feature_names)}")

    # =========================================
    # Step 5-6: XGBoost Training + Optuna
    # =========================================
    logger.info("\n🚀 Step 5-6: Training XGBoost with Optuna...")
    xgb_result = train_xgboost_optuna(X_train, y_train, X_val, y_val, n_trials=30)
    xgb_model = xgb_result['model']

    # =========================================
    # LightGBM Baseline
    # =========================================
    logger.info("\n🌿 Training LightGBM baseline...")
    lgb_result = train_lightgbm(X_train, y_train, X_val, y_val)
    lgb_model = lgb_result['model']

    # =========================================
    # Evaluate both models
    # =========================================
    logger.info("\n📈 Evaluating models on test set...")
    xgb_metrics = evaluate_model(xgb_model, X_test, y_test, "XGBoost")
    lgb_metrics = evaluate_model(lgb_model, X_test, y_test, "LightGBM")

    # =========================================
    # Step 7: Generate and save all evaluation plots
    # =========================================
    logger.info("\n🎨 Step 7: Generating evaluation plots...")

    # Plot 1: Confusion Matrix
    plot_confusion_matrix(
        y_test, xgb_metrics['y_pred'],
        os.path.join(FIGURES_DIR, 'confusion_matrix.png')
    )

    # Plot 2: ROC-AUC Curves
    auc_scores = plot_roc_curves(
        y_test, xgb_metrics['y_proba'],
        os.path.join(FIGURES_DIR, 'roc_auc_curves.png')
    )

    # Plot 3: Feature Importance
    importances = plot_feature_importance(
        xgb_model, feature_names,
        os.path.join(FIGURES_DIR, 'feature_importance.png')
    )

    # Plot 4 & 5: SHAP Plots
    plot_shap_summary(
        xgb_model, X_test, feature_names,
        os.path.join(FIGURES_DIR, 'shap_beeswarm.png'),
        os.path.join(FIGURES_DIR, 'shap_bar.png')
    )

    # Plot 6: Precision-Recall Curves
    plot_precision_recall_curves(
        y_test, xgb_metrics['y_proba'],
        os.path.join(FIGURES_DIR, 'precision_recall_curves.png')
    )

    # Plot 7: Learning Curve
    if xgb_result.get('evals_result'):
        plot_learning_curve(
            xgb_result['evals_result'],
            os.path.join(FIGURES_DIR, 'learning_curve.png')
        )

    # =========================================
    # Step 8-11: Save models and artifacts
    # =========================================
    logger.info("\n💾 Steps 8-11: Saving models and artifacts...")

    # Save XGBoost model
    xgb_model_path = os.path.join(MODELS_DIR, 'xgboost_vanet.json')
    xgb_model.save_model(xgb_model_path)
    xgb_size = os.path.getsize(xgb_model_path) / (1024 * 1024)
    logger.info(f"  XGBoost saved: {xgb_model_path} ({xgb_size:.2f} MB)")

    # Save LightGBM model
    lgb_model_path = os.path.join(MODELS_DIR, 'lightgbm_vanet.txt')
    lgb_model.booster_.save_model(lgb_model_path)
    lgb_size = os.path.getsize(lgb_model_path) / (1024 * 1024)
    logger.info(f"  LightGBM saved: {lgb_model_path} ({lgb_size:.2f} MB)")

    # Save metrics
    all_metrics = {
        'xgboost': {
            **xgb_metrics['classification_report'],
            'training_time': xgb_result['training_time'],
            'inference_time': xgb_metrics['inference_time'],
            'model_size': round(xgb_size, 2),
            'best_params': xgb_result['best_params'],
            'auc_scores': auc_scores,
            'feature_importances': importances[:20]
        },
        'lightgbm': {
            **lgb_metrics['classification_report'],
            'training_time': lgb_result['training_time'],
            'inference_time': lgb_metrics['inference_time'],
            'model_size': round(lgb_size, 2)
        }
    }

    metrics_path = os.path.join(MODELS_DIR, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    logger.info(f"  Metrics saved: {metrics_path}")

    # =========================================
    # Step 12: Final Summary
    # =========================================
    logger.info("\n" + "=" * 70)
    logger.info("  TRAINING COMPLETE — FINAL RESULTS")
    logger.info("=" * 70)
    logger.info(f"  {'Metric':<25} {'XGBoost':>12} {'LightGBM':>12}")
    logger.info(f"  {'-'*25} {'-'*12} {'-'*12}")
    logger.info(f"  {'Accuracy':<25} {xgb_metrics['accuracy']:>12.4f} {lgb_metrics['accuracy']:>12.4f}")
    logger.info(f"  {'Macro F1':<25} {xgb_metrics['macro_f1']:>12.4f} {lgb_metrics['macro_f1']:>12.4f}")
    logger.info(f"  {'Training Time (s)':<25} {xgb_result['training_time']:>12.2f} {lgb_result['training_time']:>12.2f}")
    logger.info(f"  {'Inference (ms/sample)':<25} {xgb_metrics['inference_time']:>12.4f} {lgb_metrics['inference_time']:>12.4f}")
    logger.info(f"  {'Model Size (MB)':<25} {xgb_size:>12.2f} {lgb_size:>12.2f}")
    logger.info("=" * 70)

    # Per-class metrics for XGBoost
    logger.info("\n  XGBoost Per-Class Metrics:")
    logger.info(f"  {'Class':<15} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
    logger.info(f"  {'-'*15} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    for cls in LABEL_ORDER:
        m = xgb_metrics['classification_report']['per_class'][cls]
        logger.info(f"  {cls:<15} {m['precision']:>10.4f} {m['recall']:>10.4f} {m['f1_score']:>10.4f} {m['support']:>10d}")
    logger.info("=" * 70)

    logger.info("\n✅ All models, plots, and metrics saved successfully!")
    logger.info(f"   Models:  {MODELS_DIR}")
    logger.info(f"   Figures: {FIGURES_DIR}")
    logger.info(f"   Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == '__main__':
    main()
